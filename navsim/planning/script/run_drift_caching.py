"""Cache Drift features, GT and PDM positives in one pass over each log.

Keep NAVSIM metric caches for scoring, pass new metric/refinement results in
memory, and write the standard training tensors without a refine intermediate.
No model or pretrained weights are loaded. Native DD feature/target caches
can be reused; old Drift-only targets must gain perception labels. Afterwards,
use run_training.py with use_cache_without_dataset=true.
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import json
import logging
import os
import pickle
import uuid
from concurrent.futures import as_completed
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.training.experiments.cache_metadata_entry import CacheMetadataEntry, save_cache_metadata
from nuplan.planning.utils.multithreading.worker_pool import Task
from nuplan.planning.utils.multithreading.worker_sequential import Sequential

from navsim.agents.drift.drift_features import DriftFeatureBuilder
from navsim.agents.drift.drift_targets import DriftTargetBuilder
from navsim.agents.common.pdm_refined_target import (
    CACHE_FILE_NAME, CACHE_SCHEMA_VERSION, QUALITY_PROTOCOL,
)
from navsim.agents.drift.drift_dataclasses import SensorConfig
from navsim.agents.drift.drift_targets import DriftRefinedTargetBuilder as PDMRefinedTargetBuilder
from navsim.agents.drift.drift_dataloader import MetricCacheLoader
from navsim.common.dataloader import SceneLoader
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.scenario_builder.navsim_scenario import DUMMY_SCENARIO_TYPE, NavSimScenario
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.planning.training.dataset import dump_feature_target_to_pickle

logger = logging.getLogger(__name__)
MANIFEST = "drift_cache_manifest.json"
CONFIG_PATH = "config/pdm_refinement"
CONFIG_NAME = "default_drift_caching"

def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def source_identity(path: Path) -> list:
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def write_atomic(path: Path, data, *, json_file: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        if json_file:
            temporary.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        else:
            dump_feature_target_to_pickle(temporary, data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_manifest(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Rebuilding cache with unreadable manifest: %s", path)
    return {}


def existing_refinement(path: Path, refiner_config: dict, metric_source: list):
    if path.is_file():
        try:
            with gzip.open(path, "rb") as file:
                payload = pickle.load(file)
            if (payload.get("schema_version") == CACHE_SCHEMA_VERSION
                    and payload.get('quality_protocol') == QUALITY_PROTOCOL
                    and payload.get("refiner_config") == refiner_config
                    and payload.get("metric_source") == tuple(metric_source)):
                return payload
        except (OSError, EOFError, pickle.UnpicklingError):
            logger.warning("Ignoring unreadable refinement: %s", path)
    return None


def builder_input_config(config) -> dict:
    """Only sensor, perception-target and trajectory settings invalidate data."""
    names = ('lidar_min_x', 'lidar_max_x', 'lidar_min_y', 'lidar_max_y',
             'pixels_per_meter', 'hist_max_per_pixel', 'max_height_lidar',
             'lidar_split_height', 'use_ground_plane', 'num_bounding_boxes',
             'bev_pixel_size', 'lidar_resolution_height', 'lidar_resolution_width', 'num_bev_classes',
             'future_len', 'drift_dt', 'max_refined_trajectories')
    result = {key: getattr(config, key) for key in names}
    result['bev_semantic_classes'] = {str(label): [kind, [getattr(v, 'name', v) for v in classes]]
                                     for label, (kind, classes) in config.bev_semantic_classes.items()}
    result['trajectory_sampling'] = {'num_poses': config.trajectory_sampling.num_poses,
                                    'interval_length': config.trajectory_sampling.interval_length}
    return result


def legacy_builder_signatures(cfg, base, log_source):
    """Recognize the old default configuration with unchanged data settings.

    Old manifests store hashes, so compatibility must be proven by recreating
    an old signature. Unknown historical overrides keep the rebuild behavior.
    """
    legacy = OmegaConf.to_container(cfg.agent.config, resolve=True)
    for key in ('pdm_refined_cache_path', 'refined_supervision', 'refined_mix_prob', 'image_pretrained',
                'train_epochs', 'warm_up_epoch', 'use_ema', 'planning_hybrid_loss',
                'use_refine', 'use_matched_loss', 'matched_gt_priority', 'use_bridge_prior',
                'prior_type', 'seg_tokenization'):
        legacy.pop(key, None)
    result = set()
    for mode in (None, False, True):
        old = dict(legacy)
        if mode is None:
            old.pop('is_seg_decoder', None)
        else:
            old['is_seg_decoder'] = mode
        result.add(fingerprint(dict(base, version=1, builder_config=old, log=log_source)))
    return result


def cache_logs(args: list[dict]) -> list[dict]:
    cfg = args[0]["cfg"]
    # Construct builders only: feature caching does not need a neural network.
    config = instantiate(cfg.agent.config)
    feature_builder = DriftFeatureBuilder(config)
    gt_builder = DriftTargetBuilder(config)
    refined_builder = PDMRefinedTargetBuilder(config)
    builders = [feature_builder, gt_builder, refined_builder]
    refiner = instantiate(cfg.refiner)
    refiner_config = OmegaConf.to_container(cfg.refiner, resolve=True)
    refiner_signature = fingerprint(refiner_config)
    if config.trajectory_sampling != refiner.output_sampling:
        raise ValueError("Refiner and agent trajectory sampling must match")
    processor = MetricCacheProcessor(cfg.metric_cache_path, cfg.force_feature_computation)
    metric_root = Path(cfg.metric_cache_path).resolve()
    training_root = Path(cfg.cache_path).resolve()
    builder_config = builder_input_config(config)
    base_signature = {
        "version": 3, "builder_config": builder_config,
        "sensors": str(Path(cfg.sensor_blobs_path).resolve()),
        "maps": os.environ["NUPLAN_MAPS_ROOT"],
        "map_version": os.environ.get("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0"),
        "history": cfg.train_test_split.scene_filter.num_history_frames,
        "future": cfg.train_test_split.scene_filter.num_future_frames,
    }
    stats = {"written": 0, "skipped": 0, "failures": 0, "positives": 0}
    metadata = []
    for task in args:
        scene_filter = instantiate(cfg.train_test_split.scene_filter)
        scene_filter.log_names = [task["log_file"]]
        scene_filter.max_scenes = None  # global debug cap was applied by main
        if "tokens" in task:
            scene_filter.tokens = task["tokens"]
        loader = SceneLoader(
            Path(cfg.navsim_log_path), Path(cfg.sensor_blobs_path), scene_filter,
            SensorConfig.build_front_sensors(include=[3]),
        )
        log_source = source_identity(Path(cfg.navsim_log_path) / (task['log_file'] + '.pkl'))
        signature = fingerprint(dict(base_signature, log=log_source))
        legacy_signatures = legacy_builder_signatures(cfg, base_signature, log_source)
        for token in loader.tokens:
            log_name = loader.scene_frames_dicts[token][0]["log_name"]
            token_path = training_root / log_name / token
            paths = [token_path / (builder.get_unique_name() + ".gz") for builder in builders]
            diagnostics_path = token_path / 'drift_refine_diagnostics.json'
            manifest_path = token_path / MANIFEST
            metric_path = metric_root / log_name / DUMMY_SCENARIO_TYPE / token / "metric_cache.pkl"
            try:
                previous = read_manifest(manifest_path)
                metric_source = source_identity(metric_path) if metric_path.is_file() else None
                expected = {"builders": signature, "refiner": refiner_signature,
                            "metric_source": fingerprint(metric_source)}
                if (previous.get('builders') in legacy_signatures
                        and set(previous) == set(expected)
                        and previous.get('refiner') == expected['refiner']
                        and previous.get('metric_source') == expected['metric_source']):
                    previous = expected
                    write_atomic(manifest_path, expected, json_file=True)
                if (not cfg.force_cache_computation and not cfg.force_feature_computation
                        and metric_source is not None and previous == expected
                        and all(path.is_file() for path in paths) and diagnostics_path.is_file()):
                    metadata.append(CacheMetadataEntry(metric_path))
                    stats["skipped"] += 1
                    continue

                rebuild_inputs = bool(cfg.force_cache_computation or previous.get("rebuild_inputs", False)
                                      or (previous and previous.get("builders") != signature))
                # Preserve invalidation across a failed rebuild; an absent marker
                # is reserved for compatible legacy caches, not partial updates.
                write_atomic(manifest_path, {"builders": previous.get("builders", signature),
                                             "rebuild_inputs": rebuild_inputs}, json_file=True)
                needs_features = rebuild_inputs or not paths[0].is_file()
                # Avoid reading camera/LiDAR blobs when only labels need refresh.
                loader._sensor_config = (SensorConfig.build_front_sensors(include=[3]) if needs_features
                                         else SensorConfig.build_no_sensors())
                scene = loader.get_scene_from_token(token)
                scenario = NavSimScenario(scene, map_root=base_signature["maps"],
                                          map_version=base_signature["map_version"])
                payload = None
                if metric_source is not None and not cfg.force_feature_computation:
                    payload = existing_refinement(
                        Path(cfg.refined_cache_path) / log_name / token / CACHE_FILE_NAME,
                        refiner_config, metric_source,
                    )
                if payload is None:
                    metric_cache = processor.load_or_compute_metric_cache(scenario)
                    metric_source = source_identity(metric_path)
                    gt = scene.get_future_trajectory(int(refiner.output_sampling.num_poses))
                    payload = refiner.refine(metric_cache, gt, map_api=scene.map_api).to_dict()
                    del metric_cache
                metadata.append(CacheMetadataEntry(metric_path))
                if needs_features:
                    write_atomic(paths[0], feature_builder.compute_features(scene.get_agent_input()))
                if rebuild_inputs or not paths[1].is_file():
                    write_atomic(paths[1], gt_builder.compute_targets(scene))
                refined_targets = refined_builder.targets_from_payload(payload)
                write_atomic(paths[2], refined_targets)
                write_atomic(diagnostics_path, payload.get('diagnostics') or {'available': False}, json_file=True)
                expected["metric_source"] = fingerprint(metric_source)
                write_atomic(manifest_path, expected, json_file=True)
                stats["written"] += 1
                stats["positives"] += int(refined_targets["refined_trajectories_valid"].sum())
                del scene, scenario, payload, refined_targets
            except Exception:
                stats["failures"] += 1
                logger.exception("Unified caching failed: %s/%s", log_name, token)
        logger.debug("Completed log %s; stats: %s", task["log_file"], stats)
        del loader
        gc.collect()
    return [dict(stats, metadata=metadata)]


def run_cache_tasks(worker, tasks: list[dict]) -> list[dict]:
    """Report whole-run log completions, including reused and failed scenes."""
    futures = []
    results = []
    totals = dict(written=0, skipped=0, failures=0, positives=0)
    logger.info("Caching logs: 0/%s", len(tasks))
    try:
        if isinstance(worker, Sequential):
            completed = (cache_logs([task]) for task in tasks)
        else:
            # One future per log: count actual completions, not worker chunks
            # or ordered results waiting behind a slow first log.
            for task in tasks:
                futures.append(worker.submit(Task(fn=cache_logs), [task]))
            completed = (future.result() for future in as_completed(futures))
        for count, group in enumerate(completed, 1):
            results.extend(group)
            for result in group:
                for key in totals:
                    totals[key] += result[key]
            logger.info("Caching logs: %s/%s | scenes: written=%s reused=%s failed=%s | positives=%s",
                        count, len(tasks), totals['written'], totals['skipped'],
                        totals['failures'], totals['positives'])
    finally:
        for future in futures:
            future.cancel()  # On error, cancel only this run's pending tasks.
    return results


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    build_logger(cfg)
    if cfg.agent.config.refined_supervision != "multimodal":
        raise ValueError("Unified Drift caching requires agent.config.refined_supervision=multimodal")
    worker = build_worker(cfg)
    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    if scene_filter.max_scenes is not None:
        # Preserve the global cap for smoke tests; full runs load each log once.
        loader = SceneLoader(Path(cfg.navsim_log_path), None, scene_filter,
                             SensorConfig.build_no_sensors())
        tasks = [{"cfg": cfg, "log_file": name, "tokens": tokens}
                 for name, tokens in loader.get_tokens_list_per_log().items()]
        del loader
        gc.collect()
    else:
        names = set(scene_filter.log_names) if scene_filter.log_names is not None else None
        tasks = [{"cfg": cfg, "log_file": path.stem} for path in Path(cfg.navsim_log_path).glob("*.pkl")
                 if names is None or path.stem in names]
    if not tasks:
        raise RuntimeError("No logs selected for unified caching")
    logger.info("Unified metric/refinement/training caching: %s logs", len(tasks))
    results = run_cache_tasks(worker, tasks)
    metadata = [entry for result in results for entry in result["metadata"]]
    if metadata:
        metric_root = Path(cfg.metric_cache_path)
        # A debug/subset run must not replace the existing full-dataset index.
        existing = (MetricCacheLoader(metric_root).metric_cache_paths
                    if any((metric_root / "metadata").glob("*.csv")) else {})
        existing.update({entry.file_name.parent.name: str(entry.file_name) for entry in metadata})
        save_cache_metadata([CacheMetadataEntry(Path(path)) for path in existing.values()],
                            metric_root, int(os.environ.get("NODE_RANK", 0)))
    totals = {key: sum(result[key] for result in results) for key in ("written", "skipped", "failures", "positives")}
    logger.info("Unified caching finished: %s", totals)
    if totals["failures"] or not (totals["written"] + totals["skipped"]):
        raise RuntimeError(f"Incomplete Drift cache: {totals}")


if __name__ == "__main__":
    main()
