"""Offline PDM refinement caching.

Runs the PDM proposal generator / simulator / scorer for every scene with a
metric cache and writes one ``pdm_refined_target.gz`` per scene.  The cache is
consumed by ``PDMRefinedTargetBuilder``; training/caching itself never runs PDM.

Usage:
    python navsim/planning/script/run_pdm_refinement_caching.py \
        train_test_split=navtrain worker=single_machine_thread_pool
"""

from __future__ import annotations

import gc
import gzip
import logging
import pickle
import uuid
from pathlib import Path
from typing import Any, Dict, List

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.utils.multithreading.worker_utils import worker_map

from navsim.common.dataclasses import Trajectory
from navsim.agents.drift.drift_dataclasses import SensorConfig
from navsim.agents.drift.drift_dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.agents.common.pdm_refined_target import CACHE_FILE_NAME, CACHE_SCHEMA_VERSION, QUALITY_PROTOCOL

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_refinement"
CONFIG_NAME = "default_pdm_refinement_caching"


def refine_scenarios(args: List[Dict[str, Any]]) -> List[Dict[str, int]]:
    """Worker: refine every scene token of one log batch."""
    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]
    thread_id = str(uuid.uuid4())

    refiner = instantiate(cfg.refiner)
    refiner_config = OmegaConf.to_container(cfg.refiner, resolve=True)
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens

    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_no_sensors(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    output_root = Path(cfg.refined_cache_path)
    output_root.mkdir(parents=True, exist_ok=True)

    stats = {"success": 0, "invalid": 0, "skipped": 0, "failure": 0, "positive_scenes": 0, "positives": 0}
    for token in scene_loader.tokens:
        if token not in metric_cache_loader.metric_cache_paths:
            stats["skipped"] += 1
            continue

        log_name = scene_loader.scene_frames_dicts[token][0]["log_name"]
        output_path = output_root / log_name / token / CACHE_FILE_NAME
        temporary_path = output_path.with_name(f"{CACHE_FILE_NAME}.{thread_id}.tmp")
        try:
            metric_path = Path(metric_cache_loader.metric_cache_paths[token])
            metric_stat = metric_path.stat()
            metric_source = (str(metric_path), metric_stat.st_size, metric_stat.st_mtime_ns)
            if output_path.exists() and not cfg.force_feature_computation:
                try:
                    with gzip.open(output_path, "rb") as file:
                        cached = pickle.load(file)
                    if (cached.get("schema_version") == CACHE_SCHEMA_VERSION
                            and cached.get('quality_protocol') == QUALITY_PROTOCOL
                            and cached.get("refiner_config") == refiner_config
                            and cached.get("metric_source") == metric_source):
                        stats["skipped"] += 1
                        continue
                except (OSError, EOFError, pickle.UnpicklingError):
                    logger.warning("Rebuilding unreadable refined cache: %s", output_path)
            scene = scene_loader.get_scene_from_token(token)
            metric_cache = metric_cache_loader.get_from_token(token)
            gt_poses = scene.get_future_trajectory(
                num_trajectory_frames=int(refiner.output_sampling.num_poses)
            ).poses
            gt_trajectory = Trajectory(gt_poses, refiner.output_sampling)

            result = refiner.refine(metric_cache, gt_trajectory, map_api=scene.map_api)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            payload = result.to_dict()
            payload.update(refiner_config=refiner_config, metric_source=metric_source, token=token)
            with gzip.open(temporary_path, "wb", compresslevel=1) as file:
                pickle.dump(payload, file)
            temporary_path.replace(output_path)

            stats["success"] += 1
            stats["invalid"] += int(not result.refined_valid)
            stats["positives"] += len(result.refined_trajectories)
            stats["positive_scenes"] += int(len(result.refined_trajectories) > 0)
        except Exception:  # noqa: BLE001 - keep the offline job running
            logger.exception("PDM refinement failed for token %s (thread %s)", token, thread_id)
            stats["failure"] += 1
        finally:
            temporary_path.unlink(missing_ok=True)

    logger.info("Finished log batch %s: %s", log_names[:1], stats)
    return [stats]


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """Main entrypoint for PDM refinement caching."""
    build_logger(cfg)
    worker = build_worker(cfg)

    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    tokens = sorted(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    if not tokens:
        raise RuntimeError("No scene has both NAVSIM logs and a metric cache; nothing was refined")
    missing = len(set(scene_loader.tokens) - set(metric_cache_loader.tokens))
    if missing:
        logger.warning("%s scenes lack metric caches and cannot produce refined supervision", missing)

    tokens_per_log: Dict[str, List[str]] = {}
    for token in tokens:
        log_name = scene_loader.scene_frames_dicts[token][0]["log_name"]
        tokens_per_log.setdefault(log_name, []).append(token)

    data_points = [
        {"cfg": cfg, "log_file": log_name, "tokens": log_tokens}
        for log_name, log_tokens in tokens_per_log.items()
    ]

    logger.info("Starting PDM refinement for %s scenes across %s logs...", len(tokens), len(data_points))
    # Workers reload scenes from tokens; release the discovery copy first.
    del scene_loader
    gc.collect()
    results = worker_map(worker, refine_scenarios, data_points)

    totals = {"success": 0, "invalid": 0, "skipped": 0, "failure": 0, "positive_scenes": 0, "positives": 0}
    for result in results:
        if not result:
            continue
        # nuPlan worker_map already flattens each worker's list of results.
        for key in totals:
            totals[key] += int(result.get(key, 0))

    logger.info(
        "PDM refinement finished: %s refined (%s fell back to GT), %s skipped, %s failed.",
        totals["success"],
        totals["invalid"],
        totals["skipped"],
        totals["failure"],
    )
    logger.info("Diverse supervision: %s positives across %s newly processed scenes", totals["positives"], totals["positive_scenes"])
    if totals["failure"] or missing:
        raise RuntimeError(f"Incomplete refinement: {totals['failure']} failures, {missing} missing metric caches; see logs")


if __name__ == "__main__":
    main()
