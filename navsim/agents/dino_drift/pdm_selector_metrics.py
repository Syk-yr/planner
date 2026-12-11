"""Build the scene metric caches used by the fixed-pool DinoDrift selector."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from .dino_drift_features import DinoDriftFeatureBuilder
from .pdm_pool_cache import scene_paths


def complete_metric(path):
    # Official metric caches are XZ streams. Also detect empty or interrupted legacy writes.
    try:
        with path.open("rb") as stream:
            if stream.read(6) != b"\xfd7zXZ\x00":
                return False
            stream.seek(-2, os.SEEK_END)
            return stream.read(2) == b"YZ"
    except FileNotFoundError:
        return False


def build_log(task):
    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario

    log, tokens, logs_dir, cache_dir, map_root, options = task
    scene_filter = SceneFilter(log_names=[log], tokens=tokens, **options)
    loader = SceneLoader(data_path=logs_dir, sensor_blobs_path=None, scene_filter=scene_filter,
                         sensor_config=SensorConfig.build_no_sensors())
    missing = set(tokens) - set(loader.tokens)
    if missing:
        raise ValueError(f"{logs_dir / (log + '.pkl')} lacks {len(missing)} selected scenes, including {min(missing)}")
    processor = MetricCacheProcessor(cache_path=cache_dir, force_feature_computation=True)
    for token in tokens:
        scene = loader.get_scene_from_token(token)
        scenario = NavSimScenario(scene, map_root=str(map_root), map_version="nuplan-maps-v1.0")
        processor.compute_metric_cache(scenario)
    return len(tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-config", "feature-cache", "metric-cache", "val-manifest", "navsim-logs", "map-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if any(n is not None and n < 1 for n in (args.workers, args.train_limit, args.val_limit)):
        parser.error("Worker count and optional scene limits must be positive")
    with args.run_config.open() as stream:
        run = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    cfg = OmegaConf.create(run["agent"]["config"])
    cfg.use_cached_teacher_scene = False
    args.pixel_name = DinoDriftFeatureBuilder(cfg).get_unique_name() + ".gz"
    groups = scene_paths(args, run, include_missing=True)
    pending = defaultdict(list)
    for scenes in groups.values():
        for key, path in scenes:
            if not complete_metric(path):
                log, token = key.split("/")
                pending[log].append(token)
    total = sum(map(len, groups.values()))
    count = sum(map(len, pending.values()))
    print(f"PDM metric cache: train={len(groups['train'])} val={len(groups['val'])} "
          f"existing={total-count} to_build={count}", flush=True)
    if not pending:
        print("All selected metric caches exist. Skipping metric construction.", flush=True)
        return

    absent = [log for log in pending if not (args.navsim_logs / (log + ".pkl")).is_file()]
    if absent:
        raise FileNotFoundError(f"Missing {len(absent)} NAVSIM annotation logs under {args.navsim_logs}, "
                                f"including {absent[0]}.pkl. Set PDM_LOG_PATH to the trainval log directory.")
    if not (args.map_root / "nuplan-maps-v1.0.json").is_file():
        raise FileNotFoundError(f"Missing nuplan-maps-v1.0.json under {args.map_root}")
    os.environ["NUPLAN_MAPS_ROOT"] = str(args.map_root.resolve())
    spec = run["train_test_split"]["scene_filter"]
    options = {k: spec[k] for k in ("num_history_frames", "num_future_frames", "frame_interval", "has_route")}
    tasks = [(log, tokens, args.navsim_logs, args.metric_cache, args.map_root, options)
             for log, tokens in pending.items()]
    done = 0
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, n in enumerate(pool.map(build_log, tasks), 1):
            done += n
            if i % 16 == 0 or i == len(tasks):
                print(f"Built {done}/{count} metric caches ({i}/{len(tasks)} logs)", flush=True)


if __name__ == "__main__":
    main()
