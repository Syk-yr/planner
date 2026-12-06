"""Build and repack DINO-Drift training caches in parallel with safe CPU affinity."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import replace
import errno
import gzip
import logging
import multiprocessing as mp
import os
import pickle
from pathlib import Path
import shutil
from typing import AbstractSet, Dict, Iterable, List, Optional, Tuple
from uuid import uuid4
import zlib

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
import torch

from navsim.agents.dino_drift.dino_drift_features import (
    DinoDriftFeatureBuilder,
    DinoDriftTargetBuilder,
    DinoDriftTeacherTargetBuilder,
    _CachedImageTensor,
    pack_cached_image,
    peek_cached_image_codec,
)
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import load_feature_target_from_pickle

logger = logging.getLogger(__name__)

# 默认不限制 CPU 亲和性；如需绑核可通过 +cpu_affinity 或 DINO_CPU_AFFINITY 显式指定。
DEFAULT_CPU_AFFINITY = "all"
LOW_DISK_HEADROOM_BYTES = 256 * 1024 * 1024
CORRUPT_CACHE_ERRORS = (
    EOFError,
    gzip.BadGzipFile,
    zlib.error,
    pickle.UnpicklingError,
    ValueError,
    RuntimeError,
)
PIXEL_CACHE_READ_ERRORS = CORRUPT_CACHE_ERRORS + (OSError, KeyError, IndexError, TypeError, OverflowError)

_WORKER_STATE: Dict[str, object] = {}


def parse_cpu_affinity(spec: Optional[str]) -> List[int]:
    """Parse a taskset-style CPU list such as '16-27' or '16-23,24-27'."""
    if spec is None:
        return []
    text = str(spec).strip().lower()
    if text in ("", "all", "none", "auto"):
        return []
    cpus = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start or start < 0:
                raise ValueError(f"Invalid CPU range {part!r} in affinity spec {spec!r}")
            cpus.update(range(start, end + 1))
        else:
            cpu = int(part)
            if cpu < 0:
                raise ValueError(f"Invalid CPU index {part!r} in affinity spec {spec!r}")
            cpus.add(cpu)
    return sorted(cpus)


def apply_cpu_affinity(spec: Optional[str] = None) -> List[int]:
    """Bind the current process to the requested CPUs when supported by the OS."""
    explicit = spec is not None or ("DINO_CPU_AFFINITY" in os.environ)
    raw_spec = spec if spec is not None else os.environ.get("DINO_CPU_AFFINITY", DEFAULT_CPU_AFFINITY)
    requested = parse_cpu_affinity(raw_spec)
    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        available = os.sched_getaffinity(0)
        if requested:
            valid = sorted(set(requested) & available)
            if valid:
                os.sched_setaffinity(0, set(valid))
                return valid
            if explicit:
                logger.warning(
                    "Requested CPU affinity %r does not overlap available CPUs %s; keeping current affinity",
                    raw_spec,
                    sorted(available),
                )
        return sorted(available)
    count = os.cpu_count() or 1
    if requested:
        valid = [c for c in requested if c < count]
        if valid:
            return valid
    return list(range(count))


def _configure_worker_runtime(affinity_cpus: Optional[List[int]] = None) -> None:
    if affinity_cpus and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, set(affinity_cpus))
        except OSError:
            pass
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass


def _write_cache(path: Path, data: dict) -> None:
    # Already-compressed WebP/JPEG payloads use gzip level 0 (valid .gz + CRC32 without redundant DEFLATE).
    compresslevel = 0 if isinstance(data.get("image"), _CachedImageTensor) else 1
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        with gzip.open(temporary, "wb", compresslevel=compresslevel) as fp:
            pickle.dump(data, fp, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def cleanup_stale_tmps(cache_root: Path) -> int:
    """Remove leftover *.gz.*.tmp files from previously interrupted runs."""
    if not cache_root.is_dir():
        return 0
    removed = 0
    for tmp in cache_root.rglob("*.gz.*.tmp"):
        if tmp.is_file():
            tmp.unlink(missing_ok=True)
            removed += 1
    if removed:
        logger.info("Removed %d stale temporary files under %s", removed, cache_root)
    return removed


def _discover_feature_files(cache_root: Path, feature_filename: str) -> List[Path]:
    if not cache_root.is_dir():
        return []
    found: List[Path] = []
    for root, dirs, filenames in os.walk(cache_root, followlinks=True):
        dirs.sort()
        for name in filenames:
            if name == feature_filename or (name.startswith("dino_drift_feature_v1") and name.endswith(".gz")):
                found.append(Path(root) / name)
    found.sort()
    return found


def _repack_single_file(args: Tuple[str, str]) -> Tuple[str, int]:
    path_str, target_codec = args
    path = Path(path_str)
    if not path.is_file():
        return ("skipped", 0)
    old_size = path.stat().st_size
    try:
        if peek_cached_image_codec(path) == target_codec:
            return ("skipped", 0)
        data = load_feature_target_from_pickle(path)
        image = data.get("image")
        if not isinstance(image, torch.Tensor) or image.dtype != torch.uint8 or image.ndim != 4 or image.shape[:2] != (4, 3):
            raise ValueError(f"Invalid cached image tensor in {path}")
    except CORRUPT_CACHE_ERRORS as exc:
        logger.warning("Removing corrupt cache file %s (%s); it will be regenerated from sensors", path, exc)
        path.unlink(missing_ok=True)
        return ("corrupt_removed", old_size)

    data["image"] = pack_cached_image(image, target_codec)
    _write_cache(path, data)
    return ("converted", old_size - path.stat().st_size)


def repack_existing_cache(
    cache_root: Path,
    feature_filename: str,
    target_codec: str,
    num_workers: int,
    allowed_cpus: List[int],
    *,
    strict_dir: bool = False,
    affinity_cpus: Optional[List[int]] = None,
) -> Dict[str, int]:
    """Convert existing raw/mismatched feature .gz files in-place to reclaim disk space."""
    stats = {"total": 0, "converted": 0, "skipped": 0, "corrupt_removed": 0, "saved_bytes": 0}
    if not cache_root.is_dir():
        if strict_dir:
            raise FileNotFoundError(f"Cache directory does not exist: {cache_root}")
        logger.info("Cache directory %s does not exist yet; skipping repack", cache_root)
        return stats
    cleanup_stale_tmps(cache_root)

    logger.info("Scanning %s for existing feature caches (%s)...", cache_root, feature_filename)
    files = _discover_feature_files(cache_root, feature_filename)
    stats["total"] = len(files)
    if not files:
        logger.warning("No %s files found under %s", feature_filename, cache_root)
        return stats

    logger.info(
        "Found %d feature files under %s; starting in-place %s repack (workers=%d, cpus=%s)",
        len(files),
        cache_root,
        target_codec,
        num_workers,
        allowed_cpus,
    )

    def _record(status: str, delta: int, index: int) -> None:
        stats[status] += 1
        stats["saved_bytes"] += delta
        if index == 1 or index % 200 == 0 or index == len(files):
            logger.info(
                "[repack %d/%d] converted=%d, skipped=%d, corrupt_removed=%d, reclaimed=%.2f GiB",
                index,
                len(files),
                stats["converted"],
                stats["skipped"],
                stats["corrupt_removed"],
                stats["saved_bytes"] / (1024 ** 3),
            )

    cursor = 0
    # When disk is nearly full, convert sequentially first until enough headroom exists for parallel .tmp files.
    while cursor < len(files):
        try:
            free_bytes = shutil.disk_usage(cache_root).free
        except OSError:
            free_bytes = LOW_DISK_HEADROOM_BYTES
        if free_bytes >= LOW_DISK_HEADROOM_BYTES or num_workers <= 1:
            break
        status, delta = _repack_single_file((str(files[cursor]), target_codec))
        cursor += 1
        _record(status, delta, cursor)

    remaining = files[cursor:]
    if not remaining:
        logger.info("Repack complete: %s", stats)
        return stats

    if num_workers <= 1:
        for offset, path in enumerate(remaining, cursor + 1):
            status, delta = _repack_single_file((str(path), target_codec))
            _record(status, delta, offset)
        logger.info("Repack complete: %s", stats)
        return stats

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=ctx,
        initializer=_configure_worker_runtime,
        initargs=(affinity_cpus,),
    ) as pool:
        tasks = ((str(path), target_codec) for path in remaining)
        for offset, (status, delta) in enumerate(pool.map(_repack_single_file, tasks, chunksize=4), cursor + 1):
            _record(status, delta, offset)
    logger.info("Repack complete: %s", stats)
    return stats


def _prefetch_feature_dict(path: Path, config) -> dict:
    data = load_feature_target_from_pickle(path)
    if not isinstance(data, dict) or not all(isinstance(value, torch.Tensor) for value in data.values()):
        raise ValueError("Expected a pixels cache dictionary of tensors")
    width, height = config.image_size
    image = data["image"]
    if image.dtype != torch.uint8 or image.shape != (4, 3, height, width):
        raise ValueError(f"Invalid four-camera image: {image.dtype} {tuple(image.shape)}")
    shapes = {"ego_status": (4, 11)}
    if config.save_calibration:
        shapes.update(cam_K=(4, 3, 3), lidar2cam=(4, 4, 4))
    for key, shape in shapes.items():
        if data[key].shape != shape or not data[key].isfinite().all():
            raise ValueError(f"Expected finite {key} with shape {shape}")
    return data


def _cache_log(
    loader: SceneLoader,
    cache_root: Path,
    history_frames: int,
    features: dict,
    targets: dict,
    force: bool,
    prefetch_threads: int = 1,
    excluded: AbstractSet[str] = frozenset(),
) -> Tuple[int, List[str]]:
    filenames = (*features, *targets)
    pending: List[Tuple[str, str, Path]] = []
    skipped: List[str] = []
    for token, frames in loader.scene_frames_dicts.items():
        log_name = frames[history_frames - 1]["log_name"]
        sample = f"{log_name}/{token}"
        if sample in excluded:
            skipped.append(sample)
            continue
        directory = cache_root / log_name / token
        if not force and all((directory / name).is_file() for name in filenames):
            continue
        pending.append((token, log_name, directory))

    if not pending:
        return 0, skipped

    def skip_pixel_error(log_name: str, token: str, source: Path, exc: Exception) -> None:
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            raise exc
        if isinstance(exc, OSError) and exc.errno not in (None, errno.ENOENT):
            raise exc
        if isinstance(exc, FileNotFoundError) and exc.filename and not Path(exc.filename).is_relative_to(source):
            raise exc
        sample = f"{log_name}/{token}"
        report_path = os.environ.get("DINO_PIXEL_ERRORS_FILE")
        if report_path:
            with open(report_path, "ab", buffering=0) as output:
                output.write((sample + "\n").encode("utf-8"))
        logger.warning("Skipping bad pixels for %s (%s): %s: %s", sample, source, type(exc).__name__, exc)
        skipped.append(sample)

    # In teacher-only GPU passes, prefetch and decode cached four-view WebP features across E-core threads.
    can_prefetch_teacher = (
        not features
        and targets
        and all(isinstance(b, DinoDriftTeacherTargetBuilder) and b.config.feature_cache_path for b in targets.values())
    )
    if can_prefetch_teacher:
        config = next(iter(targets.values())).config
        feat_name = DinoDriftFeatureBuilder(config).get_unique_name() + ".gz"
        feat_root = Path(config.feature_cache_path)
        if not feat_root.is_dir():
            raise FileNotFoundError(f"Pixels cache directory does not exist: {feat_root}")
        written = 0
        with ThreadPoolExecutor(max_workers=prefetch_threads) as pool:
            window = min(len(pending), prefetch_threads * 2)
            futures = {}
            for idx in range(window):
                tok, lg, _ = pending[idx]
                futures[idx] = pool.submit(_prefetch_feature_dict, feat_root / lg / tok / feat_name, config)
            next_submit = window
            for idx, (token, log_name, directory) in enumerate(pending):
                ready = futures.pop(idx)
                if next_submit < len(pending):
                    tok_n, lg_n, _ = pending[next_submit]
                    futures[next_submit] = pool.submit(_prefetch_feature_dict, feat_root / lg_n / tok_n / feat_name, config)
                    next_submit += 1
                try:
                    prefetched = ready.result()
                except PIXEL_CACHE_READ_ERRORS as exc:
                    skip_pixel_error(log_name, token, feat_root / log_name / token / feat_name, exc)
                    continue
                try:
                    directory.mkdir(parents=True, exist_ok=True)
                    for name, builder in targets.items():
                        _write_cache(directory / name, builder.label_features(prefetched))
                except Exception:
                    logger.exception("Caching failed for %s/%s", log_name, token)
                    raise
                written += 1
        return written, skipped

    if features and not loader._sensor_blobs_path.is_dir():
        raise FileNotFoundError(f"Sensor directory does not exist: {loader._sensor_blobs_path}")
    written = 0
    for token, log_name, directory in pending:
        try:
            pixel_data = {}
            if features:
                try:
                    scene = loader.get_scene_from_token(token)
                    agent_input = scene.get_agent_input()
                    pixel_data = {name: builder.compute_features(agent_input) for name, builder in features.items()}
                    for name, builder in targets.items():
                        if isinstance(builder, DinoDriftTargetBuilder):
                            pixel_data[name] = builder.compute_targets(scene)
                except (OSError, EOFError, KeyError, IndexError, ValueError, TypeError, OverflowError) as exc:
                    skip_pixel_error(log_name, token, loader._sensor_blobs_path, exc)
                    continue
            else:
                scene = loader.get_scene_from_token(token)
            directory.mkdir(parents=True, exist_ok=True)
            for name, payload in pixel_data.items():
                _write_cache(directory / name, payload)
            for name, builder in targets.items():
                if name not in pixel_data:
                    _write_cache(directory / name, builder.compute_targets(scene))
        except Exception:
            logger.exception("Caching failed for %s/%s", log_name, token)
            raise
        written += 1
    return written, skipped


def _init_log_worker(cfg_dict: dict, affinity_cpus: Optional[List[int]], excluded: AbstractSet[str]) -> None:
    from pytorch_lightning import seed_everything

    _configure_worker_runtime(affinity_cpus)
    cfg = OmegaConf.create(cfg_dict)
    seed_everything(cfg.seed, workers=True)
    agent = instantiate(cfg.agent)
    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        data_path=Path(cfg.navsim_log_path),
        sensor_path=Path(cfg.sensor_blobs_path),
        cache_root=Path(cfg.cache_path),
        force=bool(cfg.force_cache_computation),
        excluded=excluded,
        scene_filter=scene_filter,
        features={b.get_unique_name() + ".gz": b for b in agent.get_feature_builders()},
        targets={b.get_unique_name() + ".gz": b for b in agent.get_target_builders()},
        sensor_config=agent.get_sensor_config(),
    )


def _process_single_log(log_path_str: str) -> Tuple[str, int, int, List[str]]:
    path = Path(log_path_str)
    scene_filter = _WORKER_STATE["scene_filter"]
    log_filter = replace(scene_filter, log_names=[path.stem], max_scenes=None)
    loader = SceneLoader(
        _WORKER_STATE["data_path"],
        _WORKER_STATE["sensor_path"],
        log_filter,
        _WORKER_STATE["sensor_config"],
    )
    count = len(loader)
    written, skipped = _cache_log(
        loader,
        _WORKER_STATE["cache_root"],
        log_filter.num_history_frames,
        _WORKER_STATE["features"],
        _WORKER_STATE["targets"],
        _WORKER_STATE["force"],
        excluded=_WORKER_STATE["excluded"],
    )
    del loader
    return path.name, count, written, skipped


def _resolve_num_workers(cfg: DictConfig, allowed_cpus: List[int], uses_gpu: bool) -> int:
    override = OmegaConf.select(cfg, "num_cache_workers", default=None)
    if override is None and os.environ.get("DINO_CACHE_WORKERS"):
        override = int(os.environ["DINO_CACHE_WORKERS"])
    if override is not None:
        workers = int(override)
        if workers < 1:
            raise ValueError("num_cache_workers must be >= 1")
        return 1 if uses_gpu else workers
    if uses_gpu:
        return 1
    return max(1, len(allowed_cpus))


@hydra.main(
    config_path="pkg://navsim.planning.script.config.training",
    config_name="default_training",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    from pytorch_lightning import seed_everything

    affinity_spec = OmegaConf.select(cfg, "cpu_affinity", default=None)
    raw_affinity = affinity_spec if affinity_spec is not None else os.environ.get("DINO_CPU_AFFINITY", DEFAULT_CPU_AFFINITY)
    restrict_affinity = bool(parse_cpu_affinity(raw_affinity))
    allowed_cpus = apply_cpu_affinity(affinity_spec)
    affinity_cpus = allowed_cpus if restrict_affinity else None
    logger.info(
        "Active CPUs (%d logical cores%s): %s",
        len(allowed_cpus),
        ", pinned" if restrict_affinity else ", unrestricted",
        allowed_cpus,
    )

    seed_everything(cfg.seed, workers=True)
    agent = instantiate(cfg.agent)
    cache_root = Path(cfg.cache_path)
    cleanup_stale_tmps(cache_root)

    repack_only = bool(OmegaConf.select(cfg, "repack_only", default=False))
    target_codec = getattr(agent.config, "image_cache_codec", "raw")
    feat_builder_name = DinoDriftFeatureBuilder(agent.config).get_unique_name() + ".gz"

    if repack_only:
        workers = _resolve_num_workers(cfg, allowed_cpus, uses_gpu=False)
        repack_existing_cache(
            cache_root,
            feat_builder_name,
            target_codec,
            workers,
            allowed_cpus,
            strict_dir=True,
            affinity_cpus=affinity_cpus,
        )
        return

    features = {builder.get_unique_name() + ".gz": builder for builder in agent.get_feature_builders()}
    targets = {builder.get_unique_name() + ".gz": builder for builder in agent.get_target_builders()}
    uses_gpu = any(isinstance(builder, DinoDriftTeacherTargetBuilder) for builder in targets.values())
    num_workers = _resolve_num_workers(cfg, allowed_cpus, uses_gpu=uses_gpu)

    # 默认不在 pixels 之前自动执行 repack；如需在提取前转换已有缓存，可显式传 +repack_existing=true。
    auto_repack = bool(OmegaConf.select(cfg, "repack_existing", default=False))
    if features and auto_repack and not cfg.force_cache_computation:
        repack_workers = _resolve_num_workers(cfg, allowed_cpus, uses_gpu=False)
        repack_existing_cache(
            cache_root,
            feat_builder_name,
            target_codec,
            repack_workers,
            allowed_cpus,
            affinity_cpus=affinity_cpus,
        )

    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    data_path = Path(cfg.navsim_log_path)
    sensor_path = Path(cfg.sensor_blobs_path)
    allowed = None if scene_filter.log_names is None else set(scene_filter.log_names)
    logs = sorted(
        path for path in data_path.iterdir()
        if path.suffix == ".pkl" and (allowed is None or path.stem in allowed)
    )
    if not logs:
        raise FileNotFoundError(f"No logs matched the selected split in {data_path}")

    report_path = os.environ.get("DINO_PIXEL_ERRORS_FILE")
    report = Path(report_path) if report_path else None
    excluded = set(report.read_text(encoding="utf-8").splitlines()) if report else set()
    total = total_written = total_skipped = 0

    def record_log(index: int, name: str, count: int, written: int, skipped: List[str]) -> None:
        nonlocal total, total_written, total_skipped
        total += count
        total_written += written
        total_skipped += len(skipped)
        excluded.update(skipped)
        logger.info("[%d/%d] %s: wrote %d, reused %d, skipped (bad pixels) %d",
                    index, len(logs), name, written, count - written - len(skipped), len(skipped))

    if not uses_gpu and num_workers > 1 and len(logs) > 1 and scene_filter.max_scenes is None:
        logger.info("Caching %d logs in parallel with %d CPU workers", len(logs), num_workers)
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        ctx = mp.get_context("spawn")
        completed = 0
        with ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=ctx,
            initializer=_init_log_worker,
            initargs=(cfg_dict, affinity_cpus, excluded),
        ) as pool:
            inflight = {}
            log_iter: Iterable[Path] = iter(logs)
            max_inflight = num_workers * 2
            for _ in range(min(len(logs), max_inflight)):
                log_path = next(log_iter)
                inflight[pool.submit(_process_single_log, str(log_path))] = log_path
            while inflight:
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for future in done:
                    inflight.pop(future)
                    completed += 1
                    record_log(completed, *future.result())
                    nxt = next(log_iter, None)
                    if nxt is not None:
                        inflight[pool.submit(_process_single_log, str(nxt))] = nxt
    else:
        sensor_config = agent.get_sensor_config()
        prefetch_threads = min(4, max(1, len(allowed_cpus))) if uses_gpu else 1
        for index, path in enumerate(logs, 1):
            remaining = None if scene_filter.max_scenes is None else scene_filter.max_scenes - total
            if remaining is not None and remaining <= 0:
                break
            logger.info("[%d/%d] Loading %s", index, len(logs), path)
            log_filter = replace(scene_filter, log_names=[path.stem], max_scenes=remaining)
            loader = SceneLoader(data_path, sensor_path, log_filter, sensor_config)
            count = len(loader)
            written, skipped = _cache_log(loader, cache_root, log_filter.num_history_frames, features, targets,
                                         cfg.force_cache_computation, prefetch_threads, excluded)
            del loader
            record_log(index, path.name, count, written, skipped)
    logger.info("Finished caching %d selected scenes (wrote %d, reused %d, skipped (bad pixels) %d)",
                total, total_written, total - total_written - total_skipped, total_skipped)
    if excluded and not report:
        logger.warning("Skipped pixels samples (log/token):\n%s", "\n".join(sorted(excluded)))


if __name__ == "__main__":
    main()
