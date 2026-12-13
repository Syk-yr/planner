"""Offline FP32 pre-extraction and zero-decompression memmap replay for Frontier selector training.

Per-sample Schema v1 (strict FP32, zero precision loss; supports any hard_negative_count in [0, 32]):
  Features:
    - scene_tokens:            float32[64, 256]   =  65,536 B
    - ego_status:              float32[4, 11]     =     176 B
  Targets:
    - trajectory_candidates:   float32[20, 8, 3]  =   1,920 B
    - student_subscore_logits: float32[20, 6]     =     480 B
    - student_teacher_latent:  float32[20, 256]   =  20,480 B
    - teacher_trajectories:    float32[64, 8, 3]  =   6,144 B
    - teacher_subscore_logits: float32[64, 6]     =   1,536 B
    - native_teacher_latent:   float32[64, 256]   =  65,536 B
  Total per sample: 161,808 B (158.02 KiB).
  Full navtrain (85,109 train + 18,179 val = 103,288 samples):
    - train: 13.77 GB (12.83 GiB)
    - val:    2.94 GB ( 2.74 GiB)
    - total: 16.71 GB (15.57 GiB)
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .image_codec import load_pickle_gz
from .pdm_pool_cache import file_digest, write_ready

FRONTIER_SCHEMA_VERSION = 1
FRONTIER_FORMAT = "memmap_npy"

# Ordered field spec: name -> (group, per-sample shape, numpy dtype)
FRONTIER_FIELDS: Dict[str, Tuple[str, Tuple[int, ...], object]] = {
    "scene_tokens": ("features", (64, 256), np.float32),
    "ego_status": ("features", (4, 11), np.float32),
    "trajectory_candidates": ("targets", (20, 8, 3), np.float32),
    "student_subscore_logits": ("targets", (20, 6), np.float32),
    "student_teacher_latent": ("targets", (20, 256), np.float32),
    "teacher_trajectories": ("targets", (64, 8, 3), np.float32),
    "teacher_subscore_logits": ("targets", (64, 6), np.float32),
    "native_teacher_latent": ("targets", (64, 256), np.float32),
}

BYTES_PER_SAMPLE = sum(
    int(np.prod(shape)) * np.dtype(dtype).itemsize for _, shape, dtype in FRONTIER_FIELDS.values()
)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def resolve_auto_batch_size(device: torch.device) -> int:
    """Choose a conservative FP32 pre-extraction batch size from total GPU VRAM."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return 2
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    if total_gib >= 38.0:
        return 24
    if total_gib >= 22.0:
        return 16
    if total_gib >= 11.5:
        return 8
    return 4


def parse_batch_size(value: str, device: torch.device) -> int:
    text = str(value).strip().lower()
    if text == "auto":
        return resolve_auto_batch_size(device)
    parsed = int(text)
    if parsed < 1:
        raise ValueError(f"Batch size must be positive, got {value!r}")
    return parsed


def _checkpoint_meta(path: Path) -> Tuple[int, int, bool]:
    state = torch.load(path, map_location="meta", weights_only=True, mmap=True)
    if not isinstance(state, dict) or not (state.get("state_dict") or state):
        raise ValueError(f"Unreadable or empty checkpoint: {path}")
    step = int(state.get("global_step", 0))
    epoch = int(state.get("epoch", 0))
    has_ema = bool(state.get("ema_state_dict"))
    return step, epoch, has_ema


def pin_source_checkpoint(source: Path, directory: Path) -> Tuple[Path, str, int, int]:
    """Copy the source planner checkpoint to a content-addressed file for immutable replay."""
    source = Path(source).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {source}")
    directory.mkdir(parents=True, exist_ok=True)
    sha = file_digest(source)
    step, epoch, has_ema = _checkpoint_meta(source)
    pinned = directory / f"epoch-{epoch}-step-{step}-{sha}.ckpt"
    if pinned.is_file() and file_digest(pinned) == sha:
        print(
            f"Producer (reused): {pinned} (epoch={epoch}, global_step={step}, ema={has_ema}, sha256={sha})",
            flush=True,
        )
        return pinned, sha, epoch, step
    with source.open("rb") as src, NamedTemporaryFile(dir=directory, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            digest = hashlib.sha256()
            for block in iter(lambda: src.read(1 << 20), b""):
                digest.update(block)
                tmp.write(block)
            tmp.flush()
            os.fsync(tmp.fileno())
            if digest.hexdigest() != sha:
                raise RuntimeError(f"Source checkpoint changed while pinning: {source}")
            os.replace(temporary, pinned)
        finally:
            temporary.unlink(missing_ok=True)
    print(
        f"Producer: {source} -> {pinned} (epoch={epoch}, global_step={step}, ema={has_ema}, sha256={sha})",
        flush=True,
    )
    return pinned, sha, epoch, step


def load_log_splits(
    train_test_split: str = "navtrain",
    log_split_yaml: Optional[Path] = None,
) -> Tuple[List[str], List[str], Optional[set], Optional[set]]:
    """Load train_logs/val_logs and optional scene_filter log_names/tokens from NAVSIM configs."""
    import yaml

    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    config_root = Path(__file__).resolve().parents[2] / "planning" / "script" / "config"
    split_path = Path(log_split_yaml) if log_split_yaml else (
        config_root / "training" / "default_train_val_test_log_split.yaml"
    )
    split_cfg = yaml.load(split_path.read_text(), Loader=loader)
    train_logs = list(split_cfg["train_logs"])
    val_logs = list(split_cfg["val_logs"])
    if set(train_logs) & set(val_logs):
        raise ValueError(f"Train and validation logs overlap in {split_path}")

    allowed_logs = allowed_tokens = None
    if train_test_split:
        sf_path = config_root / "common" / "train_test_split" / "scene_filter" / f"{train_test_split}.yaml"
        if sf_path.is_file():
            sf_cfg = yaml.load(sf_path.read_text(), Loader=loader) or {}
            if sf_cfg.get("log_names") is not None:
                allowed_logs = set(sf_cfg["log_names"])
            if sf_cfg.get("tokens") is not None:
                allowed_tokens = set(sf_cfg["tokens"])
    return train_logs, val_logs, allowed_logs, allowed_tokens


def discover_split_samples(
    feature_cache: Path,
    pixel_filename: str,
    teacher_filename: str,
    train_logs: Sequence[str],
    val_logs: Sequence[str],
    *,
    allowed_logs: Optional[set] = None,
    allowed_tokens: Optional[set] = None,
    limit_train: Optional[int] = None,
    limit_val: Optional[int] = None,
) -> Dict[str, List[Tuple[str, Path, Path, Tuple[int, int, int, int]]]]:
    """Collect sorted (key, pixel_path, teacher_path, stamp) rows for train and val splits."""
    feature_cache = Path(feature_cache)
    if not feature_cache.is_dir():
        raise FileNotFoundError(f"Feature cache directory not found: {feature_cache}")
    train_set, val_set = set(train_logs), set(val_logs)
    if train_set & val_set:
        raise ValueError("Train and validation driving logs overlap")

    groups: Dict[str, List[Tuple[str, Path, Path, Tuple[int, int, int, int]]]] = {"train": [], "val": []}
    limits = {"train": limit_train, "val": limit_val}
    for log_dir in sorted(p for p in feature_cache.iterdir() if p.is_dir()):
        log_name = log_dir.name
        if allowed_logs is not None and log_name not in allowed_logs:
            continue
        if log_name in train_set:
            split = "train"
        elif log_name in val_set:
            split = "val"
        else:
            continue
        limit = limits[split]
        if limit is not None and len(groups[split]) >= limit:
            continue
        for token_dir in sorted(p for p in log_dir.iterdir() if p.is_dir()):
            if allowed_tokens is not None and token_dir.name not in allowed_tokens:
                continue
            pixel_path = token_dir / pixel_filename
            teacher_path = token_dir / teacher_filename
            if not (pixel_path.is_file() and teacher_path.is_file()):
                continue
            pstat, tstat = pixel_path.stat(), teacher_path.stat()
            stamp = (pstat.st_size, pstat.st_mtime_ns, tstat.st_size, tstat.st_mtime_ns)
            groups[split].append((f"{log_name}/{token_dir.name}", pixel_path, teacher_path, stamp))
            if limit is not None and len(groups[split]) >= limit:
                break

    for split in ("train", "val"):
        if not groups[split]:
            raise ValueError(
                f"No matching {split} samples with {pixel_filename} and {teacher_filename} under {feature_cache}"
            )
    return groups


class _SourceBatchDataset(Dataset):
    """Stream only pending samples from dino_w4s_cache_v1 for FP32 pre-extraction."""

    def __init__(self, pending_items, feature_builder):
        self.pending_items = pending_items
        self.feature_builder = feature_builder

    def __len__(self) -> int:
        return len(self.pending_items)

    def __getitem__(self, index: int):
        slot_index, pixel_path, teacher_path = self.pending_items[index]
        features = load_pickle_gz(pixel_path)
        features.update(self.feature_builder.load_cached_extras(pixel_path))
        teacher_targets = load_pickle_gz(teacher_path)
        anchors = teacher_targets["teacher_trajectories"]
        return slot_index, features, anchors


def _open_or_init_split_memmaps(
    split_dir: Path,
    keys: Sequence[str],
    stamps: Sequence[Tuple[int, int, int, int]],
) -> Tuple[Dict[str, np.memmap], np.memmap]:
    """Open existing resumable split memmaps or cleanly initialize new preallocated .npy files."""
    count = len(keys)
    index_path = split_dir / "index.json"
    done_path = split_dir / "done.npy"
    expected_index = {
        "schema": FRONTIER_SCHEMA_VERSION,
        "format": FRONTIER_FORMAT,
        "count": count,
        "keys": list(keys),
        "stamps": [list(s) for s in stamps],
        "fields": {
            name: {"group": group, "shape": list(shape), "dtype": np.dtype(dtype).name}
            for name, (group, shape, dtype) in FRONTIER_FIELDS.items()
        },
    }

    can_resume = False
    if index_path.is_file() and done_path.is_file():
        try:
            saved_index = json.loads(index_path.read_text())
            if saved_index == expected_index:
                done_check = np.load(done_path, mmap_mode="r")
                valid = done_check.shape == (count,) and done_check.dtype == np.bool_
                for name, (_, shape, dtype) in FRONTIER_FIELDS.items():
                    field_path = split_dir / f"{name}.npy"
                    if not field_path.is_file():
                        valid = False
                        break
                    arr = np.load(field_path, mmap_mode="r")
                    if arr.shape != (count, *shape) or arr.dtype != np.dtype(dtype):
                        valid = False
                        break
                can_resume = valid
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            can_resume = False

    split_dir.mkdir(parents=True, exist_ok=True)
    if can_resume:
        memmaps = {
            name: np.lib.format.open_memmap(split_dir / f"{name}.npy", mode="r+")
            for name in FRONTIER_FIELDS
        }
        done = np.lib.format.open_memmap(done_path, mode="r+")
        return memmaps, done

    # Clean initialization: preallocate all .npy files + done mask, then atomically commit index.json.
    index_path.unlink(missing_ok=True)
    memmaps = {}
    for name, (_, shape, dtype) in FRONTIER_FIELDS.items():
        mm = np.lib.format.open_memmap(
            split_dir / f"{name}.npy", mode="w+", dtype=dtype, shape=(count, *shape)
        )
        mm.flush()
        memmaps[name] = mm
    done = np.lib.format.open_memmap(done_path, mode="w+", dtype=np.bool_, shape=(count,))
    done[:] = False
    done.flush()
    _atomic_write_bytes(index_path, json.dumps(expected_index, separators=(",", ":")).encode())
    return memmaps, done


def _split_dir_name(split: str, keys: Sequence[str], stamps: Sequence[Tuple[int, int, int, int]]) -> str:
    payload = json.dumps(
        {"split": split, "keys": list(keys), "stamps": [list(s) for s in stamps]},
        separators=(",", ":"),
    ).encode()
    return f"{split}-{hashlib.sha256(payload).hexdigest()[:16]}"


@torch.inference_mode()
def extract_split(
    split: str,
    samples: Sequence[Tuple[str, Path, Path, Tuple[int, int, int, int]]],
    pool_root: Path,
    model,
    teacher,
    feature_builder,
    device: torch.device,
    *,
    batch_size: int,
    num_workers: int,
    max_batches: Optional[int] = None,
) -> Tuple[str, int, int]:
    """Extract one split into resumable FP32 memmaps. Returns (split_dir_rel, total, newly_written)."""
    keys = [item[0] for item in samples]
    stamps = [item[3] for item in samples]
    rel_dir = _split_dir_name(split, keys, stamps)
    split_dir = pool_root / rel_dir
    memmaps, done = _open_or_init_split_memmaps(split_dir, keys, stamps)

    pending_indices = np.flatnonzero(~done).tolist()
    already_done = len(samples) - len(pending_indices)
    print(
        f"[{split}] total={len(samples)} | done={already_done} | pending={len(pending_indices)} "
        f"| batch_size={batch_size} | num_workers={num_workers} | dir={rel_dir}",
        flush=True,
    )
    if not pending_indices:
        return rel_dir, len(samples), 0

    pending_items = [(idx, samples[idx][1], samples[idx][2]) for idx in pending_indices]
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(_SourceBatchDataset(pending_items, feature_builder), **loader_kwargs)

    written = 0
    t_start = time.perf_counter()
    for batch_num, (slot_indices, features, teacher_trajectories) in enumerate(loader, 1):
        idxs = slot_indices.numpy()
        ego_raw = features["ego_status"].detach().to(device="cpu", dtype=torch.float32).numpy()
        dev_features = {k: v.to(device, non_blocking=True) for k, v in features.items()}
        anchors = teacher_trajectories.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=False):
            scene, _, poses, _ = model.fixed_candidates(dev_features)
            if scene.dtype != torch.float32 or poses.dtype != torch.float32:
                raise RuntimeError(
                    f"Frontier pre-extraction requires strict FP32; got scene={scene.dtype}, poses={poses.dtype}"
                )
            labels = teacher.label(
                dev_features,
                native=False,
                ghost_candidates=poses,
                native_anchors=anchors,
                scene_tokens=dev_features.get("teacher_scene_tokens"),
                scene_valid=dev_features.get("teacher_scene_valid"),
            )

        row_batch = {
            "scene_tokens": scene.detach().float().cpu().numpy(),
            "ego_status": ego_raw,
            "trajectory_candidates": poses.detach().float().cpu().numpy(),
            "student_subscore_logits": labels["student_subscore_logits"].detach().float().cpu().numpy(),
            "student_teacher_latent": labels["student_teacher_latent"].detach().float().cpu().numpy(),
            "teacher_trajectories": labels["teacher_trajectories"].detach().float().cpu().numpy(),
            "teacher_subscore_logits": labels["teacher_subscore_logits"].detach().float().cpu().numpy(),
            "native_teacher_latent": labels["native_teacher_latent"].detach().float().cpu().numpy(),
        }

        batch_len = len(idxs)
        for name, (_, shape, dtype) in FRONTIER_FIELDS.items():
            arr = np.ascontiguousarray(row_batch[name], dtype=dtype)
            if arr.shape != (batch_len, *shape) or not np.isfinite(arr).all():
                bad_keys = [keys[i] for i in idxs[:4]]
                raise ValueError(
                    f"Invalid or non-finite {name} (shape={arr.shape}, expected={(batch_len, *shape)}) for {bad_keys}"
                )
            row_batch[name] = arr

        # Crash-safe commit order: write and flush all payload memmaps first, then commit done flags.
        for name, arr in row_batch.items():
            memmaps[name][idxs] = arr
            memmaps[name].flush()
        done[idxs] = True
        done.flush()

        written += batch_len
        if written == len(pending_indices) or batch_num % 32 == 0 or batch_num == 1:
            elapsed = max(1e-6, time.perf_counter() - t_start)
            rate = written / elapsed
            remaining = len(pending_indices) - written
            eta = remaining / rate if rate > 0 else float("inf")
            print(
                f"[{split}] {already_done + written}/{len(samples)} "
                f"(+{written}/{len(pending_indices)}) | {rate:.2f} samples/s | ETA {eta / 60:.1f} min",
                flush=True,
            )
        if max_batches is not None and batch_num >= max_batches:
            break

    if max_batches is None and not bool(done.all()):
        missing = int((~done).sum())
        raise RuntimeError(f"Split {split} finished with {missing} incomplete rows under {split_dir}")
    return rel_dir, len(samples), written


class FrontierPoolDataset(Dataset):
    """Zero-decompression, multi-worker-safe read-only memmap dataset for Frontier selector replay."""

    def __init__(self, manifest_path: Path, manifest: Mapping, split: str):
        self.manifest_path = Path(manifest_path).resolve()
        self.root = self.manifest_path.parent.parent
        self.split = split
        split_meta = manifest["splits"][split]
        self.split_dir = self.root / split_meta["dir"]
        self.count = int(split_meta["count"])
        self.keys = list(split_meta["keys"])
        self.source_sha256 = manifest["source_sha256"]
        self.teacher_sha256 = manifest["teacher_sha256"]
        self.feature_names = tuple(
            name for name, (group, _, _) in FRONTIER_FIELDS.items() if group == "features"
        )
        self.target_names = tuple(
            name for name, (group, _, _) in FRONTIER_FIELDS.items() if group == "targets"
        )
        self._field_paths = {name: self.split_dir / f"{name}.npy" for name in FRONTIER_FIELDS}
        # Opened lazily per process so DataLoader fork/spawn never shares memmap file descriptors.
        self._memmaps: Optional[Dict[str, np.memmap]] = None
        self._pid: Optional[int] = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_memmaps"] = None
        state["_pid"] = None
        return state

    def _ensure_open(self) -> Dict[str, np.memmap]:
        pid = os.getpid()
        if self._memmaps is None or self._pid != pid:
            self._memmaps = {
                name: np.load(path, mmap_mode="r") for name, path in self._field_paths.items()
            }
            self._pid = pid
        return self._memmaps

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        memmaps = self._ensure_open()
        features = {
            name: torch.from_numpy(np.array(memmaps[name][index], copy=True))
            for name in self.feature_names
        }
        targets = {
            name: torch.from_numpy(np.array(memmaps[name][index], copy=True))
            for name in self.target_names
        }
        return features, targets


def frontier_replay_datasets(
    manifest_path,
    checkpoint_path,
    teacher_path,
    train_logs: Iterable[str],
    val_logs: Iterable[str],
) -> Tuple[FrontierPoolDataset, FrontierPoolDataset]:
    """Validate Frontier pool integrity (source/teacher SHA-256, split disjointness, shapes) and open datasets."""
    manifest_path = Path(manifest_path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frontier pool manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != FRONTIER_SCHEMA_VERSION or manifest.get("format") != FRONTIER_FORMAT:
        raise ValueError(f"Unsupported Frontier pool manifest schema/format in {manifest_path}")
    identity = manifest.get("identity", {})
    if identity.get("precision") != "fp32" or identity.get("prior") != "eval-seed0":
        raise ValueError(f"Unexpected Frontier pool identity in {manifest_path}: {identity}")

    if not checkpoint_path or not Path(checkpoint_path).is_file():
        raise ValueError(f"Frontier replay requires an existing producer checkpoint_path (got {checkpoint_path!r})")
    if manifest.get("source_sha256") != file_digest(checkpoint_path):
        raise ValueError("Frontier pool and configured producer checkpoint have different SHA-256 digests")

    if not teacher_path or not Path(teacher_path).is_file():
        raise ValueError(f"Frontier replay requires an existing teacher_checkpoint_path (got {teacher_path!r})")
    if manifest.get("teacher_sha256") != file_digest(teacher_path):
        raise ValueError("Frontier pool and configured teacher checkpoint have different SHA-256 digests")

    allowed_train, allowed_val = set(train_logs), set(val_logs)
    if allowed_train & allowed_val:
        raise ValueError("Train and validation driving logs overlap")

    root = manifest_path.parent.parent
    seen_keys = {}
    for split, allowed in (("train", allowed_train), ("val", allowed_val)):
        split_meta = manifest.get("splits", {}).get(split)
        if not split_meta:
            raise ValueError(f"Missing {split} split metadata in {manifest_path}")
        keys = split_meta.get("keys", [])
        count = int(split_meta.get("count", 0))
        if count <= 0 or len(keys) != count:
            raise ValueError(f"Invalid or empty {split} split in {manifest_path}")
        bad_log = next((k for k in keys if k.split("/", 1)[0] not in allowed), None)
        if bad_log is not None:
            raise ValueError(f"Sample {bad_log!r} in {split} split is outside configured {split}_logs")
        seen_keys[split] = set(keys)
        if len(seen_keys[split]) != count:
            raise ValueError(f"Duplicate sample keys detected in {split} split of {manifest_path}")

        split_dir = root / split_meta["dir"]
        done_path = split_dir / "done.npy"
        if done_path.is_file():
            done = np.load(done_path, mmap_mode="r")
            if done.shape != (count,) or not bool(done.all()):
                raise ValueError(
                    f"Incomplete Frontier pool split {split} under {split_dir}. "
                    "Re-run scripts/data/prepare_dino_drift_frontier.sh"
                )
        for name, (_, shape, dtype) in FRONTIER_FIELDS.items():
            field_path = split_dir / f"{name}.npy"
            if not field_path.is_file():
                raise FileNotFoundError(
                    f"Missing Frontier pool array {field_path}. Run scripts/data/prepare_dino_drift_frontier.sh"
                )
            arr = np.load(field_path, mmap_mode="r")
            if arr.shape != (count, *shape) or arr.dtype != np.dtype(dtype):
                raise ValueError(
                    f"Corrupted shape/dtype in {field_path}: got {arr.shape}/{arr.dtype}, "
                    f"expected {(count, *shape)}/{np.dtype(dtype)}"
                )

    if seen_keys["train"] & seen_keys["val"]:
        raise ValueError("Train and validation sample keys overlap in Frontier pool manifest")

    return (
        FrontierPoolDataset(manifest_path, manifest, "train"),
        FrontierPoolDataset(manifest_path, manifest, "val"),
    )


def write_frontier_manifest(
    pool_root: Path,
    *,
    source_sha: str,
    teacher_sha: str,
    source_epoch: int,
    source_step: int,
    identity: Mapping,
    splits: Mapping[str, Tuple[str, Sequence[str]]],
    device: str,
    batch_size: int,
) -> Path:
    """Write the content-addressed manifest JSON atomically and return its path."""
    manifest = {
        "schema": FRONTIER_SCHEMA_VERSION,
        "format": FRONTIER_FORMAT,
        "source_sha256": source_sha,
        "teacher_sha256": teacher_sha,
        "source_epoch": int(source_epoch),
        "source_step": int(source_step),
        "bytes_per_sample": BYTES_PER_SAMPLE,
        "extract_device": str(device),
        "extract_batch_size": int(batch_size),
        "identity": dict(identity),
        "fields": {
            name: {"group": group, "shape": list(shape), "dtype": np.dtype(dtype).name}
            for name, (group, shape, dtype) in FRONTIER_FIELDS.items()
        },
        "splits": {
            split: {
                "dir": rel_dir,
                "count": len(keys),
                "log_names": sorted({k.split("/", 1)[0] for k in keys}),
                "keys": list(keys),
            }
            for split, (rel_dir, keys) in splits.items()
        },
    }
    encoded = json.dumps(manifest, separators=(",", ":")).encode()
    manifest_digest = hashlib.sha256(encoded).hexdigest()
    sets_dir = pool_root / "sets"
    sets_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = sets_dir / f"{manifest_digest[:20]}.json"
    _atomic_write_bytes(manifest_path, encoded)
    return manifest_path


def main():
    from .dino_drift_agent import DinoDriftAgent
    from .dino_drift_config import DinoDriftConfig
    from .dino_drift_features import DinoDriftFeatureBuilder, DinoDriftTeacherTargetBuilder
    from .teacher_adapter import TeacherAdapter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Frozen source planner checkpoint (e.g. crzr_drift_ep19.ckpt)")
    parser.add_argument("--teacher", type=Path, required=True, help="World4Scorer teacher checkpoint")
    parser.add_argument("--feature-cache", type=Path, required=True, help="Existing dino_w4s_cache_v1 directory")
    parser.add_argument("--output", type=Path, required=True, help="Output root directory (e.g. data/frontier_pool)")
    parser.add_argument("--ready-file", type=Path, required=True, help="Output ready.txt pointer file")
    parser.add_argument("--train-test-split", default="navtrain", help="NAVSIM split name (default: navtrain)")
    parser.add_argument("--log-split-yaml", type=Path, default=None, help="Optional override for train/val log split YAML")
    parser.add_argument("--batch-size", default="auto", help="Extraction batch size: 'auto' or positive integer")
    parser.add_argument("--num-workers", type=int, default=min(6, os.cpu_count() or 1), help="DataLoader workers")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit-train", type=int, default=None, help="Optional train sample cap for smoke tests")
    parser.add_argument("--limit-val", type=int, default=None, help="Optional val sample cap for smoke tests")
    parser.add_argument("--image-size", nargs=2, type=int, default=(1148, 672), metavar=("WIDTH", "HEIGHT"))
    args = parser.parse_args()

    if args.num_workers < 0 or any(n is not None and n < 1 for n in (args.limit_train, args.limit_val)):
        parser.error("--num-workers must be >= 0 and optional --limit-train/--limit-val must be positive")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    batch_size = parse_batch_size(args.batch_size, device)
    print(
        f"Frontier FP32 pool extraction | device={device} | batch_size={batch_size} "
        f"| num_workers={args.num_workers} | bytes/sample={BYTES_PER_SAMPLE}",
        flush=True,
    )

    output_root = args.output.resolve()
    source, source_sha, epoch, step = pin_source_checkpoint(args.checkpoint, output_root / "sources")
    teacher_path = args.teacher.resolve()
    teacher_sha = file_digest(teacher_path)

    cfg = DinoDriftConfig(
        freeze_proposal_frontend=True,
        use_cached_teacher_scene=True,
        teacher_checkpoint_path=str(teacher_path),
        image_size=tuple(args.image_size),
        debug_check_finite=True,
    )
    feature_builder = DinoDriftFeatureBuilder(cfg)
    teacher_builder = DinoDriftTeacherTargetBuilder(cfg)
    pixel_filename = feature_builder.get_unique_name() + ".gz"
    teacher_filename = teacher_builder.get_unique_name() + ".gz"

    train_logs, val_logs, allowed_logs, allowed_tokens = load_log_splits(args.train_test_split, args.log_split_yaml)
    groups = discover_split_samples(
        args.feature_cache,
        pixel_filename,
        teacher_filename,
        train_logs,
        val_logs,
        allowed_logs=allowed_logs,
        allowed_tokens=allowed_tokens,
        limit_train=args.limit_train,
        limit_val=args.limit_val,
    )

    identity = {
        "schema": FRONTIER_SCHEMA_VERSION,
        "producer": source_sha,
        "teacher": teacher_sha,
        "image_size": list(cfg.image_size),
        "precision": "fp32",
        "prior": "eval-seed0",
    }
    pool_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    pool_root = output_root / pool_hash
    pool_root.mkdir(parents=True, exist_ok=True)

    total_samples = len(groups["train"]) + len(groups["val"])
    total_gib = total_samples * BYTES_PER_SAMPLE / (1024 ** 3)
    print(
        f"Pool root: {pool_root} | train={len(groups['train'])} | val={len(groups['val'])} "
        f"| estimated_size={total_gib:.2f} GiB",
        flush=True,
    )

    # Check if any work is pending before loading GPU models.
    needs_model = False
    for split in ("train", "val"):
        keys = [item[0] for item in groups[split]]
        stamps = [item[3] for item in groups[split]]
        split_dir = pool_root / _split_dir_name(split, keys, stamps)
        done_path = split_dir / "done.npy"
        index_path = split_dir / "index.json"
        if not (done_path.is_file() and index_path.is_file()):
            needs_model = True
            break
        done = np.load(done_path, mmap_mode="r")
        if done.shape != (len(keys),) or not bool(done.all()):
            needs_model = True
            break

    model = teacher = None
    if needs_model:
        agent = DinoDriftAgent(cfg, checkpoint_path=str(source))
        model = agent._model.eval().to(device)
        teacher = TeacherAdapter(agent.config)

    split_records: Dict[str, Tuple[str, List[str]]] = {}
    for split in ("train", "val"):
        rel_dir, _, _ = extract_split(
            split,
            groups[split],
            pool_root,
            model,
            teacher,
            feature_builder,
            device,
            batch_size=batch_size,
            num_workers=args.num_workers,
        )
        split_records[split] = (rel_dir, [item[0] for item in groups[split]])

    manifest_path = write_frontier_manifest(
        pool_root,
        source_sha=source_sha,
        teacher_sha=teacher_sha,
        source_epoch=epoch,
        source_step=step,
        identity=identity,
        splits=split_records,
        device=str(device),
        batch_size=batch_size,
    )
    args.ready_file.parent.mkdir(parents=True, exist_ok=True)
    write_ready(args.ready_file, source, manifest_path)


if __name__ == "__main__":
    main()
