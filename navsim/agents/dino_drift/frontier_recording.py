"""Deterministic recording-level cross-fitting for the NAVSIM navtrain token set."""
import collections
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .frontier_pool_cache import _atomic_write_bytes, load_log_splits


def recording_id(log):
    match = re.fullmatch(r"(.+_veh-\d+)_\d+_\d+", log)
    if not match:
        raise ValueError(f"Unknown NAVSIM recording name: {log}")
    return match[1]


def _assign(keys, count):
    by_recording = collections.defaultdict(list)
    for key in keys:
        log, _ = key.split("/")
        by_recording[recording_id(log)].append(key)
    if not 2 <= count <= len(by_recording):
        raise ValueError("Need at least one distinct recording per fold and at least two folds")
    # Longest first. No model predictions, labels, filesystem order or seed search.
    bins = [[] for _ in range(count)]
    for record in sorted(by_recording, key=lambda r: (-len(by_recording[r]), r)):
        min(bins, key=len).extend(by_recording[record])
    return [sorted(group) for group in bins]


def make_plan(train, val, folds):
    tokens = [key.split("/")[1] for key in train + val]
    if len(set(tokens)) != len(tokens):
        raise ValueError("Duplicate scene token")
    if {recording_id(k.split("/")[0]) for k in train} & {recording_id(k.split("/")[0]) for k in val}:
        raise ValueError("Train/validation recording overlap")
    groups = {f"fold_{i}": keys for i, keys in enumerate(_assign(train, folds))}
    groups["val"], groups["calibration"] = _assign(val, 2)
    return groups


def logs(keys):
    return sorted({key.split("/")[0] for key in keys})


def fit_logs(groups, producer):
    if producer != "full" and producer not in fold_names(groups):
        raise ValueError(f"Unknown CRZR producer {producer}")
    return logs(k for name in fold_names(groups) if name != producer for k in groups[name])


def fold_names(groups):
    return sorted(name for name in groups if name.startswith("fold_"))


def check_navtrain(groups):
    train, val, allowed_logs, allowed_tokens = load_log_splits("navtrain")
    train_keys = [key for name in fold_names(groups) for key in groups[name]]
    val_keys = groups["val"] + groups["calibration"]
    if (set(logs(train_keys)) != set(train) & allowed_logs or set(logs(val_keys)) != set(val) & allowed_logs
            or {k.split("/")[1] for k in train_keys + val_keys} != allowed_tokens):
        raise ValueError("Require the complete official navtrain log and token set")
    if groups != make_plan(train_keys, val_keys, len(fold_names(groups))):
        raise ValueError("Unexpected fold or held-out recording assignments")


def write_once(path, data):
    payload = json.dumps(data, sort_keys=True, indent=2).encode()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f"Refusing to replace a different experiment at {path}")
    if not path.exists():
        _atomic_write_bytes(path, payload)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def plan_from_cache(cache, folds):
    train, val, allowed_logs, allowed_tokens = load_log_splits("navtrain")
    fields = ("dino_drift_feature_v1.gz", "dino_drift_teacher_w4s_v1.gz",
              "dino_drift_target_v1.gz", "dino_drift_future_emb_v1.gz")
    # CacheOnlyDataset filters by log only, so extra usable tokens must not pass silently.
    def scan(log_names):
        keys = []
        for log in sorted(set(log_names) & allowed_logs):
            for entry in (Path(cache) / log).iterdir():
                if not entry.is_dir():
                    continue
                if not all((entry / filename).is_file() and (entry / filename).stat().st_size > 0 for filename in fields):
                    if entry.name in allowed_tokens:
                        raise FileNotFoundError(f"Incomplete CRZR cache: {entry}")
                    continue
                keys.append(f"{log}/{entry.name}")
        return keys
    groups = make_plan(scan(train), scan(val), folds)
    check_navtrain(groups)
    return groups


def split_keys(groups):
    return {
        "train": sorted(key for fold in fold_names(groups) for key in groups[fold]),
        "val": sorted(groups["val"] + groups.get("calibration", [])),
    }


def group_rows(groups, sources):
    """Training folds share a sorted array. Validation and calibration share another."""
    positions = {key: i for keys in split_keys(groups).values() for i, key in enumerate(keys)}
    return {name: dict(producer=sources.get(name, sources["full"])["sha256"],
                       rows=[positions[key] for key in keys]) for name, keys in groups.items()}


def validate_manifest(manifest, groups):
    check_navtrain(groups)
    if manifest.get("format") != "frontier_recording_fp32":
        raise ValueError("Run scripts/data/prepare_dino_drift_frontier.sh before training")
    sources = manifest["sources"]
    if (set(sources) != set(fold_names(groups) + ["full"])
            or len(set(s["sha256"] for s in sources.values())) != len(sources)):
        raise ValueError("Missing or duplicate CRZR producers")
    plan_hash = digest(groups)
    for name, source in sources.items():
        if (source["train_logs"] != fit_logs(groups, name) or source["plan"] != plan_hash
                or source["teacher"] != manifest["teacher"]):
            raise ValueError(f"Invalid producer scope: {name}")
    if manifest["groups"] != group_rows(groups, sources):
        raise ValueError("Wrong producer or row assignment")


# Use the original pool's contiguous NPY arrays. Each row has two independent receipts:
# a changed metric cache does not require another vision pass.
FEATURES = ("scene_tokens", "ego_status", "trajectory_candidates")
TRUTH = ("pdm_subscores", "pdms")
FIELDS = {
    "scene_tokens": (np.float32, (64, 256)),
    "ego_status": (np.float32, (4, 11)),
    "trajectory_candidates": (np.float32, (20, 8, 3)),
    "pdm_subscores": (np.float32, (20, 6)),
    "pdms": (np.float64, (20,)),
    "status": (np.dtype([("features", "S32"), ("truth", "S32"), ("batch", "i2"), ("chosen", "i2")]), ()),
}


def open_arrays(files, size, *, writable=False):
    """Open in place. Only a missing or unreadable field can need a replacement file."""
    result = {}
    for name, (dtype, dims) in FIELDS.items():
        path = Path(files[name])
        shape = (size, *dims)
        try:
            array = np.load(path, mmap_mode="r+" if writable else "r", allow_pickle=False)
            if array.shape != shape or array.dtype != dtype:
                raise ValueError(f"Invalid shape or dtype: {path}")
        except (FileNotFoundError, ValueError, EOFError):
            if not writable:
                raise
            path.parent.mkdir(parents=True, exist_ok=True)
            array = np.lib.format.open_memmap(path, mode="w+", shape=shape, dtype=dtype)
        result[name] = array
    return result


def receipt(key, source, path, arrays, fields, i):
    """Bind the row's actual bytes, input stamp and producer to the scene key."""
    stat = path.stat()
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{key}/{source}/{stat.st_size}/{stat.st_mtime_ns}".encode())
    for name in fields:
        h.update(arrays[name][i])
    return h.hexdigest().encode()


def valid_scores(subscores, pdms):
    nc, dac, _, ttc, ep, comfort = np.moveaxis(subscores.astype(np.float64), -1, 0)
    expected = nc * dac * (5 * ttc + 5 * ep + 2 * comfort) / 12
    return (np.all((subscores >= 0) & (subscores <= 1), axis=(-2, -1))
            & np.all((pdms >= 0) & (pdms <= 1) & (abs(pdms - expected) <= 1e-7), axis=-1))
