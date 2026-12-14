"""Deterministic recording-level cross-fitting for the NAVSIM navtrain token set."""
import collections
import hashlib
import json
import re
from pathlib import Path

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
                if not all((entry / filename).is_file() for filename in fields):
                    if entry.name in allowed_tokens:
                        raise FileNotFoundError(f"Incomplete CRZR cache: {entry}")
                    continue
                keys.append(f"{log}/{entry.name}")
        return keys
    groups = make_plan(scan(train), scan(val), folds)
    check_navtrain(groups)
    return groups


def validate_manifest(manifest, groups):
    """Bind each row to its producer, key and FP32 candidate pool before training."""
    check_navtrain(groups)
    spec = manifest["identity"]
    if (spec["schema"], spec["dtype"], spec["batch"], spec["prior"]) != (1, "fp32", 1, "eval-seed0"):
        raise ValueError("Unexpected Frontier extraction format")
    sources = manifest["sources"]
    if (set(sources) != set(fold_names(groups) + ["full"])
            or len(set(s["sha256"] for s in sources.values())) != len(sources)
            or set(manifest["groups"]) != set(groups)):
        raise ValueError("Missing or duplicate CRZR producers or folds")
    plan_hash = digest(groups)
    for name, source in sources.items():
        if (source["train_logs"] != fit_logs(groups, name) or source["plan"] != plan_hash
                or source["teacher"] != manifest["teacher"]):
            raise ValueError(f"Invalid producer scope: {name}")
    root = Path("cache") / digest(spec)[:20]
    for name, rows in manifest["groups"].items():
        if [row[0] for row in rows] != groups[name]:
            raise ValueError(f"Unexpected row order, missing or duplicate key in {name}")
        producer = sources.get(name, sources["full"])["sha256"]
        for key, scored in rows:
            prefix = str(root / producer / key)
            if not scored.startswith(prefix) or not re.fullmatch(r"-[0-9a-f]{16}\.npz", scored[len(prefix):]):
                raise ValueError(f"Wrong producer or token for {scored}")
