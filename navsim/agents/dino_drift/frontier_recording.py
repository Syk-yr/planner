"""Recording-disjoint Frontier caching, producer verification, dataset and frozen audit."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import logging
import multiprocessing
import os
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
import yaml

from .frontier_pool_cache import _atomic_write_bytes, load_log_splits
from .frontier_scorer import FrontierScorer, PDM_COLUMNS, build_frontier_scorer, conditional_pdm_bce
from .image_codec import load_pickle_gz
from .pdm_pool_cache import file_digest, score_candidates
from .pdm_selector_metrics import build_log, complete_metric

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Deterministic recording-level split and manifest validation
# ---------------------------------------------------------------------------

def recording_id(log):
    match = re.fullmatch(r"(.+_veh-\d+)_\d+_\d+", log)
    if not match:
        raise ValueError(f"Unknown NAVSIM recording name: {log}")
    return match[1]


def _assign(keys, count):
    by_recording = defaultdict(list)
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


def fold_names(groups):
    return sorted(name for name in groups if name.startswith("fold_"))


def fit_logs(groups, producer):
    if producer != "full" and producer not in fold_names(groups):
        raise ValueError(f"Unknown CRZR producer {producer}")
    return logs(k for name in fold_names(groups) if name != producer for k in groups[name])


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


def write_json(path, data):
    _atomic_write_bytes(path, json.dumps(data, sort_keys=True, indent=2).encode())


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def plan_from_cache(cache, folds):
    train, val, allowed_logs, allowed_tokens = load_log_splits("navtrain")
    fields = ("dino_drift_feature_v1.gz", "dino_drift_teacher_w4s_v1.gz",
              "dino_drift_target_v1.gz", "dino_drift_future_emb_v1.gz")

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
    """Training split shares one sorted array; validation split shares another. Both use on-policy full CRZR."""
    positions = {key: i for keys in split_keys(groups).values() for i, key in enumerate(keys)}
    full_sha = sources["full"]["sha256"]
    return {name: dict(producer=full_sha, rows=[positions[key] for key in keys]) for name, keys in groups.items()}


def validate_manifest(manifest, groups):
    check_navtrain(groups)
    if manifest.get("format") != "frontier_recording_fp32":
        raise ValueError("Run scripts/data/prepare_dino_drift_frontier.sh before training")
    sources = manifest["sources"]
    if "full" not in sources:
        raise ValueError("Missing full CRZR producer")
    plan_hash = digest(groups)
    full = sources["full"]
    if (full["train_logs"] != fit_logs(groups, "full") or full["plan"] != plan_hash
            or full["teacher"] != manifest["teacher"]):
        raise ValueError("Invalid producer scope: full")
    if manifest["groups"] != group_rows(groups, sources):
        raise ValueError("Wrong producer or row assignment")


# ---------------------------------------------------------------------------
# Contiguous NPY storage and row-level receipts
# ---------------------------------------------------------------------------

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
    """Open in place. Only a missing or unreadable field creates a replacement file."""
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


def storage(root, groups):
    """Use bound array paths from storage.json when present; fresh pools are self-contained."""
    path = Path(root) / "storage.json"
    if not path.exists():
        return {name: {field: str(Path(root) / name / f"{field}.npy") for field in FIELDS}
                for name, keys in split_keys(groups).items() if keys}
    layout = json.loads(path.read_text())
    if layout["keys"] != digest(split_keys(groups)):
        raise ValueError("Refusing to overwrite arrays with a different log/token order")
    return layout["files"]


# ---------------------------------------------------------------------------
# CRZR producer verification (read-only; training is always run via run_training.py)
# ---------------------------------------------------------------------------

def validate_fit(config, expected_logs, epochs, *, full_sha256=None):
    trainer = config["trainer"]["params"]
    agent_cfg = config["agent"]["config"]
    freeze_vision = bool(agent_cfg.get("freeze_vision", False))
    ckpt = config["agent"]["checkpoint_path"]
    if (sorted(config["train_logs"]) != expected_logs or config["val_logs"] or trainer["limit_val_batches"]
            or trainer["max_epochs"] != epochs or config["ckpt_path"]
            or agent_cfg["architecture_mode"] != "crzr"):
        raise ValueError("Wrong CRZR training logs, validation, resume or epoch budget")
    if freeze_vision:
        if not ckpt or not Path(ckpt).is_file():
            raise ValueError("Frozen-vision CRZR fold requires the full CRZR checkpoint_path")
        if full_sha256 is not None and file_digest(ckpt) != full_sha256:
            raise ValueError("Frozen-vision CRZR fold must share the exact full CRZR vision weights")
    elif ckpt:
        raise ValueError("Full-model CRZR fold must not warm-start from a checkpoint")


def full_source(checkpoint, groups, *, exp_root, cache, teacher, epochs):
    """Reuse an existing final-epoch full-train CRZR EMA checkpoint after verifying its scope."""
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        return None
    sha = file_digest(checkpoint)
    step = torch.load(checkpoint, map_location="meta", weights_only=True, mmap=True)
    epoch = step["epoch"]
    supplied = os.environ.get("PDM_SOURCE_RUN")
    runs = [Path(supplied)] if supplied else list((Path(exp_root) / f"crzr_drift_ep{epochs}").glob("*/"))
    matches = [run for run in runs for ckpt in run.glob(
        f"lightning_logs/version_*/checkpoints/epoch={epoch}-step={step['global_step']}.ckpt")
        if file_digest(ckpt) == sha]
    if len(matches) != 1:
        raise ValueError("Set PDM_SOURCE_RUN to the original CRZR run matching CKPT")
    run, = matches
    config = run / "code/hydra/config.yaml"
    cfg = yaml.load(config.read_text(), Loader=yaml.CSafeLoader)
    agent = cfg["agent"]["config"]
    run_cache = Path(cfg["cache_path"]).resolve()
    available = {p.name for p in run_cache.iterdir() if p.is_dir()}
    train = sorted(available.intersection(cfg["train_logs"]))
    expected = sum(len(groups[f]) for f in fold_names(groups))
    callbacks = [v for k, v in step["callbacks"].items() if k.startswith("ModelCheckpoint")]
    if (run_cache != Path(cache).resolve() or train != fit_logs(groups, "full")
            or set(train).intersection(cfg["val_logs"]) or not cfg["use_cache_without_dataset"]
            or cfg["ckpt_path"] or cfg["agent"]["checkpoint_path"]
            or agent["architecture_mode"] != "crzr" or not agent["use_ema"] or not step.get("ema_state_dict")
            or Path(agent["teacher_checkpoint_path"]).resolve() != Path(teacher).resolve()
            or epoch + 1 != cfg["trainer"]["params"]["max_epochs"] or epoch + 1 != epochs
            or not callbacks or any(c["monitor"] is not None for c in callbacks)
            or f"Num training samples: {expected}\n" not in (run / "run_training.log").read_text()):
        raise ValueError("Existing CRZR is not the final unmonitored EMA for the training records")
    logger.info("full: reuse %s (epoch %d, %d logs, %d scenes)", checkpoint, epoch, len(train), expected)
    return dict(train_logs=train, epochs=epochs, config_sha256=file_digest(config),
                teacher=file_digest(teacher), checkpoint=str(checkpoint), sha256=sha, plan=digest(groups))


def inspect_producer(pool, groups, name, *, epochs, teacher, cache, full_sha256=None):
    """Inspect <pool>/producers/<name> and return verified metadata, or None if missing/incomplete."""
    pool = Path(pool).resolve()
    run = pool / "producers" / name
    config = run / "code/hydra/config.yaml"
    if not config.is_file():
        return None
    try:
        cfg = yaml.load(config.read_text(), Loader=yaml.CSafeLoader)
        expected = fit_logs(groups, name)
        validate_fit(cfg, expected, epochs, full_sha256=full_sha256)
        if Path(cfg["cache_path"]).resolve() != Path(cache).resolve():
            return None
        if Path(cfg["agent"]["config"]["teacher_checkpoint_path"]).resolve() != Path(teacher).resolve():
            return None
        ckpts = sorted(run.glob(f"lightning_logs/version_*/checkpoints/epoch={epochs - 1}-step=*.ckpt"))
        if len(ckpts) != 1:
            return None
        ckpt = ckpts[0]
        meta = torch.load(ckpt, map_location="meta", weights_only=True, mmap=True)
        if meta.get("epoch") != epochs - 1 or not meta.get("ema_state_dict"):
            return None
        freeze_vision = bool(cfg["agent"]["config"].get("freeze_vision", False))
        info = dict(
            train_logs=expected,
            epochs=epochs,
            config_sha256=file_digest(config),
            teacher=file_digest(teacher),
            checkpoint=str(ckpt.relative_to(pool)),
            sha256=file_digest(ckpt),
            plan=digest(groups),
            freeze_vision=freeze_vision,
        )
        if freeze_vision:
            info["frozen_vision_source"] = file_digest(cfg["agent"]["checkpoint_path"])
        write_json(run / "producer.json", info)
        return info
    except (OSError, ValueError, KeyError, RuntimeError, yaml.YAMLError) as exc:
        logger.warning("Producer %s under %s is incomplete or invalid (%s)", name, run, exc)
        return None


def resolve_producers(pool, groups, *, checkpoint, exp_root, cache, teacher, epochs):
    """Resolve and validate the on-policy full CRZR producer. Never trains models."""
    full = full_source(checkpoint, groups, exp_root=exp_root, cache=cache, teacher=teacher, epochs=epochs)
    if full is None:
        full = inspect_producer(pool, groups, "full", epochs=epochs, teacher=teacher, cache=cache)
    if full is None:
        raise FileNotFoundError(
            f"Missing or invalid full CRZR producer at {checkpoint}. "
            "Train full CRZR via 'bash scripts/training/run_dino_drift_training.sh crzr' first."
        )
    return {"full": full}


def prepare_fold_training_jobs(pool, cache, teacher, checkpoint, exp_root, folds, epochs, producer=None):
    """Return pending fold training jobs; reuse valid producers and remove incomplete runs."""
    pool = Path(pool).resolve()
    cache = Path(cache).resolve()
    teacher = Path(teacher).resolve()
    groups = plan_from_cache(cache, folds)
    write_once(pool / "plan.json", groups)
    paths = storage(pool, groups)
    write_once(pool / "storage.json", dict(keys=digest(split_keys(groups)), files=paths))

    full = full_source(checkpoint, groups, exp_root=exp_root, cache=cache, teacher=teacher, epochs=epochs)
    full_sha = full["sha256"] if full is not None else None
    names = fold_names(groups) + ([] if full else ["full"])
    if producer:
        if producer == "full" and full is not None:
            return []
        if producer not in names:
            raise ValueError(f"Unknown producer {producer!r}; choose from {names}")
        names = [producer]

    jobs = []
    for name in names:
        existing = inspect_producer(pool, groups, name, epochs=epochs, teacher=teacher, cache=cache,
                                    full_sha256=full_sha if name != "full" else None)
        if existing is not None:
            print(f"{name}: reuse {pool / existing['checkpoint']}", flush=True)
            continue
        run_dir = pool / "producers" / name
        if run_dir.exists():
            print(f"{name}: removing incomplete/invalid run at {run_dir} before retraining", flush=True)
            shutil.rmtree(run_dir)
        jobs.append(dict(name=name, output_dir=str(run_dir), train_logs=fit_logs(groups, name)))
    return jobs


# ---------------------------------------------------------------------------
# Pure data caching (called ONLY via navsim/planning/script/run_dataset_caching.py)
# ---------------------------------------------------------------------------

def metric_paths(metrics_root, navsim_logs, maps_root, keys, pool):
    from navsim.planning.scenario_builder.navsim_scenario import DUMMY_SCENARIO_TYPE

    metrics_root = Path(metrics_root)
    paths, missing = {}, defaultdict(list)
    for key in keys:
        log, token = key.split("/")
        path = metrics_root / log / DUMMY_SCENARIO_TYPE / token / "metric_cache.pkl"
        if not complete_metric(path):
            missing[log].append(token)
        paths[key] = path
    if missing:
        opts = dict(num_history_frames=4, num_future_frames=10, frame_interval=1, has_route=True)
        jobs = [(log, tokens, Path(navsim_logs), metrics_root, Path(maps_root), opts)
                for log, tokens in missing.items()]
        for _ in pool.map(build_log, jobs):
            pass
    return paths


def load_model(checkpoint, device):
    from .dino_drift_agent import DinoDriftAgent
    from .dino_drift_config import DinoDriftConfig

    return DinoDriftAgent(DinoDriftConfig(), checkpoint_path=str(checkpoint))._model.eval().to(device)


@torch.no_grad()
def extract(model, pixels, arrays, i, device):
    features = {k: v[None].to(device) for k, v in load_pickle_gz(pixels).items()}
    scene, _, poses, _ = model.fixed_candidates(features)
    for field, value in zip(FEATURES, (scene, features["ego_status"], poses)):
        row = value[0].cpu().numpy()
        if row.dtype != np.float32 or not np.isfinite(row).all():
            raise ValueError(f"Invalid {field} at {pixels}")
        arrays[field][i] = row


def has_cached_vision_row(arrays, i):
    scene, ego = arrays["scene_tokens"][i], arrays["ego_status"][i]
    return bool(np.isfinite(scene).all() and np.any(scene != 0) and np.isfinite(ego).all() and np.any(ego != 0))


@torch.no_grad()
def extract_candidates_from_scene(model, arrays, i, device):
    """Generate out-of-fold candidates directly from frozen full-CRZR scene_tokens (0 ViT compute)."""
    features = {
        "scene_tokens": torch.as_tensor(arrays["scene_tokens"][i], device=device)[None],
        "ego_status": torch.as_tensor(arrays["ego_status"][i], device=device)[None],
    }
    _, _, poses, _ = model.fixed_candidates(features)
    row = poses[0].cpu().numpy()
    if row.dtype != np.float32 or not np.isfinite(row).all():
        raise ValueError(f"Invalid trajectory_candidates at row {i}")
    arrays["trajectory_candidates"][i] = row


@torch.no_grad()
def choose(model, arrays, i, device):
    scene, ego, poses = (torch.as_tensor(arrays[k][i], device=device)[None] for k in FEATURES)
    return model.selector(poses, scene, ego[:, -1])["selected_index"].item()


def save_scores(job, arrays):
    i, signature, future = job
    subscores, pdms = future.result()
    if not valid_scores(subscores, pdms):
        raise ValueError(f"Invalid closed-loop scores at row {i}")
    arrays["pdm_subscores"][i] = subscores
    arrays["pdms"][i] = pdms
    arrays["status"][i]["truth"] = signature()


def build_group(args, name, keys, rows, source, arrays, pool, *, full_sha256=None):
    paths = metric_paths(args.metrics, args.navsim_logs, args.maps_root, keys, pool)
    pending = deque()
    model = None
    counts = Counter()
    force = bool(getattr(args, "force", False))
    reuse_cached_scene = bool(
        not force and full_sha256 and (
            source["sha256"] == full_sha256
            or (source.get("freeze_vision") and source.get("frozen_vision_source") == full_sha256)
        )
    )
    scene_verified = False
    for n, (key, i) in enumerate(zip(keys, rows, strict=True), 1):
        status = arrays["status"][i]
        pixels = args.cache / key / "dino_drift_feature_v1.gz"

        def features():
            return receipt(key, source["sha256"], pixels, arrays, FEATURES, i)

        # The pose bytes are part of the truth signature. Never attach labels to changed candidates.
        def truth(key=key, i=i):
            return receipt(key, "navsim-v1", paths[key], arrays, ("trajectory_candidates", *TRUTH), i)

        refresh = force or (status["features"] != features())
        if refresh or status["chosen"] < 0:
            if model is None:
                model = load_model(args.output / source["checkpoint"], args.device)
            if refresh:
                status["chosen"] = -1
                if reuse_cached_scene and has_cached_vision_row(arrays, i):
                    if not scene_verified:
                        with torch.no_grad():
                            f0 = {k: v[None].to(args.device) for k, v in load_pickle_gz(pixels).items()}
                            s0, _ = model.scene_inputs(f0)
                            diff = (s0[0].float().cpu().numpy() - arrays["scene_tokens"][i]).abs().max() if torch.is_tensor(arrays["scene_tokens"][i]) else np.abs(s0[0].float().cpu().numpy() - arrays["scene_tokens"][i]).max()
                            if float(diff) > 1e-3:
                                reuse_cached_scene = False
                            scene_verified = True
                    if reuse_cached_scene:
                        extract_candidates_from_scene(model, arrays, i, args.device)
                        counts["decoded"] += 1
                    else:
                        extract(model, pixels, arrays, i, args.device)
                        counts["extracted"] += 1
                else:
                    extract(model, pixels, arrays, i, args.device)
                    counts["extracted"] += 1
                status["features"] = features()
                status["batch"] = 1
            status["chosen"] = choose(model, arrays, i, args.device)
        if force or status["truth"] != truth():
            job = pool.submit(score_candidates, paths[key], arrays["trajectory_candidates"][i].copy())
            pending.append((i, truth, job))
            counts["scored"] += 1
        if len(pending) >= 2 * args.workers:
            save_scores(pending.popleft(), arrays)
        if n % 512 == 0:
            print(f"{name}: {n}/{len(keys)} {dict(counts)}", flush=True)
    for job in pending:
        save_scores(job, arrays)
    for array in arrays.values():
        array.flush()
    print(f"{name}: {len(keys)} rows, {counts['extracted']} vision+decode, "
          f"{counts['decoded']} decode-only, {counts['scored']} simulated", flush=True)


def build_pool(args, groups, sources, *, smoke=False):
    root = args.output / "smoke" if smoke else args.output
    files = storage(root, groups)
    assignment = group_rows(groups, sources)
    manifest = dict(format="frontier_recording_fp32", teacher=file_digest(args.teacher),
                    sources=sources, groups=assignment, files=files)
    keys = split_keys(groups)
    full_sha = sources["full"]["sha256"]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for split, paths in files.items():
            arrays = open_arrays(paths, len(keys[split]), writable=True)
            for name in (fold_names(groups) if split == "train" else ["val", "calibration"]):
                if name in groups:
                    build_group(args, name, groups[name], assignment[name]["rows"],
                                sources.get(name, sources["full"]), arrays, pool, full_sha256=full_sha)
    manifest["sha256"] = {s: {k: file_digest(p) for k, p in paths.items()} for s, paths in files.items()}
    manifest_path = root / "manifest.json"
    _atomic_write_bytes(manifest_path, json.dumps(manifest, sort_keys=True).encode())
    if smoke:
        write_json(root / "plan.json", groups)
    else:
        source = args.output / sources["full"]["checkpoint"]
        _atomic_write_bytes(args.ready_file, f"{source}\n{manifest_path}\n".encode())
    print(manifest_path, flush=True)
    return manifest_path


def ensure_train_vision_cache(args, groups, full):
    """Pre-extract full-CRZR scene_tokens + ego_status for missing/corrupted train rows only."""
    files = storage(args.output, groups)
    keys = split_keys(groups)["train"]
    arrays = open_arrays(files["train"], len(keys), writable=True)
    model = None
    extracted = 0
    for i, key in enumerate(keys):
        if not args.force and has_cached_vision_row(arrays, i):
            continue
        if model is None:
            model = load_model(args.output / full["checkpoint"], args.device)
        pixels = args.cache / key / "dino_drift_feature_v1.gz"
        extract(model, pixels, arrays, i, args.device)
        extracted += 1
        if extracted % 512 == 0:
            print(f"vision(train): extracted {extracted}/{len(keys)}", flush=True)
    for array in arrays.values():
        array.flush()
    print(f"vision(train): {len(keys)} rows, {extracted} extracted, {len(keys) - extracted} reused", flush=True)


def run_frontier_caching(cfg):
    """Hydra entrypoint invoked by navsim/planning/script/run_dataset_caching.py."""
    from types import SimpleNamespace
    from omegaconf import OmegaConf

    acfg = cfg.agent.config
    exp_root = Path(os.environ.get("NAVSIM_EXP_ROOT", Path(cfg.cache_path).parent)).resolve()
    pool = Path(cfg.cache_path).resolve()
    cache = Path(acfg.feature_cache_path or (exp_root / "dino_w4s_cache_v1")).resolve()
    teacher = Path(acfg.teacher_checkpoint_path).resolve()
    metrics = Path(acfg.frontier_metric_cache_path or (exp_root / "pdm_selector_metrics")).resolve()
    navsim_logs = Path(cfg.navsim_log_path).resolve()
    maps_root = Path(os.environ.get("NUPLAN_MAPS_ROOT", exp_root / "maps")).resolve()
    os.environ["NUPLAN_MAPS_ROOT"] = str(maps_root)
    checkpoint = Path(cfg.agent.checkpoint_path or (exp_root / "ckpt/crzr_drift_ep19.ckpt")).resolve()
    ready_file = Path(acfg.frontier_ready_file).resolve() if acfg.frontier_ready_file else (pool / "ready.txt")
    workers = int(OmegaConf.select(cfg, "dataloader.params.num_workers", default=4))
    if workers < 1:
        raise ValueError("dataloader.params.num_workers must be positive")

    folds = int(acfg.frontier_folds)
    step = str(acfg.frontier_step)
    groups = plan_from_cache(cache, folds)
    for split, keys in groups.items():
        names = logs(keys)
        print(f"{split}: {len(keys)} scenes, {len(names)} logs, {len(set(map(recording_id, names)))} recordings", flush=True)

    args = SimpleNamespace(
        output=pool,
        cache=cache,
        teacher=teacher,
        metrics=metrics,
        navsim_logs=navsim_logs,
        maps_root=maps_root,
        workers=workers,
        device=str(acfg.frontier_device),
        ready_file=ready_file,
        force=bool(cfg.force_cache_computation),
    )

    if step == "smoke":
        keys = groups["val"]
        sample = [keys[i * len(keys) // 4] for i in range(4)]
        return build_pool(
            args,
            {"val": sample},
            {"full": dict(checkpoint=str(checkpoint), sha256=file_digest(checkpoint))},
            smoke=True,
        )

    if ready_file.exists() and not (pool / "storage.json").exists():
        raise ValueError("Bind the existing pool (storage.json) before preparing data. See docs/FRONTIER_RECORDING.md")
    paths = storage(pool, groups)
    write_once(pool / "plan.json", groups)
    write_once(pool / "storage.json", dict(keys=digest(split_keys(groups)), files=paths))

    if step == "vision":
        full = full_source(checkpoint, groups, exp_root=exp_root, cache=cache, teacher=teacher,
                           epochs=int(acfg.frontier_producer_epochs))
        if full is None:
            raise FileNotFoundError(f"Full CRZR checkpoint required for vision caching: {checkpoint}")
        return ensure_train_vision_cache(args, groups, full)

    if step == "w4s-scene":
        return pack_w4s_scene_cache(args, groups, acfg)

    sources = resolve_producers(
        pool, groups,
        checkpoint=checkpoint,
        exp_root=exp_root,
        cache=cache,
        teacher=teacher,
        epochs=int(acfg.frontier_producer_epochs),
    )
    if step == "plan":
        print("All CRZR producers verified and ready for data caching.", flush=True)
        return None
    if step != "build":
        raise ValueError(f"Unsupported frontier_step={step!r}; expected 'plan', 'vision', 'w4s-scene', 'build', or 'smoke'")
    return build_pool(args, groups, sources, smoke=False)


def pack_w4s_scene_cache(args, groups, acfg):
    """Pack cached FP32 W4S scene tokens and 64 native anchors into contiguous NPY files (0 ViT compute)."""
    from .teacher_scene_cache import read_scene, scene_filename

    fname = scene_filename(acfg)
    keys_by_split = split_keys(groups)
    for split, keys in keys_by_split.items():
        out_dir = args.output / split
        out_dir.mkdir(parents=True, exist_ok=True)
        n = len(keys)

        # 1. FP32 W4S scene tokens [N, 64, 256]
        data_path = out_dir / "w4s_scene_tokens.npy"
        done_path = out_dir / "w4s_scene_done.npy"
        shape = (n, 64, 256)
        try:
            arr = np.load(data_path, mmap_mode="r+", allow_pickle=False)
            if arr.shape != shape or arr.dtype != np.float32:
                raise ValueError("shape/dtype mismatch")
        except (FileNotFoundError, ValueError, EOFError):
            arr = np.lib.format.open_memmap(data_path, mode="w+", shape=shape, dtype=np.float32)
        try:
            done = np.load(done_path, mmap_mode="r+", allow_pickle=False)
            if done.shape != (n,) or done.dtype != np.bool_:
                raise ValueError("done mismatch")
        except (FileNotFoundError, ValueError, EOFError):
            done = np.lib.format.open_memmap(done_path, mode="w+", shape=(n,), dtype=np.bool_)
            done[:] = False

        packed = 0
        for i, key in enumerate(keys):
            if not args.force and done[i] and np.isfinite(arr[i]).all():
                continue
            tokens = read_scene(args.cache / key / "dino_drift_feature_v1.gz", fname)
            if tokens is None or tokens.shape != (64, 256) or not tokens.isfinite().all():
                raise FileNotFoundError(f"Missing or invalid cached W4S scene tokens: {args.cache / key / fname}")
            arr[i] = tokens.numpy().astype(np.float32, copy=False)
            done[i] = True
            packed += 1
            if packed % 2048 == 0:
                print(f"w4s-scene({split}): packed {packed}/{n}", flush=True)
        arr.flush()
        done.flush()
        print(f"w4s-scene({split}): {n} rows, {packed} packed, {n - packed} reused", flush=True)

        # 2. FP32 W4S 64 native anchors [N, 64, 8, 3] (reuse teacher_trajectories.npy when already present)
        existing_traj = out_dir / "teacher_trajectories.npy"
        if not args.force and existing_traj.is_file():
            try:
                t_arr = np.load(existing_traj, mmap_mode="r", allow_pickle=False)
                if t_arr.shape == (n, 64, 8, 3) and t_arr.dtype == np.float32 and np.isfinite(t_arr[0]).all() and np.isfinite(t_arr[-1]).all():
                    print(f"native-anchors({split}): {n} rows reused from {existing_traj.name}", flush=True)
                    continue
            except (OSError, ValueError, EOFError):
                pass

        anc_path = out_dir / "native_anchors.npy"
        anc_done_path = out_dir / "native_anchors_done.npy"
        anc_shape = (n, 64, 8, 3)
        try:
            anc = np.load(anc_path, mmap_mode="r+", allow_pickle=False)
            if anc.shape != anc_shape or anc.dtype != np.float32:
                raise ValueError("shape/dtype mismatch")
        except (FileNotFoundError, ValueError, EOFError):
            anc = np.lib.format.open_memmap(anc_path, mode="w+", shape=anc_shape, dtype=np.float32)
        try:
            anc_done = np.load(anc_done_path, mmap_mode="r+", allow_pickle=False)
            if anc_done.shape != (n,) or anc_done.dtype != np.bool_:
                raise ValueError("done mismatch")
        except (FileNotFoundError, ValueError, EOFError):
            anc_done = np.lib.format.open_memmap(anc_done_path, mode="w+", shape=(n,), dtype=np.bool_)
            anc_done[:] = False

        anc_packed = 0
        for i, key in enumerate(keys):
            if not args.force and anc_done[i] and np.isfinite(anc[i]).all():
                continue
            payload = load_pickle_gz(args.cache / key / "dino_drift_teacher_w4s_v1.gz")
            traj = payload["teacher_trajectories"]
            row = traj.detach().cpu().numpy().astype(np.float32, copy=False) if torch.is_tensor(traj) else np.asarray(traj, dtype=np.float32)
            if row.shape != (64, 8, 3) or not np.isfinite(row).all():
                raise ValueError(f"Invalid cached W4S teacher_trajectories at {args.cache / key}")
            anc[i] = row
            anc_done[i] = True
            anc_packed += 1
            if anc_packed % 2048 == 0:
                print(f"native-anchors({split}): packed {anc_packed}/{n}", flush=True)
        anc.flush()
        anc_done.flush()
        print(f"native-anchors({split}): {n} rows, {anc_packed} packed, {n - anc_packed} reused", flush=True)


# ---------------------------------------------------------------------------
# Fast Frozen-Vision CRZR Dataset (reads cached scene_tokens.npy, 0 ViT I/O)
# ---------------------------------------------------------------------------

class FrozenVisionCRZRDataset(Dataset):
    """Memmap scene_tokens + lightweight per-scene targets for frozen-vision fold CRZR training."""

    def __init__(self, feature_cache, pool_root, agent_config, log_names):
        from .teacher_scene_cache import scene_filename

        self.feature_cache = Path(feature_cache).resolve()
        pool = Path(pool_root).resolve()
        plan = json.loads((pool / "plan.json").read_text())
        files = storage(pool, plan)
        self.keys = split_keys(plan)["train"]
        allowed = set(log_names)
        self.rows = [i for i, key in enumerate(self.keys) if key.split("/")[0] in allowed]
        if not self.rows:
            raise ValueError(f"No matching train scenes for {len(allowed)} logs in {pool}")

        scene_path = Path(files["train"]["scene_tokens"])
        ego_path = Path(files["train"]["ego_status"])
        self.scene_tokens = np.load(scene_path, mmap_mode="r", allow_pickle=False)
        self.ego_status = np.load(ego_path, mmap_mode="r", allow_pickle=False)
        n = len(self.keys)
        if self.scene_tokens.shape != (n, 64, 256) or self.ego_status.shape != (n, 4, 11):
            raise ValueError(f"Unexpected scene_tokens/ego_status shape in {scene_path.parent}")

        # Reuse contiguous native teacher arrays when already present alongside scene_tokens.npy.
        traj_path = scene_path.parent / "teacher_trajectories.npy"
        logit_path = scene_path.parent / "teacher_subscore_logits.npy"
        if traj_path.is_file() and logit_path.is_file():
            t_traj = np.load(traj_path, mmap_mode="r", allow_pickle=False)
            t_logits = np.load(logit_path, mmap_mode="r", allow_pickle=False)
            if t_traj.shape == (n, 64, 8, 3) and t_logits.shape == (n, 64, 6):
                self.teacher_trajectories, self.teacher_subscore_logits = t_traj, t_logits
            else:
                self.teacher_trajectories = self.teacher_subscore_logits = None
        else:
            self.teacher_trajectories = self.teacher_subscore_logits = None

        self.use_future = bool(agent_config.use_future_emb_loss)
        self.scene_filename = scene_filename(agent_config) if agent_config.use_cached_teacher_scene else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from .teacher_scene_cache import read_scene

        row = self.rows[index]
        key = self.keys[row]
        token_dir = self.feature_cache / key
        features = {
            "scene_tokens": torch.from_numpy(self.scene_tokens[row].copy()),
            "ego_status": torch.from_numpy(self.ego_status[row].copy()),
        }
        if self.scene_filename:
            tokens = read_scene(token_dir / "dino_drift_feature_v1.gz", self.scene_filename)
            if tokens is None:
                raise FileNotFoundError(
                    f"Missing cached teacher scene tokens {token_dir / self.scene_filename} for frozen-vision training"
                )
            features["teacher_scene_tokens"] = tokens
            features["teacher_scene_valid"] = torch.tensor(True)

        targets = dict(load_pickle_gz(token_dir / "dino_drift_target_v1.gz"))
        if self.teacher_trajectories is not None:
            targets["teacher_trajectories"] = torch.from_numpy(self.teacher_trajectories[row].copy())
            targets["teacher_subscore_logits"] = torch.from_numpy(self.teacher_subscore_logits[row].copy())
        else:
            targets.update(load_pickle_gz(token_dir / "dino_drift_teacher_w4s_v1.gz"))
        if self.use_future:
            targets.update(load_pickle_gz(token_dir / "dino_drift_future_emb_v1.gz"))
        return features, targets


# ---------------------------------------------------------------------------
# PyTorch Dataset, Checkpoint Export, and Frozen Calibration Audit
# (called via navsim/planning/script/run_training.py)
# ---------------------------------------------------------------------------

class FrontierRecordingDataset(Dataset):
    """Memmap-backed recording-disjoint dataset returning NAVSIM (features, targets) dicts."""

    def __init__(self, arrays, rows, *, is_oos=False, w4s_scene=None, native_anchors=None):
        self.arrays = arrays
        self.rows = rows
        self.is_oos = bool(is_oos)
        self.w4s_scene = w4s_scene
        self.native_anchors = native_anchors

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        i, a = self.rows[index], self.arrays
        features = {
            "scene_tokens": torch.from_numpy(a["scene_tokens"][i].copy()),
            "ego_status": torch.from_numpy(a["ego_status"][i].copy()),
            "trajectory_candidates": torch.from_numpy(a["trajectory_candidates"][i].copy()),
            "is_oos": torch.tensor(self.is_oos, dtype=torch.bool),
        }
        if self.w4s_scene is not None:
            features["w4s_scene_tokens"] = torch.from_numpy(self.w4s_scene[i].copy())
        if self.native_anchors is not None:
            features["native_anchors"] = torch.from_numpy(self.native_anchors[i].copy())
        targets = {
            "pdm_subscores": torch.from_numpy(a["pdm_subscores"][i][:, PDM_COLUMNS].copy()),
            "pdms": torch.from_numpy(a["pdms"][i].copy()),
            "baseline_index": torch.tensor(int(a["status"][i]["chosen"]), dtype=torch.int64),
        }
        return features, targets


def _open_w4s_scene_memmap(root, split, expected_len):
    path = root / split / "w4s_scene_tokens.npy"
    done_path = root / split / "w4s_scene_done.npy"
    if not path.is_file() or not done_path.is_file():
        raise FileNotFoundError(
            f"Missing packed FP32 W4S scene cache at {path}. "
            "Run 'FRONTIER_STEP=w4s-scene bash scripts/data/prepare_dino_drift_frontier.sh' first."
        )
    done = np.load(done_path, mmap_mode="r", allow_pickle=False)
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.shape != (expected_len, 64, 256) or arr.dtype != np.float32 or done.shape != (expected_len,) or not bool(done.all()):
        raise ValueError(f"Incomplete or invalid W4S scene cache at {path}")
    return arr


def _open_native_anchors_memmap(root, split, expected_len):
    anc_path = root / split / "native_anchors.npy"
    done_path = root / split / "native_anchors_done.npy"
    if anc_path.is_file() and done_path.is_file():
        done = np.load(done_path, mmap_mode="r", allow_pickle=False)
        arr = np.load(anc_path, mmap_mode="r", allow_pickle=False)
        if arr.shape == (expected_len, 64, 8, 3) and arr.dtype == np.float32 and done.shape == (expected_len,) and bool(done.all()):
            return arr
    traj_path = root / split / "teacher_trajectories.npy"
    if traj_path.is_file():
        arr = np.load(traj_path, mmap_mode="r", allow_pickle=False)
        if arr.shape == (expected_len, 64, 8, 3) and arr.dtype == np.float32:
            return arr
    raise FileNotFoundError(
        f"Missing packed FP32 W4S native anchors at {anc_path}. "
        "Run 'FRONTIER_STEP=w4s-scene bash scripts/data/prepare_dino_drift_frontier.sh' first."
    )


def frontier_recording_datasets(manifest_path, checkpoint_path, *, val_bins=4):
    """Validate manifest/arrays and return recording-disjoint (train_dataset, val_dataset, audit_bundle).

    Uses ALL 103,288 navtrain scenes without wasting a calibration split:
      - 1/val_bins of the 61 held-out official val recordings (~15 recordings, ~4.5k scenes) form val.
      - Remaining (val_bins-1)/val_bins (~46 true-OOS recordings, ~13.6k scenes) join the 85,109
        3-fold OOF training scenes at uniform 1x weight (zero recording overlap with val).
    """
    manifest_file = Path(manifest_path).resolve()
    if manifest_file.name == "ready.txt":
        src_line, manifest_line = manifest_file.read_text().splitlines()
        if not checkpoint_path:
            checkpoint_path = src_line
        manifest_file = Path(manifest_line).resolve()
    elif manifest_file.is_dir():
        manifest_file = manifest_file / "manifest.json"
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Missing Frontier manifest {manifest_file}. Run scripts/data/prepare_dino_drift_frontier.sh")

    root = manifest_file.parent
    manifest = json.loads(manifest_file.read_text())
    plan = json.loads((root / "plan.json").read_text())
    validate_manifest(manifest, plan)
    full = manifest["sources"]["full"]
    expected_source = (root / full["checkpoint"]).resolve()
    source = Path(checkpoint_path).resolve() if checkpoint_path else expected_source
    if source != expected_source or file_digest(source) != full["sha256"]:
        raise ValueError("Deployment and validation must use the same CRZR checkpoint")

    arrays = {}
    keys_by_split = split_keys(plan)
    for split, keys in keys_by_split.items():
        paths = manifest["files"][split]
        arrays[split] = open_arrays(paths, len(keys))
        if {k: file_digest(p) for k, p in paths.items()} != manifest["sha256"][split]:
            raise ValueError(f"Changed {split} cache. Run scripts/data/prepare_dino_drift_frontier.sh to repair it")

    w4s_train = _open_w4s_scene_memmap(root, "train", len(keys_by_split["train"]))
    w4s_val = _open_w4s_scene_memmap(root, "val", len(keys_by_split["val"]))
    anc_train = _open_native_anchors_memmap(root, "train", len(keys_by_split["train"]))
    anc_val = _open_native_anchors_memmap(root, "val", len(keys_by_split["val"]))

    rows = manifest["groups"]
    train_rows, train_rec_keys = [], []
    for name in fold_names(rows):
        train_rows.extend(rows[name]["rows"])
        train_rec_keys.extend(plan[name])

    # Partition all 61 official val recordings into val_bins recording-disjoint bins (no calibration waste).
    all_val_keys = sorted(plan["val"] + plan.get("calibration", []))
    val_pos = {k: i for i, k in enumerate(keys_by_split["val"])}
    val_partitions = _assign(all_val_keys, int(val_bins))
    holdout_val_keys = val_partitions[0]
    train_oos_keys = sorted(k for group in val_partitions[1:] for k in group)

    train_recs = {recording_id(k.split("/")[0]) for k in train_rec_keys + train_oos_keys}
    val_recs = {recording_id(k.split("/")[0]) for k in holdout_val_keys}
    if train_recs & val_recs:
        raise ValueError("Recording overlap detected between training and validation splits")

    oof_train_ds = FrontierRecordingDataset(
        arrays["train"], train_rows, is_oos=False, w4s_scene=w4s_train, native_anchors=anc_train,
    )
    oos_train_rows = [val_pos[k] for k in train_oos_keys]
    oos_train_ds = FrontierRecordingDataset(
        arrays["val"], oos_train_rows, is_oos=True, w4s_scene=w4s_val, native_anchors=anc_val,
    )
    train_data = ConcatDataset([oof_train_ds, oos_train_ds])

    # Exact Radon-Nikodym empirical prior-shift ratios between on-policy train and true-OOS train_oos
    # (strictly excluding holdout_val_rows; zero hardcoded magic constants).
    def _fail_rates(sub_arr, row_idx):
        sub = sub_arr[row_idx]
        nc, dac, ttc = sub[..., 0], sub[..., 1], sub[..., 3]
        nc_pos = nc > 0
        safe = nc_pos & (dac > 0)
        return np.array([
            float((nc < 1.0).mean()),
            float((dac[nc_pos] < 1.0).mean()),
            float((ttc[safe] < 1.0).mean()),
        ], dtype=np.float64)

    pi_tr = _fail_rates(arrays["train"]["pdm_subscores"], train_rows)
    pi_oos = _fail_rates(arrays["val"]["pdm_subscores"], oos_train_rows)
    r_fail = np.clip(pi_oos / np.clip(pi_tr, 1e-6, 1.0), 0.5, 4.0)
    r_pass = np.clip((1.0 - pi_oos) / np.clip(1.0 - pi_tr, 1e-6, 1.0), 0.5, 2.0)
    prior_shift_ratios = torch.tensor(np.stack((r_fail, r_pass), axis=0), dtype=torch.float32)

    holdout_val_rows = [val_pos[k] for k in holdout_val_keys]
    val_data = FrontierRecordingDataset(
        arrays["val"], holdout_val_rows, is_oos=True, w4s_scene=w4s_val, native_anchors=anc_val,
    )

    logger.info(
        "Recording-disjoint Frontier split (no calibration): train=%d (%d OOF + %d OOS, %d recordings), val=%d (%d recordings)",
        len(train_data), len(oof_train_ds), len(oos_train_ds), len(train_recs), len(val_data), len(val_recs),
    )
    logger.info(
        "Empirical Radon-Nikodym OOS/train prior-shift ratios (NC, DAC, TTC): r_fail=%s, r_pass=%s",
        np.round(r_fail, 4).tolist(), np.round(r_pass, 4).tolist(),
    )

    audit_bundle = {
        "source_path": source,
        "source_sha256": full["sha256"],
        "manifest_path": manifest_file,
        "manifest_sha256": file_digest(manifest_file),
        "val_keys": holdout_val_keys,
        "val_dataset": val_data,
        "prior_shift_ratios": prior_shift_ratios,
    }
    return train_data, val_data, audit_bundle


@torch.no_grad()
def evaluate_scorer(scorer, loader, device, *, base_selector):
    scorer.to(device).eval()
    base_selector.to(device).eval()
    results = []
    for features, targets in loader:
        poses = features["trajectory_candidates"].to(device).float()
        scene = features["scene_tokens"].to(device).float()
        ego = features["ego_status"][:, -1].to(device).float()
        scene_w4s = features["w4s_scene_tokens"].to(device).float()
        anchors = features["native_anchors"].to(device).float()
        rollout = base_selector.forward_rollout(poses, scene, ego)
        z_2s, z_4s = rollout["z_2s"], rollout["z_4s"]
        base_logits = rollout["subscore_logits"][..., PDM_COLUMNS]
        idx = scorer(anchors, poses, scene_w4s, ego, base_logits, z_2s, z_4s)["selected_index"].cpu()
        rows = torch.arange(len(idx))
        pdms = targets["pdms"]
        baseline = targets["baseline_index"]
        labels = targets["pdm_subscores"]
        results.append(torch.column_stack((
            pdms[rows, idx], pdms[rows, baseline], pdms.amax(1), labels[rows, idx],
        )))
    return torch.cat(results).numpy()


def paired_report(keys, results):
    """Scene-weighted difference. Resample entire driving recordings in paired blocks."""
    score, source, oracle = results[:, :3].T
    delta = score - source
    _, groups = np.unique([recording_id(k.split("/")[0]) for k in keys], return_inverse=True)
    counts = np.bincount(groups)
    sums = np.bincount(groups, weights=delta)
    rng = np.random.default_rng(0)
    draw = rng.integers(len(counts), size=(10000, len(counts)))
    gains = 100 * sums[draw].sum(1) / counts[draw].sum(1)
    terms = dict(zip(("nc", "dac", "ttc", "ep", "comfort"), (100 * results[:, 3:].mean(0)).tolist()))
    return dict(scenes=len(keys), recordings=len(counts), pdms=100 * score.mean(), crzr=100 * source.mean(),
                oracle_gap=100 * (oracle - score).mean(), delta=100 * delta.mean(),
                paired_ci95=np.quantile(gains, [.025, .975]).tolist(),
                lost=int(((score == 0) & (source > 0)).sum()),
                saved=int(((score > 0) & (source == 0)).sum()), **terms)


def export_frontier_checkpoint(source, scorer, metadata, target):
    """Package only the frozen CRZR inference weights and selected FrontierScorer."""
    from .dino_drift_agent import DinoDriftAgent
    from .dino_drift_config import DinoDriftConfig

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    model = DinoDriftAgent(DinoDriftConfig(), checkpoint_path=str(source))._model
    model.final_selector = scorer
    state = {
        "agent._model." + k: v
        for k, v in model.state_dict().items()
        if not k.startswith("final_selector.aux_head.")
    }
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(dict(state_dict=state, frontier=metadata), stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return DinoDriftAgent(DinoDriftConfig(), checkpoint_path=str(target)).eval()


def build_frontier_audit_callback():
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from .dino_drift_agent import _model_keys

    class FrontierAuditCallback(pl.Callback):
        """After val selection finishes, freeze frontier.ckpt (with EMA when enabled) and audit once on calibration."""

        def on_fit_end(self, trainer, pl_module):
            if not trainer.is_global_zero or getattr(trainer, "fast_dev_run", False):
                return
            bundle = getattr(pl_module.agent, "frontier_audit_bundle", None)
            if not bundle:
                return
            ckpt_cb = next(
                (cb for cb in trainer.callbacks
                 if isinstance(cb, ModelCheckpoint) and cb.monitor == "val/selected_pdms"),
                None,
            )
            if ckpt_cb is None or not ckpt_cb.best_model_path:
                return
            best_path = Path(ckpt_cb.best_model_path)
            best = torch.load(best_path, map_location="cpu", weights_only=True)
            raw = _model_keys(best["state_dict"])
            if pl_module.agent.config.use_ema and "ema_state_dict" in best:
                raw.update(_model_keys(best["ema_state_dict"]))
            prefix = "final_selector."
            scorer_state = {
                k[len(prefix):]: v
                for k, v in raw.items()
                if k.startswith(prefix) and not k.startswith(prefix + "aux_head.")
            }
            acfg = pl_module.agent.config
            scorer = build_frontier_scorer(acfg, load_w4s=False)
            scorer.load_state_dict(scorer_state, strict=True)

            out_dir = Path(trainer.default_root_dir)
            target = out_dir / "frontier.ckpt"
            metadata = dict(
                manifest=bundle["manifest_sha256"],
                source=bundle["source_sha256"],
                best_epoch=int(best.get("epoch", -1)),
                val_pdms=float(ckpt_cb.best_model_score) * 100.0 if ckpt_cb.best_model_score is not None else None,
                lr=float(pl_module.agent.lr),
                weight_decay=float(acfg.weight_decay),
                use_ema=bool(acfg.use_ema),
                prior_weight=float(acfg.frontier_prior_weight),
                regret_weight=float(acfg.frontier_regret_weight),
                consensus_weight=float(acfg.frontier_consensus_weight),
                val_bins=int(acfg.frontier_val_bins),
                loss="conjugate_prior_pdm_bce+failure_regret+native_anchor_consistency",
                selection="val_selected_pdms",
                best_model_path=str(best_path),
            )
            deployed = export_frontier_checkpoint(bundle["source_path"], scorer, metadata, target)
            deployed.initialize()
            device = pl_module.device
            deployed.to(device)
            write_json(out_dir / "frozen.json", {**metadata, "sha256": file_digest(target)})

            val_loader = DataLoader(bundle["val_dataset"], batch_size=1, shuffle=False, num_workers=0)
            results = evaluate_scorer(
                deployed._model.final_selector, val_loader, device,
                base_selector=deployed._model.selector,
            )
            report = paired_report(bundle["val_keys"], results)
            write_json(out_dir / "val_report.json", report)
            logger.info("Frozen Frontier checkpoint exported to %s", target)
            logger.info("Recording-disjoint val report:\n%s", json.dumps(report, indent=2))

    return FrontierAuditCallback()
