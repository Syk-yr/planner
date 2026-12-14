"""Build recording-disjoint FP32 CRZR candidates and closed-loop PDM truth."""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
import yaml

from navsim.agents.dino_drift.frontier_recording import (
    FEATURES, FIELDS, TRUTH, digest, fit_logs, fold_names, group_rows, logs, open_arrays,
    plan_from_cache, receipt, recording_id, split_keys, valid_scores, write_once,
)
from navsim.agents.dino_drift.frontier_pool_cache import _atomic_write_bytes
from navsim.agents.dino_drift.image_codec import load_pickle_gz
from navsim.agents.dino_drift.pdm_pool_cache import file_digest, score_candidates
from navsim.agents.dino_drift.pdm_selector_metrics import build_log, complete_metric

ROOT = Path(__file__).resolve().parents[2]


def fit_command(args, groups, name):
    # The Lightning cache loader uses train_logs directly, independently of scene_filter.
    train = ",".join(fit_logs(groups, name))
    run = args.output / "producers" / name
    cmd = [
        "bash", "scripts/training/run_dino_drift_training.sh", "crzr",
        f"train_logs=[{train}]", "val_logs=[]", "trainer.params.limit_val_batches=0",
        "trainer.params.strategy=auto", "++trainer.params.devices=1", f"output_dir='{run}'",
    ]
    env = dict(os.environ, DINO_CACHE=str(args.cache), W4S_CKPT=str(args.teacher),
               EPOCHS=str(args.epochs), BATCH_SIZE=str(args.batch_size), NUM_WORKERS=str(args.workers),
               TRAIN_TEST_SPLIT="navtrain", EXP_NAME=f"frontier_recording_{name}")
    return cmd, env


def validate_fit(config, expected_logs, epochs):
    trainer = config["trainer"]["params"]
    if (sorted(config["train_logs"]) != expected_logs or config["val_logs"] or trainer["limit_val_batches"]
            or trainer["max_epochs"] != epochs or config["ckpt_path"] or config["agent"]["checkpoint_path"]
            or config["agent"]["config"]["architecture_mode"] != "crzr"):
        raise ValueError("Wrong CRZR training logs, validation, warm start or epoch budget")


def full_source(args, groups):
    """Use an existing final-epoch EMA only after checking the actual cache scope."""
    checkpoint = args.checkpoint.resolve()
    sha = file_digest(checkpoint)
    step = torch.load(checkpoint, map_location="meta", weights_only=True, mmap=True)
    epoch = step["epoch"]
    supplied = os.environ.get("PDM_SOURCE_RUN")
    runs = [Path(supplied)] if supplied else list((args.exp / f"crzr_drift_ep{args.epochs}").glob("*/"))
    matches = [run for run in runs for ckpt in run.glob(
        f"lightning_logs/version_*/checkpoints/epoch={epoch}-step={step['global_step']}.ckpt")
        if file_digest(ckpt) == sha]
    if len(matches) != 1:
        raise ValueError("Set PDM_SOURCE_RUN to the original CRZR run matching CKPT")
    run, = matches
    config = run / "code/hydra/config.yaml"
    cfg = yaml.load(config.read_text(), Loader=yaml.CSafeLoader)
    agent = cfg["agent"]["config"]
    cache = Path(cfg["cache_path"]).resolve()
    # CacheOnlyDataset uses the intersection with the filesystem, not every log in the YAML.
    available = {p.name for p in cache.iterdir() if p.is_dir()}
    train = sorted(available.intersection(cfg["train_logs"]))
    expected = sum(len(groups[f]) for f in fold_names(groups))
    callbacks = [v for k, v in step["callbacks"].items() if k.startswith("ModelCheckpoint")]
    if (cache != args.cache or train != fit_logs(groups, "full") or set(train).intersection(cfg["val_logs"])
            or not cfg["use_cache_without_dataset"] or cfg["ckpt_path"] or cfg["agent"]["checkpoint_path"]
            or agent["architecture_mode"] != "crzr" or not agent["use_ema"] or not step.get("ema_state_dict")
            or agent["teacher_checkpoint_path"] != str(args.teacher)
            or epoch + 1 != cfg["trainer"]["params"]["max_epochs"] or epoch + 1 != args.epochs
            or not callbacks or any(c["monitor"] is not None for c in callbacks)
            or f"Num training samples: {expected}\n" not in (run / "run_training.log").read_text()):
        raise ValueError("Existing CRZR is not the final unmonitored EMA for the training records")
    print(f"full: reuse {checkpoint} (epoch {epoch}, {len(train)} logs, {expected} scenes)")
    return dict(train_logs=train, epochs=args.epochs, config_sha256=file_digest(config),
                teacher=file_digest(args.teacher), checkpoint=str(checkpoint), sha256=sha, plan=digest(groups))


def fit(args, groups, name):
    run = args.output / "producers" / name
    cmd, env = fit_command(args, groups, name)
    expected = fit_logs(groups, name)
    if args.step == "dry-run":
        text = subprocess.check_output(cmd + ["--cfg", "job"], cwd=ROOT, env=env, text=True)
        validate_fit(yaml.safe_load(text), expected, args.epochs)
        print(f"{name}: verified Hydra job with {len(expected)} fit logs, validation disabled")
        return
    record = run / "producer.json"
    if record.exists():
        print(f"{name}: reuse {record}")
        return
    if run.exists():
        raise FileExistsError(f"Inspect the unfinished CRZR run first: {run}")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    config = run / "code/hydra/config.yaml"
    validate_fit(yaml.safe_load(config.read_text()), expected, args.epochs)
    checkpoint, = run.glob(f"lightning_logs/version_*/checkpoints/epoch={args.epochs-1}-step=*.ckpt")
    info = torch.load(checkpoint, map_location="meta", weights_only=True, mmap=True)
    if info["epoch"] != args.epochs - 1 or not info.get("ema_state_dict"):
        raise ValueError("Expected the fixed final epoch with EMA weights")
    write_once(record, dict(train_logs=expected, epochs=args.epochs, config_sha256=file_digest(config),
                            teacher=file_digest(args.teacher), checkpoint=str(checkpoint.relative_to(args.output)),
                            sha256=file_digest(checkpoint), plan=digest(groups)))


def producers(args, groups, full):
    result = dict(full=full) if full else {}
    teacher = file_digest(args.teacher)
    for name in fold_names(groups) + ([] if full else ["full"]):
        run = args.output / "producers" / name
        info = json.loads((run / "producer.json").read_text())
        config = run / "code/hydra/config.yaml"
        expected = fit_logs(groups, name)
        validate_fit(yaml.safe_load(config.read_text()), expected, args.epochs)
        if (info["train_logs"] != expected or info["plan"] != digest(groups) or info["teacher"] != teacher
                or info["config_sha256"] != file_digest(config) or info["epochs"] != args.epochs
                or info["sha256"] != file_digest(args.output / info["checkpoint"])):
            raise ValueError(f"CRZR producer mismatch: {name}")
        result[name] = info
    if len({r["sha256"] for r in result.values()}) != len(result):
        raise ValueError("Do not reuse one CRZR checkpoint across folds")
    return result


def metric_paths(args, keys, pool):
    from navsim.planning.scenario_builder.navsim_scenario import DUMMY_SCENARIO_TYPE

    paths, missing = {}, defaultdict(list)
    for key in keys:
        log, token = key.split("/")
        path = args.metrics / log / DUMMY_SCENARIO_TYPE / token / "metric_cache.pkl"
        if not complete_metric(path):
            missing[log].append(token)
        paths[key] = path
    opts = dict(num_history_frames=4, num_future_frames=10, frame_interval=1, has_route=True)
    jobs = [(log, tokens, args.navsim_logs, args.metrics, args.maps_root, opts) for log, tokens in missing.items()]
    for _ in pool.map(build_log, jobs):
        pass
    return paths


def storage(root, groups):
    """A bound array path can be shared with an existing experiment. Fresh pools are self-contained."""
    path = root / "storage.json"
    if not path.exists():
        return {name: {field: str(root / name / f"{field}.npy") for field in FIELDS}
                for name, keys in split_keys(groups).items() if keys}
    layout = json.loads(path.read_text())
    if layout["keys"] != digest(split_keys(groups)):
        raise ValueError("Refusing to overwrite arrays with a different log/token order")
    return layout["files"]


def load_model(checkpoint, device):
    from navsim.agents.dino_drift.dino_drift_agent import DinoDriftAgent
    from navsim.agents.dino_drift.dino_drift_config import DinoDriftConfig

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


def build_group(args, name, keys, rows, source, arrays, pool):
    paths = metric_paths(args, keys, pool)
    pending = deque()
    model = None
    counts = Counter()
    for n, (key, i) in enumerate(zip(keys, rows, strict=True), 1):
        status = arrays["status"][i]
        pixels = args.cache / key / "dino_drift_feature_v1.gz"

        def features():
            return receipt(key, source["sha256"], pixels, arrays, FEATURES, i)

        # The pose bytes are part of the truth signature. Never attach labels to changed candidates.
        def truth(key=key, i=i):
            return receipt(key, "navsim-v1", paths[key], arrays, ("trajectory_candidates", *TRUTH), i)

        refresh = status["features"] != features()
        if refresh or status["chosen"] < 0:
            if model is None:
                model = load_model(args.output / source["checkpoint"], args.device)
            if refresh:
                status["chosen"] = -1
                extract(model, pixels, arrays, i, args.device)
                status["features"] = features()
                status["batch"] = 1
                counts["extracted"] += 1
            status["chosen"] = choose(model, arrays, i, args.device)
        if status["truth"] != truth():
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
    print(f"{name}: {n} rows, {counts['extracted']} extracted, {counts['scored']} simulated", flush=True)


def build(args, groups, sources):
    smoke = args.step == "smoke"
    root = args.output / "smoke" if smoke else args.output
    files = storage(root, groups)
    assignment = group_rows(groups, sources)
    manifest = dict(format="frontier_recording_fp32", teacher=file_digest(args.teacher),
                    sources=sources, groups=assignment, files=files)
    keys = split_keys(groups)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for split, paths in files.items():
            arrays = open_arrays(paths, len(keys[split]), writable=True)
            for name in (fold_names(groups) if split == "train" else ["val", "calibration"]):
                if name in groups:
                    build_group(args, name, groups[name], assignment[name]["rows"],
                                sources.get(name, sources["full"]), arrays, pool)
    manifest["sha256"] = {s: {k: file_digest(p) for k, p in paths.items()} for s, paths in files.items()}
    manifest_path = root / "manifest.json"
    _atomic_write_bytes(manifest_path, json.dumps(manifest, sort_keys=True).encode())
    if smoke:
        write_once(root / "plan.json", groups)
    else:
        source = args.output / sources["full"]["checkpoint"]
        _atomic_write_bytes(args.ready_file, f"{source}\n{manifest_path}\n".encode())
    print(manifest_path)


def main():
    exp = Path(os.environ.get("NAVSIM_EXP_ROOT", ROOT / "data"))
    data = Path(os.environ.get("OPENSCENE_DATA_ROOT", exp / "navsim"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=("plan", "dry-run", "fit", "build", "all", "smoke"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("DINO_CACHE", exp / "dino_w4s_cache_v1")))
    parser.add_argument("--teacher", type=Path, default=Path(os.environ.get("W4S_CKPT", exp / "ckpt/w4s_navsim_ep23.ckpt")))
    parser.add_argument("--metrics", type=Path, default=exp / "pdm_selector_metrics")
    parser.add_argument("--navsim-logs", type=Path, default=data / "navsim_logs/trainval")
    parser.add_argument("--maps-root", type=Path, default=Path(os.environ.get("NUPLAN_MAPS_ROOT", exp / "maps")))
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4, help="CRZR training only. Extraction always uses one scene.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--producer", help="Only fit this producer, e.g. fold_0 or full")
    parser.add_argument("--checkpoint", type=Path, default=exp / "ckpt/crzr_drift_ep19.ckpt")
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    if min(args.workers, args.batch_size, args.epochs) <= 0:
        parser.error("Workers, batch size and epochs must be positive")
    if args.producer and args.step not in ("dry-run", "fit"):
        parser.error("--producer requires --step fit or dry-run")
    for key in ("output", "teacher", "cache", "metrics", "navsim_logs", "maps_root"):
        setattr(args, key, getattr(args, key).resolve())
    os.environ["NUPLAN_MAPS_ROOT"] = str(args.maps_root)
    groups = plan_from_cache(args.cache, args.folds)
    args.exp = exp
    args.ready_file = args.ready_file or args.output / "ready.txt"
    for split, keys in groups.items():
        names = logs(keys)
        print(f"{split}: {len(keys)} scenes, {len(names)} logs, {len(set(map(recording_id, names)))} recordings")
    if args.step == "smoke":
        keys = groups["val"]
        sample = [keys[i * len(keys) // 4] for i in range(4)]
        build(args, {"val": sample}, {"full": dict(checkpoint=str(args.checkpoint.resolve()),
                                                    sha256=file_digest(args.checkpoint))})
        return
    full = full_source(args, groups) if args.checkpoint.is_file() else None
    names = fold_names(groups) + ([] if full else ["full"])
    if args.producer and args.producer not in names:
        parser.error(f"Choose an unbound producer from {names}")
    paths = storage(args.output, groups)
    if args.ready_file.exists() and not (args.output / "storage.json").exists():
        raise ValueError("Bind the existing pool before preparing data. See docs/FRONTIER_RECORDING.md")
    if args.step != "dry-run":
        write_once(args.output / "plan.json", groups)
        write_once(args.output / "storage.json", dict(keys=digest(split_keys(groups)), files=paths))
    if args.step in ("fit", "dry-run", "all"):
        for name in ([args.producer] if args.producer else names):
            fit(args, groups, name)
    if args.step in ("build", "all"):
        build(args, groups, producers(args, groups, full))


if __name__ == "__main__":
    main()
