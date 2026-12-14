"""Build recording-disjoint FP32 CRZR candidates and closed-loop PDM truth."""
import argparse
from collections import defaultdict, deque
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
    digest, fit_logs, fold_names, logs, plan_from_cache, recording_id, write_once,
)
from navsim.agents.dino_drift.image_codec import load_pickle_gz
from navsim.agents.dino_drift.pdm_pool_cache import file_digest, score_and_save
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


def producers(args, groups):
    result = {}
    teacher = file_digest(args.teacher)
    for name in fold_names(groups) + ["full"]:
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


def stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


@torch.no_grad()
def encode_scene(model, features):
    scene, ego, poses, _ = model.fixed_candidates(features)
    tensors = dict(scene_tokens=scene, ego=ego, trajectory_candidates=poses)
    if any(v.dtype != torch.float32 for v in tensors.values()):
        raise ValueError("CRZR extraction requires FP32")
    row = {k: v[0].cpu().numpy() for k, v in tensors.items()}
    # For paired evaluation only. The second stage never takes this index as input.
    row["crzr_index"] = model.selector(poses, scene, ego)["selected_index"][0].cpu().numpy()
    return row


def build(args, groups, sources):
    from navsim.agents.dino_drift.dino_drift_agent import DinoDriftAgent
    from navsim.agents.dino_drift.dino_drift_config import DinoDriftConfig

    device = torch.device(args.device)
    identity = dict(schema=1, dtype="fp32", batch=1, prior="eval-seed0", torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device))
    root = args.output / "cache" / digest(identity)[:20]
    manifest = dict(identity=identity, teacher=file_digest(args.teacher), sources=sources, groups={})
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for split, keys in groups.items():
            producer = sources.get(split, sources["full"])
            paths = metric_paths(args, keys, pool)
            model = None
            futures = deque()
            rows = []
            for n, key in enumerate(keys, 1):
                pixels = args.cache / key / "dino_drift_feature_v1.gz"
                p_stamp = stamp(pixels)
                scored = root / producer["sha256"] / f"{key}-{digest([p_stamp, stamp(paths[key])])[:16]}.npz"
                rows.append([key, str(scored.relative_to(args.output))])
                if scored.exists():
                    continue
                if model is None:
                    path = args.output / producer["checkpoint"]
                    model = DinoDriftAgent(DinoDriftConfig(), checkpoint_path=str(path))._model.eval().to(device)
                features = {k: v[None].to(device) for k, v in load_pickle_gz(pixels).items()}
                row = encode_scene(model, features)
                futures.append(pool.submit(score_and_save, paths[key], scored, row, pdms_dtype=np.float64))
                if len(futures) >= 2 * args.workers:
                    futures.popleft().result()
                if n % 256 == 0:
                    print(f"{split}: {n}/{len(keys)}", flush=True)
            for job in futures:
                job.result()
            manifest["groups"][split] = rows
            print(f"{split}: {len(rows)} ready", flush=True)
    name = "smoke.json" if args.step == "smoke" else "manifest.json"
    write_once(args.output / name, manifest)
    print(args.output / name)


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
    parser.add_argument("--smoke-ckpt", type=Path, help="Validation-only pipeline check, never produces a train manifest")
    args = parser.parse_args()
    if min(args.workers, args.batch_size, args.epochs) <= 0:
        parser.error("Workers, batch size and epochs must be positive")
    if args.producer and args.step not in ("dry-run", "fit"):
        parser.error("--producer requires --step fit or dry-run")
    for key in ("output", "teacher", "cache", "metrics", "navsim_logs", "maps_root"):
        setattr(args, key, getattr(args, key).resolve())
    os.environ["NUPLAN_MAPS_ROOT"] = str(args.maps_root)
    groups = plan_from_cache(args.cache, args.folds)
    write_once(args.output / "plan.json", groups)
    for split, keys in groups.items():
        names = logs(keys)
        print(f"{split}: {len(keys)} scenes, {len(names)} logs, {len(set(map(recording_id, names)))} recordings")
    if args.step in ("fit", "dry-run", "all"):
        for name in ([args.producer] if args.producer else fold_names(groups) + ["full"]):
            fit(args, groups, name)
    if args.step in ("build", "all"):
        build(args, groups, producers(args, groups))
    if args.step == "smoke":
        if not args.smoke_ckpt:
            parser.error("Provide --smoke-ckpt for validation-only extraction")
        keys = groups["val"]
        sample = [keys[i * len(keys) // 4] for i in range(4)]
        build(args, {"val": sample}, {"full": dict(checkpoint=str(args.smoke_ckpt.resolve()),
                                                    sha256=file_digest(args.smoke_ckpt))})


if __name__ == "__main__":
    main()
