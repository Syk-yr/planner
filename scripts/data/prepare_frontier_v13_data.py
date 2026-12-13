"""Prepare closed-loop PDM labels, W4S scene memmaps, and log-disjoint OOF splits for Frontier v13."""
import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import lzma
import multiprocessing
import os
import pathlib
import pickle
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

DEFAULT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_W4S_TAG = (
    "dino_drift_scene_v1_world4scorer_1148x672_"
    "22604f83dda8a2bd2dd05356fca8457f0c7dc78439f47db396e5c85d74971a44.gz"
)


def _score_candidate_group(job):
    manifest_path, split, index, metric_cache_file = job
    from navsim.agents.dino_drift.selector import SUBSCORE_NAMES
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import score_pdm_candidate_group
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    global _CAND_CACHE
    if "_CAND_CACHE" not in globals() or _CAND_CACHE.get("manifest") != manifest_path:
        m = json.loads(pathlib.Path(manifest_path).read_text())
        base = pathlib.Path(manifest_path).parent.parent
        _CAND_CACHE = {
            "manifest": manifest_path,
            "train": np.load(base / m["splits"]["train"]["dir"] / "trajectory_candidates.npy", mmap_mode="r"),
            "val": np.load(base / m["splits"]["val"]["dir"] / "trajectory_candidates.npy", mmap_mode="r"),
        }
    with lzma.open(metric_cache_file, "rb") as f:
        metric = pickle.load(f)
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    result = score_pdm_candidate_group(
        metric,
        [Trajectory(p) for p in _CAND_CACHE[split][index]],
        sampling,
        PDMSimulator(sampling),
        PDMScorer(sampling),
    )
    return split, index, np.stack([result[k] for k in SUBSCORE_NAMES], axis=-1), result["score"]


def _find_metric_cache(metric_root: pathlib.Path, key: str):
    log, tok = key.split("/")
    paths = list((metric_root / log).glob("*/" + tok + "/metric_cache.pkl"))
    return paths[0] if paths else None


def build_truth_and_oof_splits(args):
    from navsim.agents.dino_drift.pdm_selector_metrics import build_log, complete_metric

    os.environ["NUPLAN_MAPS_ROOT"] = str(args.maps_root)
    manifest_path = pathlib.Path(args.manifest)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_root = pathlib.Path(args.metric_root)
    navsim_logs = pathlib.Path(args.navsim_logs)

    m = json.loads(manifest_path.read_text())
    split_info = make_oof_split(m["splits"]["val"]["keys"])
    ctx = multiprocessing.get_context("spawn")

    for split, prefix in (("train", "train"), ("val", "val_all")):
        keys = m["splits"][split]["keys"]
        n = len(keys)
        sub_p = out_dir / f"{prefix}_pdm_subscores.npy"
        pdm_p = out_dir / f"{prefix}_pdms.npy"
        done_p = out_dir / f"{prefix}_done.npy"
        sub_mm = np.load(sub_p, mmap_mode="r+") if sub_p.exists() else np.lib.format.open_memmap(sub_p, mode="w+", dtype="float32", shape=(n, 20, 6))
        pdm_mm = np.load(pdm_p, mmap_mode="r+") if pdm_p.exists() else np.lib.format.open_memmap(pdm_p, mode="w+", dtype="float64", shape=(n, 20))
        done_mm = np.load(done_p, mmap_mode="r+") if done_p.exists() else np.lib.format.open_memmap(done_p, mode="w+", dtype="bool", shape=(n,))

        todo = np.flatnonzero(~done_mm)
        print(f"[{split}] total={n}, done={int(done_mm.sum())}, todo={len(todo)}", flush=True)
        if len(todo) == 0:
            continue

        # Build any missing metric caches first
        pending_logs = collections.defaultdict(list)
        for i in todo:
            k = keys[int(i)]
            p = _find_metric_cache(metric_root, k)
            if p is None or not complete_metric(p):
                log, tok = k.split("/")
                pending_logs[log].append(tok)
        if pending_logs:
            opts = dict(num_history_frames=4, num_future_frames=10, frame_interval=1, has_route=True)
            tasks = [(log, ts, navsim_logs, metric_root, pathlib.Path(args.maps_root), opts) for log, ts in pending_logs.items()]
            t0 = time.time()
            print(f"[{split}] building metric caches for {sum(len(v) for v in pending_logs.values())} scenes across {len(tasks)} logs...", flush=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
                for j, _ in enumerate(pool.map(build_log, tasks, chunksize=1), 1):
                    if j % 24 == 0 or j == len(tasks):
                        print(f"  built {j}/{len(tasks)} logs in {time.time()-t0:.1f}s", flush=True)

        jobs = [(str(manifest_path), split, int(i), str(_find_metric_cache(metric_root, keys[int(i)]))) for i in todo]
        t1 = time.time()
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            for j, (_, i, sub, pdm) in enumerate(pool.map(_score_candidate_group, jobs, chunksize=16), 1):
                sub_mm[i] = sub
                pdm_mm[i] = pdm
                done_mm[i] = True
                if j % 512 == 0 or j == len(jobs):
                    sub_mm.flush()
                    pdm_mm.flush()
                    done_mm.flush()
                    print(f"[{split}] scored {j}/{len(jobs)} in {time.time()-t1:.1f}s", flush=True)

    splits_path = out_dir / "oof_val_splits.json"
    if splits_path.exists() and json.loads(splits_path.read_text()) != split_info:
        raise ValueError(f"Incompatible split in {splits_path}. Use a fresh output directory.")
    splits_path.write_text(json.dumps(split_info, indent=2))
    print(f"Wrote {splits_path}", flush=True)


def make_oof_split(keys):
    # Original dev54 was selected from the earlier 107-log holdout, not all 214 logs.
    dev = set(pathlib.Path(__file__).with_name("frontier_v13_dev54.txt").read_text().splitlines())
    logs = [key.split("/")[0] for key in keys]
    if len(dev) != 54 or not dev <= set(logs) or len(set(logs)) != 214:
        raise ValueError("Expected the full v13 navtrain validation split")
    return {
        "oof_train_logs": sorted(set(logs) - dev),
        "dev54_logs": sorted(dev),
        "oof_train_ids": [i for i, log in enumerate(logs) if log not in dev],
        "dev54_ids": [i for i, log in enumerate(logs) if log in dev],
    }


def _load_w4s_chunk(args):
    cache_dir, tag, idxs, keys = args
    out = np.empty((len(idxs), 64, 256), dtype=np.float16)
    for j, k in enumerate(keys):
        log, tok = k.split("/")
        with gzip.open(cache_dir / log / tok / tag, "rb") as f:
            obj = pickle.load(f)
        arr = obj["teacher_scene_tokens"]
        if hasattr(arr, "numpy"):
            arr = arr.numpy()
        out[j] = arr.astype(np.float16, copy=False)
    return idxs, out


def pack_w4s_scenes(args):
    manifest_path = pathlib.Path(args.manifest)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = pathlib.Path(args.w4s_cache)
    m = json.loads(manifest_path.read_text())

    for split in ("val", "train"):
        keys = m["splits"][split]["keys"]
        dst = out_dir / f"{split}_w4s_scene.npy"
        done_flag = out_dir / f"{split}_w4s_scene.done"
        if done_flag.exists() and dst.exists():
            print(f"[{split}] W4S scenes already packed: {dst}", flush=True)
            continue
        n = len(keys)
        mm = np.lib.format.open_memmap(dst, mode="w+", dtype=np.float16, shape=(n, 64, 256))
        t0 = time.time()
        chunk = 256
        tasks = [(cache_dir, args.w4s_tag, list(range(i, min(i + chunk, n))), keys[i:min(i + chunk, n)]) for i in range(0, n, chunk)]
        done = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for idxs, arr in pool.map(_load_w4s_chunk, tasks):
                mm[idxs[0]:idxs[-1] + 1] = arr
                done += len(idxs)
                if done % 8192 < chunk or done == n:
                    mm.flush()
                    print(f"[{split}] packed {done}/{n} in {time.time()-t0:.1f}s", flush=True)
        mm.flush()
        done_flag.write_text(f"{n}\n")


def parse_args():
    exp_root = pathlib.Path(os.environ.get("NAVSIM_EXP_ROOT", str(DEFAULT_ROOT / "data")))
    p = argparse.ArgumentParser(description="Prepare Frontier v13 PDM truth labels and W4S scene memmaps.")
    p.add_argument("--step", choices=("all", "truth", "pack-w4s"), default="all")
    p.add_argument("--manifest", default=str(exp_root / "frontier_pool/e7f970f82a00d676f3cf/sets/3c3075be68cecf8ced34.json"))
    p.add_argument("--out-dir", default=str(exp_root / "frontier_v13_build"))
    p.add_argument("--metric-root", default=str(exp_root / "pdm_selector_metrics"))
    p.add_argument("--navsim-logs", default=str(exp_root / "navsim/navsim_logs/trainval"))
    p.add_argument("--maps-root", default=str(exp_root / "maps"))
    p.add_argument("--w4s-cache", default=str(exp_root / "dino_w4s_cache_v1"))
    p.add_argument("--w4s-tag", default=DEFAULT_W4S_TAG)
    p.add_argument("--workers", type=int, default=12)
    return p.parse_args()


def main():
    args = parse_args()
    # A changed candidate pool invalidates every index-aligned label and feature.
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / "manifest.sha256"
    digest = hashlib.sha256(pathlib.Path(args.manifest).read_bytes()).hexdigest()
    if (stamp.exists() and stamp.read_text().strip() != digest) or (
        not stamp.exists() and any(out.glob("*.npy"))
    ):
        raise ValueError("Unverified or mismatched existing data. Use a new --out-dir")
    stamp.write_text(digest + "\n")
    if args.step in ("all", "truth"):
        build_truth_and_oof_splits(args)
    if args.step in ("all", "pack-w4s"):
        pack_w4s_scenes(args)


if __name__ == "__main__":
    main()
