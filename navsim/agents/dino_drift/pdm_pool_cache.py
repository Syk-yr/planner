"""Prepare and replay immutable per-scene CRZR candidates, PDM outcomes and teacher latents."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .selector import SUBSCORE_NAMES


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_ready(ready_file, source, manifest):
    ready_file.write_text(f"{source}\n{manifest}\n")
    print(f"Ready: {manifest}", flush=True)


def checkpoint_order(path):
    state = torch.load(path, map_location="meta", weights_only=True, mmap=True)
    if not state.get("ema_state_dict") or not state.get("state_dict"):
        raise ValueError(f"Missing trained weights or EMA in {path}")
    return int(state["global_step"]), int(state["epoch"])


def latest_checkpoint(run_dir):
    snapshots = []
    for path in run_dir.glob("lightning_logs/version_*/checkpoints/*.ckpt"):
        try:
            snapshots.append((*checkpoint_order(path), path.stat().st_mtime_ns, path))
        except (OSError, RuntimeError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as exc:
            print(f"Skipping unreadable checkpoint {path}: {exc}", file=sys.stderr)
    if not snapshots:
        raise FileNotFoundError(f"No completed CRZR checkpoint with EMA under {run_dir}")
    return max(snapshots)[-1]


def pin_checkpoint(requested, run_dir, directory):
    """Keep a content-addressed source even when Lightning rotates the original."""
    directory.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        source = requested or latest_checkpoint(run_dir)
        try:
            stream = source.open("rb")
        except FileNotFoundError:
            if requested or attempt == 2:
                raise
            continue
        with stream, NamedTemporaryFile(dir=directory, delete=False) as tmp:
            temporary = Path(tmp.name)
            try:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
                    tmp.write(block)
                tmp.flush()
                step, epoch = checkpoint_order(temporary)
                sha = digest.hexdigest()
                pinned = directory / f"epoch-{epoch}-step-{step}-{sha}.ckpt"
                os.replace(temporary, pinned)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"Producer: {source} (epoch={epoch}, global_step={step}, EMA, sha256={sha})", flush=True)
        return pinned, sha, epoch, step


class FixedPoolDataset(torch.utils.data.Dataset):
    def __init__(self, manifest_path, manifest, split):
        self.root = Path(manifest_path).parent.parent
        self.paths = manifest[split]
        self.source_sha256 = manifest["source_sha256"]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with np.load(self.root / self.paths[index], allow_pickle=False) as row:
            features = {k: torch.from_numpy(row[k]) for k in ("scene_tokens", "ego_status")}
            targets = {k: torch.from_numpy(row[k]) for k in row.files if k not in features}
        return features, targets


def replay_datasets(manifest_path, checkpoint_path, train_logs, val_logs):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest["source_sha256"] != file_digest(checkpoint_path):
        raise ValueError("The fixed candidates and the configured producer checkpoint have different SHA-256 digests")
    allowed_train, allowed_val = set(train_logs), set(val_logs)
    if allowed_train & allowed_val:
        raise ValueError("Train and validation driving logs overlap")
    root = Path(manifest_path).parent.parent
    for split, allowed in (("train", allowed_train), ("val", allowed_val)):
        paths = manifest[split]
        if not paths or any(Path(p).parts[0] not in allowed for p in paths):
            raise ValueError(f"Invalid or empty {split} set in {manifest_path}")
        missing = next((p for p in paths if not (root / p).is_file()), None)
        if missing is not None:
            raise FileNotFoundError(f"Missing prepared {split} row {root / missing}. Run scripts/data/prepare_dino_drift_pdm.sh")
    return tuple(FixedPoolDataset(manifest_path, manifest, split) for split in ("train", "val"))


def recorded_manifest(saved, pool):
    if saved.get("manifest"):
        path = Path(saved["manifest"])
        if path.is_file():
            return path
    return next(Path(pool).resolve().glob(f"*/sets/{saved['manifest_sha256'][:20]}.json"), None)


def resume_pool_paths(checkpoint, pool):
    """Read the exact producer and manifest recorded by Lightning, including older checkpoints."""
    saved = torch.load(checkpoint, map_location="meta", weights_only=True, mmap=True)["pdm_training_source"]
    source = Path(saved["checkpoint"])
    if not source.is_file():
        source = next((Path(pool) / "sources").glob(f"*-{saved['sha256']}.ckpt"), source)
    manifest = recorded_manifest(saved, pool)
    if not source.is_file() or manifest is None or file_digest(manifest) != saved["manifest_sha256"]:
        raise FileNotFoundError("Cannot locate the original prepared pool for this PDM checkpoint")
    return source.resolve(), manifest.resolve()


def score_candidates(metric_path, poses):
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import score_pdm_candidate_group
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

    with lzma.open(metric_path, "rb") as stream:
        metric = pickle.load(stream)
    sampling = TrajectorySampling(num_poses=40, interval_length=.1)
    candidates = [Trajectory(poses=pose) for pose in poses]
    result = score_pdm_candidate_group(metric, candidates, sampling, PDMSimulator(sampling), PDMScorer(sampling))
    return np.stack([result[k] for k in SUBSCORE_NAMES], axis=-1).astype(np.float32), result["score"]


def score_and_save(metric_path, destination, row):
    row["pdm_subscores"], pdms = score_candidates(metric_path, row["trajectory_candidates"])
    row["pdms"] = pdms.astype(np.float32)
    if not all(np.isfinite(value).all() for value in row.values()):
        raise ValueError(f"Non-finite PDM cache data for {metric_path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, **row)
            stream.flush()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def scene_paths(args, run, *, include_missing=False):
    train_logs, val_logs = set(run["train_logs"]), set(run["val_logs"])
    if train_logs & val_logs:
        raise ValueError("Train and validation logs overlap")
    val_ids = args.val_manifest.read_text().splitlines()
    if len(set(val_ids)) != len(val_ids) or any(Path(k).parent.name not in val_logs for k in val_ids):
        raise ValueError("The development manifest must contain unique log/token entries from validation logs")
    val_ids = val_ids[:args.val_limit]
    val_set = set(val_ids)
    dev_logs = {Path(k).parent.name for k in val_ids}
    train, val = [], {}
    scan_root = args.feature_cache if include_missing else args.metric_cache
    split_tokens = run.get("train_test_split", {}).get("scene_filter", {}).get("tokens")
    allowed_tokens = set(split_tokens) if split_tokens is not None else None
    for log_dir in sorted(scan_root.iterdir()):
        in_train = log_dir.name in train_logs
        if not in_train and log_dir.name not in dev_logs:
            continue
        if in_train and args.train_limit and len(train) >= args.train_limit:
            continue
        metric_log = args.metric_cache / log_dir.name
        paths = sorted(metric_log.glob("*/*/metric_cache.pkl"))
        if include_missing:
            from navsim.planning.scenario_builder.navsim_scenario import DUMMY_SCENARIO_TYPE
            existing = {p.parent.name: p for p in paths}
            paths = (existing.get(entry.name, metric_log / DUMMY_SCENARIO_TYPE / entry.name / "metric_cache.pkl")
                     for entry in sorted(log_dir.iterdir()))
        for path in paths:
            if allowed_tokens is not None and path.parent.name not in allowed_tokens:
                continue
            key = f"{log_dir.name}/{path.parent.name}"
            if not in_train and key not in val_set:
                continue
            if not (args.feature_cache / key / args.pixel_name).is_file():
                continue
            if in_train:
                train.append((key, path))
                if args.train_limit and len(train) >= args.train_limit:
                    break
            else:
                val[key] = path
    missing = val_set - val.keys()
    if missing or not train or not val:
        raise ValueError(f"Matched {len(train)} train and {len(val)} validation scenes. Missing dev IDs: {sorted(missing)[:5]}")
    return {"train": train, "val": [(k, val[k]) for k in val_ids]}


@torch.inference_mode()
def encode_row(model, teacher, builder, fields, device):
    from .image_codec import load_pickle_gz
    pixels, gt_path, *future = fields
    images = load_pickle_gz(pixels)
    images.update(builder.load_cached_extras(pixels))
    features = {k: v.unsqueeze(0).to(device) for k, v in images.items()}
    scene, _, final, prior = model.fixed_candidates(features)
    labels = teacher.label(features, candidates=final, prior_candidates=prior, native=False, return_latent=True,
                           scene_tokens=features.get("teacher_scene_tokens"), scene_valid=features.get("teacher_scene_valid"))
    row = dict(scene_tokens=scene[0], ego_status=features["ego_status"][0], trajectory_candidates=final[0].float(),
               prior_candidates=prior[0].float(), student_teacher_latent=labels["student_teacher_latent"][0],
               prior_teacher_latent=labels["prior_teacher_latent"][0],
               teacher_aux_prob=labels["student_subscore_logits"][0][..., [2, 5]].sigmoid(),
               trajectory=load_pickle_gz(gt_path)["trajectory"])
    if future:
        row.update(load_pickle_gz(future[0]))
    return {k: v.detach().cpu().numpy() for k, v in row.items()}


def main():
    import yaml
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from .dino_drift_agent import DinoDriftAgent
    from .dino_drift_features import DinoDriftFeatureBuilder
    from .teacher_adapter import TeacherAdapter

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-config", "teacher", "metric-cache", "feature-cache", "output", "val-manifest", "ready-file"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Override the latest completed source checkpoint")
    parser.add_argument("--resume", type=Path, help="Reuse the producer recorded in a PDM training checkpoint")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--require-complete-metrics", action="store_true",
                        help="Use the same feature scenes as the metric builder and require a cache for every one")
    args = parser.parse_args()
    if args.workers < 1 or any(n is not None and n < 1 for n in (args.train_limit, args.val_limit)):
        parser.error("Workers and optional scene limits must be positive")
    with args.run_config.open() as stream:
        run = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if args.resume:
        training_source = torch.load(args.resume, map_location="meta", weights_only=True, mmap=True)["pdm_training_source"]
        args.checkpoint = args.checkpoint or Path(training_source["checkpoint"])
    source, source_sha, epoch, step = pin_checkpoint(args.checkpoint, args.run_config.resolve().parents[2],
                                                     args.output.resolve() / "sources")
    if args.resume and source_sha != training_source["sha256"]:
        raise ValueError("Resume checkpoint and selected candidate producer have different SHA-256 digests")
    if args.resume:
        digest = training_source["manifest_sha256"]
        path = recorded_manifest(training_source, args.output)
        if path is not None:
            if file_digest(path) != digest:
                raise ValueError(f"Candidate manifest changed since the checkpoint: {path}")
            previous = json.loads(path.read_bytes())
            args.train_limit, args.val_limit = len(previous["train"]), len(previous["val"])
            if all((path.parent.parent / p).is_file() for split in ("train", "val") for p in previous[split]):
                print(f"Reusing checkpoint candidate pool: train={args.train_limit} val={args.val_limit}", flush=True)
                write_ready(args.ready_file, source, path)
                return
    config = OmegaConf.create(run["agent"]["config"])
    config.teacher_checkpoint_path = str(args.teacher)
    config.supervision_mode = "pdm_selector"
    config.online_teacher_mode = "off"
    config.use_cached_teacher_scene = True
    student_cfg = instantiate(config)
    builder = DinoDriftFeatureBuilder(student_cfg)
    args.pixel_name = builder.get_unique_name() + ".gz"
    groups = scene_paths(args, run, include_missing=args.require_complete_metrics)
    device = torch.device(args.device)
    identity = dict(schema=1, producer=source_sha, teacher=file_digest(args.teacher), config=file_digest(args.run_config),
                    prior="eval-seed0", device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device))
    root = args.output.resolve() / hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(source_sha256=source_sha, source_epoch=epoch, source_step=step, identity=identity, train=[], val=[])
    pending = []
    for split, pairs in groups.items():
        for key, metric in pairs:
            directory = args.feature_cache / key
            fields = [directory / args.pixel_name, directory / "dino_drift_target_v1.gz"]
            if student_cfg.use_future_emb_loss:
                fields.append(directory / "dino_drift_future_emb_v1.gz")
            stamps = [(s.st_size, s.st_mtime_ns) for s in (p.stat() for p in [metric, *fields])]
            stamp = hashlib.sha256(repr(stamps).encode()).hexdigest()[:16]
            relative = key + "-" + stamp + ".npz"
            manifest[split].append(relative)
            if not (root / relative).is_file():
                pending.append((metric, root / relative, fields))
    encoded = json.dumps(manifest, separators=(",", ":")).encode()
    manifest_digest = hashlib.sha256(encoded).hexdigest()
    if args.resume and manifest_digest != training_source["manifest_sha256"]:
        raise ValueError("The candidate groups differ from those of the PDM run being resumed")
    print(f"Fixed PDM pool: train={len(manifest['train'])} val={len(manifest['val'])} to prepare={len(pending)}", flush=True)
    if pending:
        model = DinoDriftAgent(student_cfg, checkpoint_path=str(source))._model.eval().to(device)
        teacher = TeacherAdapter(student_cfg)
        futures = deque()
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for index, (metric, destination, fields) in enumerate(pending, 1):
                row = encode_row(model, teacher, builder, fields, device)
                futures.append(pool.submit(score_and_save, metric, destination, row))
                if len(futures) >= 2 * args.workers:
                    futures.popleft().result()
                if index % 256 == 0:
                    print(f"Prepared {index - len(futures)}/{len(pending)} scenes", flush=True)
            for future in futures:
                future.result()
    sets = root / "sets"
    sets.mkdir(exist_ok=True)
    path = sets / (manifest_digest[:20] + ".json")
    with NamedTemporaryFile(dir=sets, delete=False) as stream:
        stream.write(encoded)
    os.replace(stream.name, path)
    write_ready(args.ready_file, source, path)


if __name__ == "__main__":
    main()
