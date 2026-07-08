import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from hdp_nuplan.model.drift_utils.drift import official_drift_loss, official_drift_target
from hdp_nuplan.model.hyper_drift_planner import Hyper_Drift_Planner
from hdp_nuplan.utils.config import Config
from hdp_nuplan.utils.dataset import DiffusionPlannerData
from hdp_nuplan.utils.train_utils import load_ckpt, maybe_state_dict, strip_module_prefix


BATCH_KEYS = (
    "ego_current_state",
    "ego_future_gt",
    "neighbor_agents_past",
    "neighbors_future_gt",
    "lanes",
    "lanes_speed_limit",
    "lanes_has_speed_limit",
    "route_lanes",
    "route_lanes_speed_limit",
    "route_lanes_has_speed_limit",
    "static_objects",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save mode23 multimodal trajectories and compute open-loop drift diagnostics."
    )
    parser.add_argument("--args_file", default='/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/2026-05-17-segmode23_ner/args.json', help="Training args.json used to build the planner.")
    parser.add_argument("--ckpt_path", default='/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/2026-05-17-segmode23_ner/model_epoch_80_trainloss_0.0575.pth', help="Checkpoint file or directory.")
    parser.add_argument("--data_dir", default='/mnt/F/preprocess_mini/preprocess', help="Preprocessed dataset directory.")
    parser.add_argument("--data_list", default='/home/syk/workspace/Planner/HDP-nuplan/preprocess_mini.json', help="JSON list of sample files under data_dir.")
    parser.add_argument("--output_dir", default='/mnt/F/exp/simulation/closed_loop_reactive_agents/hyper_drift_planner/segmode23_ner_80', help="Directory for trajectory npz files and metrics.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--use_ema", action="store_true", help="Prefer EMA weights when present.")
    parser.add_argument("--no_save_npz", action="store_true", help="Only write metrics, not trajectory npz files.")
    parser.add_argument("--save_normalized", action="store_true", help="Also save normalized pred/delta tensors.")
    parser.add_argument("--drift_alphas", type=float, nargs="*", default=(0.1, 0.25, 0.5))
    parser.add_argument("--miss_threshold", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def read_data_list(path: str) -> List[str]:
    with open(path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected data_list to be a JSON list, got {type(data).__name__}")
    return [str(x) for x in data]


def load_planner(config: Config, ckpt_path: str, device: torch.device, use_ema: bool) -> Hyper_Drift_Planner:
    model = Hyper_Drift_Planner(config).to(device)
    ckpt = load_ckpt(ckpt_path, map_location=device, prefer_scorer=False)

    if maybe_state_dict(ckpt):
        state_dict = ckpt
    else:
        state_dict = None
        if use_ema:
            state_dict = ckpt.get("planner_ema_state_dict", None) or ckpt.get("ema_state_dict", None)
        if state_dict is None:
            state_dict = ckpt.get("planner_state_dict", None) or ckpt.get("model", None)
        if state_dict is None and not use_ema:
            state_dict = ckpt.get("planner_ema_state_dict", None) or ckpt.get("ema_state_dict", None)

    if state_dict is None:
        raise KeyError("No planner state_dict found in checkpoint.")

    state_dict = strip_module_prefix(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[eval] missing keys: {len(missing)}")
    if unexpected:
        print(f"[eval] unexpected keys: {len(unexpected)}")
    model.eval()
    return model


def move_batch_to_inputs(
    batch: Tuple[torch.Tensor, ...],
    device: torch.device,
    config: Config,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = tuple(x.to(device, non_blocking=True) for x in batch)
    raw = dict(zip(BATCH_KEYS, batch))

    inputs = {
        "ego_current_state": raw["ego_current_state"],
        "neighbor_agents_past": raw["neighbor_agents_past"],
        "lanes": raw["lanes"],
        "lanes_speed_limit": raw["lanes_speed_limit"],
        "lanes_has_speed_limit": raw["lanes_has_speed_limit"],
        "route_lanes": raw["route_lanes"],
        "route_lanes_speed_limit": raw["route_lanes_speed_limit"],
        "route_lanes_has_speed_limit": raw["route_lanes_has_speed_limit"],
        "static_objects": raw["static_objects"],
    }

    ego_future = raw["ego_future_gt"][:, : config.future_len]
    ego_future_xycs = torch.cat(
        [
            ego_future[..., :2],
            torch.stack([ego_future[..., 2].cos(), ego_future[..., 2].sin()], dim=-1),
        ],
        dim=-1,
    )

    neighbors_future = raw["neighbors_future_gt"]
    neighbors_mask = torch.sum(torch.ne(neighbors_future[..., :3], 0), dim=-1) == 0
    neighbors_future_xycs = torch.cat(
        [
            neighbors_future[..., :2],
            torch.stack([neighbors_future[..., 2].cos(), neighbors_future[..., 2].sin()], dim=-1),
        ],
        dim=-1,
    )
    neighbors_future_xycs[neighbors_mask] = 0.0

    inputs = config.observation_normalizer(inputs)
    inputs["epoch"] = 0
    inputs["ego_future_gt"] = ego_future_xycs
    inputs["neighbors_future_gt"] = neighbors_future_xycs
    inputs["neighbors_future_mask"] = neighbors_mask
    return inputs, ego_future_xycs, neighbors_future_xycs, neighbors_mask


def build_gt_norm(gt_xycs: torch.Tensor, config: Config) -> torch.Tensor:
    gt_vel = torch.diff(
        torch.cat([torch.zeros_like(gt_xycs[:, :1], device=gt_xycs.device), gt_xycs], dim=1),
        dim=1,
    )
    gt_vel[..., 2:] = gt_xycs[..., 2:]
    return config.state_normalizer(gt_vel)


def postprocess_norm_trajectory(pred_norm: torch.Tensor, config: Config) -> torch.Tensor:
    original_shape = pred_norm.shape
    flat = pred_norm.reshape(-1, original_shape[-2], original_shape[-1])
    unnorm = config.state_normalizer.inverse(flat)
    world = torch.cat([torch.cumsum(unnorm[..., :2], dim=-2), unnorm[..., 2:]], dim=-1)
    return world.reshape(*original_shape[:-2], original_shape[-2], original_shape[-1])


def angular_error(pred_xycs: torch.Tensor, gt_xycs: torch.Tensor) -> torch.Tensor:
    pred_h = torch.atan2(pred_xycs[..., 3], pred_xycs[..., 2])
    gt_h = torch.atan2(gt_xycs[..., 3], gt_xycs[..., 2])
    diff = pred_h - gt_h
    return torch.atan2(torch.sin(diff), torch.cos(diff)).abs()


def trajectory_metrics(
    candidates: torch.Tensor,
    gt_xycs: torch.Tensor,
    prefix: str,
    miss_threshold: float,
) -> Dict[str, torch.Tensor]:
    T = min(candidates.shape[-2], gt_xycs.shape[-2])
    candidates = candidates[:, :, :T]
    gt_xycs = gt_xycs[:, :T]

    xy_dist = torch.linalg.norm(candidates[..., :2] - gt_xycs[:, None, :, :2], dim=-1)
    ade = xy_dist.mean(dim=-1)
    fde = xy_dist[..., -1]
    best_ade, best_idx = ade.min(dim=1)
    best_fde = fde.gather(1, best_idx[:, None]).squeeze(1)

    heading_mae = angular_error(candidates, gt_xycs[:, None]).mean(dim=-1)
    best_heading_mae = heading_mae.gather(1, best_idx[:, None]).squeeze(1)

    metrics = {
        f"{prefix}_mean_ade": ade.mean(dim=1),
        f"{prefix}_min_ade": best_ade,
        f"{prefix}_mean_fde": fde.mean(dim=1),
        f"{prefix}_fde_at_min_ade": best_fde,
        f"{prefix}_miss_rate": (best_fde > miss_threshold).float(),
        f"{prefix}_best_idx": best_idx.float(),
        f"{prefix}_best_heading_mae": best_heading_mae,
    }

    B, M = candidates.shape[:2]
    if M > 1:
        flat_xy = candidates[..., :2].reshape(B, M, -1)
        pair = torch.cdist(flat_xy, flat_xy, p=2)
        eye = torch.eye(M, device=candidates.device, dtype=torch.bool).unsqueeze(0)
        valid_pair = pair.masked_fill(eye, float("nan"))
        metrics[f"{prefix}_pairwise_dist_mean"] = torch.nanmean(valid_pair, dim=(1, 2))
        metrics[f"{prefix}_pairwise_dist_min"] = pair.masked_fill(eye, float("inf")).amin(dim=(1, 2))
    else:
        zero = torch.zeros(candidates.shape[0], device=candidates.device, dtype=candidates.dtype)
        metrics[f"{prefix}_pairwise_dist_mean"] = zero
        metrics[f"{prefix}_pairwise_dist_min"] = zero

    return metrics


def drift_diagnostics(
    outputs: Dict[str, torch.Tensor],
    gt_norm: torch.Tensor,
    gt_xycs: torch.Tensor,
    config: Config,
    alphas: Iterable[float],
    miss_threshold: float,
) -> Dict[str, torch.Tensor]:
    if "pred_all" not in outputs or "delta_all" not in outputs:
        return {}

    pred_norm = outputs["pred_all"]
    delta = outputs["delta_all"]
    if pred_norm.shape != delta.shape:
        return {}

    T = min(pred_norm.shape[-2], gt_norm.shape[-2])
    pred_norm = pred_norm[:, :, :T]
    delta = delta[:, :, :T]
    gt_norm = gt_norm[:, :T]
    gt_xycs = gt_xycs[:, :T]

    prior_norm = pred_norm - delta
    B, M, _, D = pred_norm.shape
    S = T * D
    temperatures = tuple(float(x) for x in getattr(config, "temperatures", (0.02, 0.05, 0.2)))

    residual_gen = delta.reshape(B, M, S)
    residual_pos = (gt_norm[:, None] - prior_norm).reshape(B, M, S)
    loss_vec, info = official_drift_loss(
        gen=residual_gen,
        fixed_pos=residual_pos,
        fixed_neg=None,
        R_list=temperatures,
    )

    metrics: Dict[str, torch.Tensor] = {
        "drift_raw": loss_vec,
        "drift_residual_gap": (residual_gen - residual_pos).abs().mean(dim=(1, 2)),
        "drift_residual_gen_norm": residual_gen.norm(dim=-1).mean(dim=1),
        "drift_residual_pos_norm": residual_pos.norm(dim=-1).mean(dim=1),
    }
    for key, value in info.items():
        if torch.is_tensor(value):
            metrics[f"drift_{key}"] = value.detach().expand(B)

    target, _, _ = official_drift_target(
        gen=residual_gen,
        fixed_pos=residual_pos,
        fixed_neg=None,
        R_list=temperatures,
    )
    force = target - residual_gen
    metrics["drift_force_norm"] = force.norm(dim=-1).mean(dim=1)

    for alpha in alphas:
        alpha = float(alpha)
        step_residual = residual_gen + alpha * force
        step_pred_norm = prior_norm + step_residual.reshape(B, M, T, D)
        step_pred = postprocess_norm_trajectory(step_pred_norm, config)
        step_metrics = trajectory_metrics(
            step_pred,
            gt_xycs,
            prefix=f"drift_step_{alpha:g}",
            miss_threshold=miss_threshold,
        )
        metrics.update(step_metrics)

    return metrics


def tensor_to_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def update_rows(
    rows: List[Dict[str, object]],
    sample_ids: List[str],
    metrics: Dict[str, torch.Tensor],
) -> None:
    metric_np = {key: tensor_to_numpy(value).reshape(-1) for key, value in metrics.items()}
    for i, sample_id in enumerate(sample_ids):
        row: Dict[str, object] = {"sample_id": sample_id}
        for key, values in metric_np.items():
            row[key] = float(values[i])
        rows.append(row)


def summarize_rows(rows: List[Dict[str, object]]) -> Dict[str, object]:
    if not rows:
        return {}

    keys = [key for key in rows[0].keys() if key != "sample_id"]
    summary: Dict[str, object] = {"num_samples": len(rows)}
    for key in keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
        if key.endswith("_best_idx"):
            idx = values.astype(np.int64)
            hist = np.bincount(idx).astype(np.float64)
            prob = hist / max(float(hist.sum()), 1.0)
            nonzero = prob[prob > 0]
            summary[f"{key}_hist"] = hist.astype(np.int64).tolist()
            summary[f"{key}_entropy"] = float(-(nonzero * np.log(nonzero)).sum())
    return summary


def save_metrics_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = ["sample_id"] + sorted(key for key in rows[0].keys() if key != "sample_id")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_batch_npz(
    path: Path,
    sample_ids: List[str],
    outputs: Dict[str, torch.Tensor],
    gt_xycs: torch.Tensor,
    gt_norm: torch.Tensor,
    metrics: Dict[str, torch.Tensor],
    save_normalized: bool,
) -> None:
    arrays: Dict[str, np.ndarray] = {
        "sample_id": np.asarray(sample_ids),
        "gt_xycs": tensor_to_numpy(gt_xycs),
        "gt_norm": tensor_to_numpy(gt_norm),
    }

    for key in ["prediction_all", "prior_all", "mode_all", "candidate_scores", "best_idx"]:
        value = outputs.get(key, None)
        if torch.is_tensor(value):
            arrays[key] = tensor_to_numpy(value)

    if save_normalized:
        for key in ["pred_all", "delta_all"]:
            value = outputs.get(key, None)
            if torch.is_tensor(value):
                arrays[key] = tensor_to_numpy(value)

    for key, value in metrics.items():
        if key.endswith("_best_idx") or key in {"drift_raw", "drift_force_norm"}:
            arrays[f"metric_{key}"] = tensor_to_numpy(value)

    np.savez_compressed(path, **arrays)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    traj_dir = output_dir / "trajectories"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_save_npz:
        traj_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    config = Config(args.args_file)
    config.device = str(device)
    config.ddp = False

    dataset = DiffusionPlannerData(
        args.data_dir,
        args.data_list,
        config.agent_num,
        config.predicted_neighbor_num,
        config.future_len,
    )
    data_list = read_data_list(args.data_list)
    max_samples = len(dataset) if args.max_samples is None else min(args.max_samples, len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = load_planner(config, args.ckpt_path, device=device, use_ema=args.use_ema)

    rows: List[Dict[str, object]] = []
    manifest_path = output_dir / "manifest.jsonl"
    processed = 0

    with open(manifest_path, "w") as manifest, torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            if processed >= max_samples:
                break

            batch_size = batch[0].shape[0]
            keep = min(batch_size, max_samples - processed)
            if keep < batch_size:
                batch = tuple(x[:keep] for x in batch)
                batch_size = keep

            sample_ids = data_list[processed : processed + batch_size]
            inputs, gt_xycs, _, _ = move_batch_to_inputs(batch, device=device, config=config)
            gt_norm = build_gt_norm(gt_xycs, config)

            _, outputs = model(inputs)
            if "prediction_all" not in outputs:
                raise KeyError("Model outputs do not contain prediction_all; cannot evaluate multimodal trajectories.")

            prediction_all = outputs["prediction_all"][:, :, : gt_xycs.shape[1]]
            metrics = trajectory_metrics(
                prediction_all,
                gt_xycs,
                prefix="pred",
                miss_threshold=args.miss_threshold,
            )

            if "prior_all" in outputs and torch.is_tensor(outputs["prior_all"]):
                prior_all = outputs["prior_all"][:, :, : gt_xycs.shape[1]]
                prior_metrics = trajectory_metrics(
                    prior_all,
                    gt_xycs,
                    prefix="prior",
                    miss_threshold=args.miss_threshold,
                )
                metrics.update(prior_metrics)
                metrics["improve_mean_ade_from_prior"] = metrics["prior_mean_ade"] - metrics["pred_mean_ade"]
                metrics["improve_min_ade_from_prior"] = metrics["prior_min_ade"] - metrics["pred_min_ade"]
                metrics["improve_fde_at_min_ade_from_prior"] = (
                    metrics["prior_fde_at_min_ade"] - metrics["pred_fde_at_min_ade"]
                )

            metrics.update(
                drift_diagnostics(
                    outputs=outputs,
                    gt_norm=gt_norm,
                    gt_xycs=gt_xycs,
                    config=config,
                    alphas=args.drift_alphas,
                    miss_threshold=args.miss_threshold,
                )
            )

            update_rows(rows, sample_ids, metrics)

            if not args.no_save_npz:
                npz_name = f"batch_{batch_idx:06d}.npz"
                save_batch_npz(
                    traj_dir / npz_name,
                    sample_ids=sample_ids,
                    outputs=outputs,
                    gt_xycs=gt_xycs,
                    gt_norm=gt_norm,
                    metrics=metrics,
                    save_normalized=args.save_normalized,
                )
                manifest.write(json.dumps({"file": str(Path("trajectories") / npz_name), "sample_id": sample_ids}) + "\n")

            processed += batch_size
            print(f"[eval] processed {processed}/{max_samples}", flush=True)

    summary = summarize_rows(rows)
    save_metrics_csv(output_dir / "metrics_per_sample.csv", rows)
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
