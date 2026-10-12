import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hdp_nuplan.model.hyper_drift_planner import Hyper_Drift_Planner
from hdp_nuplan.utils.config import Config
from hdp_nuplan.utils.dataset import DiffusionPlannerData
from hdp_nuplan.utils.train_utils import strip_module_prefix


def resolve_checkpoint(path: str) -> str:
    p = Path(path)
    if p.is_dir():
        for name in ("latest.pth", "model.pth"):
            candidate = p / name
            if candidate.exists():
                return str(candidate)
        matches = sorted(p.glob("*.pth"))
        if matches:
            return str(matches[-1])
    return str(p)


def load_planner_checkpoint(model: torch.nn.Module, ckpt_path: str, device: str, use_ema: bool = True) -> None:
    ckpt_path = resolve_checkpoint(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict) and all(torch.is_tensor(v) for v in ckpt.values()):
        state_dict = ckpt
    elif use_ema and isinstance(ckpt, dict):
        state_dict = (
            ckpt.get("planner_ema_state_dict")
            or ckpt.get("ema_state_dict")
            or ckpt.get("planner_state_dict")
            or ckpt.get("model")
        )
    elif isinstance(ckpt, dict):
        state_dict = ckpt.get("planner_state_dict") or ckpt.get("model") or ckpt.get("ema_state_dict")
    else:
        raise TypeError(f"Unsupported checkpoint type: {type(ckpt)}")

    if state_dict is None:
        raise KeyError(f"No planner state_dict found in checkpoint: {ckpt_path}")

    state_dict = strip_module_prefix(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[warn] missing keys: {len(missing)}")
    if unexpected:
        print(f"[warn] unexpected keys: {len(unexpected)}")


def as_float_tensor(x: torch.Tensor, device: str) -> torch.Tensor:
    return x.to(device=device, dtype=torch.float32, non_blocking=True)


def build_normalized_ego_future(ego_future_xycs: torch.Tensor, cfg: Config) -> torch.Tensor:
    ego_future_delta = torch.diff(
        torch.cat([torch.zeros_like(ego_future_xycs[:, :1]), ego_future_xycs], dim=1),
        dim=1,
    )
    ego_future_delta[..., 2:] = ego_future_xycs[..., 2:]
    return cfg.state_normalizer(ego_future_delta)


def make_batch_inputs(batch, cfg: Config, device: str):
    inputs = {
        "ego_current_state": as_float_tensor(batch[0], device),
        "neighbor_agents_past": as_float_tensor(batch[2], device),
        "lanes": as_float_tensor(batch[4], device),
        "lanes_speed_limit": as_float_tensor(batch[5], device),
        "lanes_has_speed_limit": as_float_tensor(batch[6], device),
        "route_lanes": as_float_tensor(batch[7], device),
        "route_lanes_speed_limit": as_float_tensor(batch[8], device),
        "route_lanes_has_speed_limit": as_float_tensor(batch[9], device),
        "static_objects": as_float_tensor(batch[10], device),
    }

    ego_future = as_float_tensor(batch[1], device)[:, : cfg.future_len]
    ego_future_xycs = torch.cat(
        [
            ego_future[..., :2],
            torch.stack([ego_future[..., 2].cos(), ego_future[..., 2].sin()], dim=-1),
        ],
        dim=-1,
    )

    inputs = cfg.observation_normalizer(inputs)
    ego_future_norm = build_normalized_ego_future(ego_future_xycs, cfg)
    return inputs, ego_future_xycs, ego_future_norm


@torch.no_grad()
def multimodal_metrics(pred_all: torch.Tensor, gt_xycs: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Args:
        pred_all: [B, M, T, 4], metric local trajectory, x/y/cos/sin.
        gt_xycs:  [B, T, 4], metric local trajectory, x/y/cos/sin.

    Returns batch-level vectors plus scalar diversity terms.
    """
    if pred_all.ndim == 3:
        pred_all = pred_all[:, None]
    if pred_all.ndim != 4:
        raise ValueError(f"pred_all must be [B, M, T, 4], got {tuple(pred_all.shape)}")

    t = min(pred_all.shape[-2], gt_xycs.shape[-2])
    pred_xy = pred_all[:, :, :t, :2]
    gt_xy = gt_xycs[:, None, :t, :2]

    point_l2 = torch.linalg.norm(pred_xy - gt_xy, dim=-1)  # [B, M, T]
    ade_all = point_l2.mean(dim=-1)                        # [B, M]
    fde_all = point_l2[:, :, -1]                           # [B, M]

    min_ade, oracle_idx_ade = ade_all.min(dim=1)
    min_fde, oracle_idx_fde = fde_all.min(dim=1)

    b, m, _, _ = pred_xy.shape
    if m > 1:
        i, j = torch.triu_indices(m, m, offset=1, device=pred_xy.device)
        pair_dist = torch.linalg.norm(pred_xy[:, i] - pred_xy[:, j], dim=-1)  # [B, P, T]
        pair_ade = pair_dist.mean(dim=-1)                                     # [B, P]
        pair_fde = pair_dist[:, :, -1]                                        # [B, P]
        diversity_ade = pair_ade.mean(dim=1)
        diversity_fde = pair_fde.mean(dim=1)
        diversity_min_ade = pair_ade.min(dim=1).values
    else:
        diversity_ade = pred_xy.new_zeros(b)
        diversity_fde = pred_xy.new_zeros(b)
        diversity_min_ade = pred_xy.new_zeros(b)

    return {
        "minADE": min_ade,
        "minFDE": min_fde,
        "oracle_idx_ADE": oracle_idx_ade.float(),
        "oracle_idx_FDE": oracle_idx_fde.float(),
        "diversityADE": diversity_ade,
        "diversityFDE": diversity_fde,
        "diversityMinADE": diversity_min_ade,
        "meanADE_all_modes": ade_all.mean(dim=1),
        "meanFDE_all_modes": fde_all.mean(dim=1),
    }


@torch.no_grad()
def residual_gap_metrics(pred_norm_all: Optional[torch.Tensor], gt_norm: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Candidate residual gap in normalized residual space.

    In the residual-drifting loss:
        residual_gen_i = pred_i - prior_i
        residual_pos_i = gt - prior_i
        gap_i = |residual_gen_i - residual_pos_i|

    Since both terms use the same prior_i, this equals |pred_i - gt| in the
    normalized incremental trajectory space.
    """
    if pred_norm_all is None:
        return {}
    if pred_norm_all.ndim == 3:
        pred_norm_all = pred_norm_all[:, None]
    t = min(pred_norm_all.shape[-2], gt_norm.shape[-2])
    gap_all = (pred_norm_all[:, :, :t] - gt_norm[:, None, :t]).abs().mean(dim=(2, 3))
    return {
        "candidate_residual_gap": gap_all.mean(dim=1),
        "candidate_residual_min_gap": gap_all.min(dim=1).values,
    }


def update_sum(acc: Dict[str, float], count: int, metrics: Dict[str, torch.Tensor]) -> int:
    batch_size = next(iter(metrics.values())).shape[0]
    for key, value in metrics.items():
        acc[key] = acc.get(key, 0.0) + float(value.detach().sum().cpu())
    return count + batch_size


def finalize(acc: Dict[str, float], count: int) -> Dict[str, float]:
    return {key: value / max(count, 1) for key, value in sorted(acc.items())}


def build_config(args) -> Config:
    overrides = {
        "ddp": False,
        "device": args.device,
    }
    for key in [
        "train_set",
        "train_set_list",
        "anchor_path",
        "future_len",
        "num_modes",
        "prior_type",
        "noise_std",
        "is_seg_decoder",
        "action_len",
        "action_overlap",
        "assemble_method",
    ]:
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    return Config(args.args_json, **overrides)


def iter_rows(summary: Dict[str, float]) -> Iterable[Dict[str, float]]:
    for metric, value in summary.items():
        yield {"metric": metric, "value": value}


def percentile(values, q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


class InferenceProfiler:
    def __init__(self, enabled: bool, device: str, warmup_batches: int = 5):
        self.enabled = bool(enabled)
        self.device = str(device)
        self.warmup_batches = max(0, int(warmup_batches))
        self.use_cuda = self.enabled and self.device.startswith("cuda") and torch.cuda.is_available()

        self.batch_latencies_ms = []
        self.sample_latencies_ms = []
        self.peak_allocated_mib = []
        self.forward_extra_allocated_mib = []
        self.profiled_batches = 0
        self.profiled_samples = 0

    def start(self):
        if not self.enabled:
            return None
        if self.use_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start_allocated = torch.cuda.memory_allocated()
        else:
            start_allocated = 0
        return time.perf_counter(), start_allocated

    def stop(self, state, batch_idx: int, batch_size: int) -> None:
        if not self.enabled or state is None:
            return
        if self.use_cuda:
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - state[0]

        if batch_idx < self.warmup_batches:
            return

        batch_size = int(batch_size)
        self.profiled_batches += 1
        self.profiled_samples += batch_size
        self.batch_latencies_ms.append(elapsed_s * 1000.0)
        self.sample_latencies_ms.append(elapsed_s * 1000.0 / max(batch_size, 1))

        if self.use_cuda:
            peak_allocated = torch.cuda.max_memory_allocated()
            start_allocated = state[1]
            mib = 1024.0 * 1024.0
            self.peak_allocated_mib.append(peak_allocated / mib)
            self.forward_extra_allocated_mib.append(
                max(0.0, float(peak_allocated - start_allocated)) / mib
            )

    def summary(self) -> Dict[str, float]:
        if not self.enabled:
            return {}

        out = {
            "profile_warmup_batches": float(self.warmup_batches),
            "profiled_batches": float(self.profiled_batches),
            "profiled_samples": float(self.profiled_samples),
        }
        if self.profiled_batches == 0:
            return out

        total_latency_s = sum(self.batch_latencies_ms) / 1000.0
        out.update(
            {
                "latency_batch_mean_ms": sum(self.batch_latencies_ms) / len(self.batch_latencies_ms),
                "latency_batch_p50_ms": percentile(self.batch_latencies_ms, 0.50),
                "latency_batch_p95_ms": percentile(self.batch_latencies_ms, 0.95),
                "latency_sample_mean_ms": sum(self.sample_latencies_ms) / len(self.sample_latencies_ms),
                "throughput_samples_per_s": self.profiled_samples / max(total_latency_s, 1e-12),
            }
        )
        if self.peak_allocated_mib:
            out.update(
                {
                    "peak_allocated_mean_mib": sum(self.peak_allocated_mib) / len(self.peak_allocated_mib),
                    "peak_allocated_max_mib": max(self.peak_allocated_mib),
                    "forward_extra_allocated_mean_mib": (
                        sum(self.forward_extra_allocated_mib) / len(self.forward_extra_allocated_mib)
                    ),
                    "forward_extra_allocated_max_mib": max(self.forward_extra_allocated_mib),
                }
            )
        return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Open-loop minADE/minFDE and trajectory diversity evaluation for HDP-nuplan."
    )
    parser.add_argument("--args-json", default='/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/hyper-drift-planner-training/2026-09-17-segmode25_noseg/args.json', help="Training args.json used to build the model.")
    parser.add_argument("--checkpoint", default='/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/hyper-drift-planner-training/2026-09-17-segmode25_noseg/model_epoch_80_trainloss_0.0250.pth', help="Planner checkpoint .pth or directory containing latest.pth.")
    parser.add_argument("--train-set", default='/home/syk/workspace/preprocess_mini', help="Directory of preprocessed .npz files.")
    parser.add_argument("--train-set-list", default='/home/syk/workspace/Planner/HDP-nuplan/preprocess_mini.json', help="JSON list of preprocessed .npz filenames.")
    parser.add_argument("--anchor-path", default='/home/syk/workspace/Planner/HDP-nuplan/hdp_nuplan/data_process/anchor_traj_20_2_astd.pt', help="Override anchor_path from args.json.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--no-ema", action="store_true", help="Load raw planner weights instead of EMA weights.")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-csv", default=None)

    # Optional ablation overrides. Leave unset to use args.json.
    parser.add_argument("--future-len", type=int, default=None)
    parser.add_argument("--num-modes", type=int, default=None)
    parser.add_argument("--prior-type", choices=["anchor_gaussian", "fixed_anchor", "learned_query", "random_z"], default=None)
    parser.add_argument("--noise-std", type=float, default=None)
    parser.add_argument("--is-seg-decoder", type=lambda x: str(x).lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--action-len", type=int, default=None)
    parser.add_argument("--action-overlap", type=int, default=None)
    parser.add_argument("--assemble-method", default=None)


    parser.add_argument("--amp", action="store_true", help="Use CUDA autocast during model inference.")
    parser.add_argument("--profile-inference", action="store_true", help="Measure model-forward latency and GPU memory.")
    parser.add_argument("--profile-warmup-batches", type=int, default=5, help="Exclude the first N batches from profiling stats.")
    parser.add_argument("--empty-cache-every", type=int, default=0, help="Call torch.cuda.empty_cache() every N batches; 0 disables it.")

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = build_config(args)
    dataset = DiffusionPlannerData(
        cfg.train_set,
        cfg.train_set_list,
        cfg.agent_num,
        cfg.predicted_neighbor_num,
        cfg.future_len,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        drop_last=False,
    )

    model = Hyper_Drift_Planner(cfg).to(args.device)
    load_planner_checkpoint(model, args.checkpoint, args.device, use_ema=not args.no_ema)
    model.eval()

    acc: Dict[str, float] = {}
    count = 0
    profiler = InferenceProfiler(
        enabled=args.profile_inference,
        device=args.device,
        warmup_batches=args.profile_warmup_batches,
    )

    total_batches = len(loader)
    if args.max_batches is not None:
        total_batches = min(total_batches, args.max_batches)

    progress = loader
    if tqdm is not None:
        progress = tqdm(loader, total=total_batches, desc="Evaluating", unit="batch")

    for batch_idx, batch in enumerate(progress):
        if args.max_batches is not None and batch_idx >= args.max_batches:
            break

        inputs, gt_xycs, gt_norm = make_batch_inputs(batch, cfg, args.device)

        profile_state = profiler.start()
        with torch.inference_mode():
            with torch.cuda.amp.autocast(enabled=args.amp and args.device.startswith("cuda")):
                _, outputs = model(inputs)
        profiler.stop(profile_state, batch_idx=batch_idx, batch_size=gt_xycs.shape[0])

        pred_all = outputs.get("prediction_all")
        if pred_all is None:
            pred = outputs.get("prediction")
            if pred is None:
                raise KeyError("Model output has neither 'prediction_all' nor 'prediction'.")
            pred_all = pred[:, None]

        metrics = multimodal_metrics(pred_all, gt_xycs)
        metrics.update(residual_gap_metrics(outputs.get("pred_all"), gt_norm))
        count = update_sum(acc, count, metrics)

        if tqdm is not None:
            progress.set_postfix(samples=count)

        del inputs, gt_xycs, gt_norm, outputs, pred_all, metrics
        if args.empty_cache_every and args.device.startswith("cuda") and (batch_idx + 1) % args.empty_cache_every == 0:
            torch.cuda.empty_cache()

    summary = finalize(acc, count)
    summary["num_samples"] = float(count)
    summary.update(profiler.summary())

    print(json.dumps(summary, indent=2, sort_keys=True))

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)

    if args.output_csv:
        Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["metric", "value"])
            writer.writeheader()
            writer.writerows(iter_rows(summary))


if __name__ == "__main__":
    main()
