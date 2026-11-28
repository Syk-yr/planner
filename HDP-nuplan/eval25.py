import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import torch
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hdp_nuplan.planner.candidate_feasibility import (
    MAX_LATERAL_SPEED_MPS, MAX_STEER_RAD, candidate_checks, pairwise_displacements, scene_metrics, summarize_scenes,
)
from hdp_nuplan.model.hyper_drift_planner import Hyper_Drift_Planner
from hdp_nuplan.utils.config import Config
from hdp_nuplan.utils.dataset import DiffusionPlannerData
from hdp_nuplan.utils.train_utils import strip_module_prefix


# -----------------------------------------------------------------------------
# Loading / data
# -----------------------------------------------------------------------------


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


def load_planner_checkpoint(
    model: torch.nn.Module,
    ckpt_path: str,
    device: str,
    use_ema: bool = True,
    strict: bool = False,
) -> str:
    ckpt_path = resolve_checkpoint(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device)

    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(ckpt)}")
    if ckpt and all(torch.is_tensor(v) for v in ckpt.values()):
        source, state_dict = "state_dict", ckpt
    else:
        keys = (("planner_ema_state_dict", "ema_state_dict", "planner_state_dict", "model") if use_ema
                else ("planner_state_dict", "model", "ema_state_dict"))
        source = next((k for k in keys if ckpt.get(k)), None)
        if source is None:
            raise KeyError(f"No planner state_dict found in checkpoint: {ckpt_path}")
        state_dict = ckpt[source]

    missing, unexpected = model.load_state_dict(strip_module_prefix(state_dict), strict=strict)
    if missing:
        print(f"[warn] missing keys: {len(missing)}")
    if unexpected:
        print(f"[warn] unexpected keys: {len(unexpected)}")
    return source


def as_float_tensor(x: torch.Tensor, device: str) -> torch.Tensor:
    return x.to(device=device, dtype=torch.float32, non_blocking=True)


def build_normalized_ego_future(
    ego_future_xycs: torch.Tensor,
    cfg: Config,
) -> torch.Tensor:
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


# -----------------------------------------------------------------------------
# Metric helpers
# -----------------------------------------------------------------------------


def _as_modes(x: torch.Tensor, name: str) -> torch.Tensor:
    if x.ndim == 3:
        x = x[:, None]
    if x.ndim != 4:
        raise ValueError(f"{name} must be [B,M,T,D], got {tuple(x.shape)}")
    if x.shape[-1] < 2:
        raise ValueError(f"{name} must contain x/y in the last dimension")
    return x


@torch.no_grad()
def accuracy_metrics(
    pred_all: torch.Tensor,
    gt_xycs: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """GT-based multimodal accuracy.

    Returns:
        metrics: every entry is [B], so it is safe for update_sum().
        ade_all: [B,M]
        fde_all: [B,M]
    """
    pred_all = _as_modes(pred_all, "pred_all")
    t = min(pred_all.shape[-2], gt_xycs.shape[-2])
    pred_xy = pred_all[:, :, :t, :2].float()
    gt_xy = gt_xycs[:, None, :t, :2].float()

    point_l2 = torch.linalg.vector_norm(pred_xy - gt_xy, dim=-1)  # [B,M,T]
    ade_all = point_l2.mean(dim=-1)                               # [B,M]
    fde_all = point_l2[:, :, -1]                                  # [B,M]

    min_ade, oracle_idx_ade = ade_all.min(dim=1)
    min_fde, oracle_idx_fde = fde_all.min(dim=1)

    metrics = {
        "minADE": min_ade,
        "minFDE": min_fde,
        "oracle_idx_ADE": oracle_idx_ade.float(),
        "oracle_idx_FDE": oracle_idx_fde.float(),
        "meanADE_all_modes": ade_all.mean(dim=1),
        "meanFDE_all_modes": fde_all.mean(dim=1),
    }
    return metrics, ade_all, fde_all


@torch.no_grad()
def pairwise_metrics(
    trajectories: Optional[torch.Tensor],
    prefix: str,
    probabilities: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Pairwise diversity in metric x/y space.

    Quantiles are computed across mode pairs *within each scene*, then averaged
    across scenes by update_sum(). This avoids storing tens of millions of pair
    distances for the full 100k-sample evaluation.
    """
    if trajectories is None:
        return {}

    trajectories = _as_modes(trajectories, prefix)
    xy = trajectories[..., :2].float()
    b, m, _, _ = xy.shape

    if m <= 1:
        zero = xy.new_zeros(b)
        return {
            f"{prefix}_diversityADE": zero,
            f"{prefix}_diversityFDE": zero,
            f"{prefix}_diversityMinADE": zero,
            f"{prefix}_pairADE_p50": zero,
            f"{prefix}_pairADE_p90": zero,
            f"{prefix}_pairADE_p99": zero,
            f"{prefix}_pairADE_max": zero,
            f"{prefix}_pairFDE_p50": zero,
            f"{prefix}_pairFDE_p90": zero,
            f"{prefix}_pairFDE_p99": zero,
            f"{prefix}_pairFDE_max": zero,
        }

    i, j, pair_ade, pair_fde = pairwise_displacements(xy)

    q = torch.tensor([0.50, 0.90, 0.99], device=xy.device, dtype=pair_ade.dtype)
    ade_q = torch.quantile(pair_ade, q, dim=1).transpose(0, 1)  # [B,3]
    fde_q = torch.quantile(pair_fde, q, dim=1).transpose(0, 1)  # [B,3]

    result = {
        f"{prefix}_diversityADE": pair_ade.mean(dim=1),
        f"{prefix}_diversityFDE": pair_fde.mean(dim=1),
        f"{prefix}_diversityMinADE": pair_ade.min(dim=1).values,
        f"{prefix}_pairADE_p50": ade_q[:, 0],
        f"{prefix}_pairADE_p90": ade_q[:, 1],
        f"{prefix}_pairADE_p99": ade_q[:, 2],
        f"{prefix}_pairADE_max": pair_ade.max(dim=1).values,
        f"{prefix}_pairFDE_p50": fde_q[:, 0],
        f"{prefix}_pairFDE_p90": fde_q[:, 1],
        f"{prefix}_pairFDE_p99": fde_q[:, 2],
        f"{prefix}_pairFDE_max": pair_fde.max(dim=1).values,
    }

    if probabilities is not None:
        prob = probabilities.float()
        if prob.ndim != 2 or prob.shape != (b, m):
            raise ValueError(
                f"probabilities must be [B,M]={b,m}, got {tuple(prob.shape)}"
            )
        prob = prob.clamp_min(0.0)
        prob = prob / prob.sum(dim=1, keepdim=True).clamp_min(1e-12)

        pair_weight = prob[:, i] * prob[:, j]  # [B,P]
        denom = pair_weight.sum(dim=1)
        safe_denom = denom.clamp_min(1e-12)

        weighted_ade = (pair_weight * pair_ade).sum(dim=1) / safe_denom
        weighted_fde = (pair_weight * pair_fde).sum(dim=1) / safe_denom
        weighted_ade = torch.where(denom > 1e-12, weighted_ade, torch.zeros_like(weighted_ade))
        weighted_fde = torch.where(denom > 1e-12, weighted_fde, torch.zeros_like(weighted_fde))

        result[f"{prefix}_weightedDiversityADE"] = weighted_ade
        result[f"{prefix}_weightedDiversityFDE"] = weighted_fde

    return result


@torch.no_grad()
def probability_metrics(
    probabilities: Optional[torch.Tensor],
) -> Dict[str, torch.Tensor]:
    if probabilities is None:
        return {}

    prob = probabilities.float()
    if prob.ndim != 2:
        raise ValueError(f"component probabilities must be [B,M], got {tuple(prob.shape)}")
    prob = prob.clamp_min(0.0)
    prob = prob / prob.sum(dim=1, keepdim=True).clamp_min(1e-12)

    entropy = -(prob * prob.clamp_min(1e-12).log()).sum(dim=1)
    return {
        "component_entropy": entropy,
        "effective_num_modes": entropy.exp(),
        "component_max_probability": prob.max(dim=1).values,
    }


@torch.no_grad()
def refinement_metrics(
    pred_world: Optional[torch.Tensor],
    prior_world: Optional[torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """How far the decoder moves each prior candidate in metric position space."""
    if pred_world is None or prior_world is None:
        return {}

    pred_world = _as_modes(pred_world, "prediction_all")
    prior_world = _as_modes(prior_world, "prior_all")
    if pred_world.shape[:2] != prior_world.shape[:2]:
        return {}

    t = min(pred_world.shape[-2], prior_world.shape[-2])
    dist = torch.linalg.vector_norm(
        pred_world[:, :, :t, :2].float() - prior_world[:, :, :t, :2].float(),
        dim=-1,
    )  # [B,M,T]
    per_mode_ade = dist.mean(dim=-1)
    per_mode_fde = dist[:, :, -1]
    return {
        "refineADE_from_prior": per_mode_ade.mean(dim=1),
        "refineFDE_from_prior": per_mode_fde.mean(dim=1),
        "refineMaxModeADE_from_prior": per_mode_ade.max(dim=1).values,
        "refineMaxModeFDE_from_prior": per_mode_fde.max(dim=1).values,
    }


@torch.no_grad()
def residual_gap_metrics(
    pred_norm_all: Optional[torch.Tensor],
    gt_norm: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Candidate error in normalized incremental trajectory space."""
    if pred_norm_all is None:
        return {}
    pred_norm_all = _as_modes(pred_norm_all, "pred_all(normalized)")
    t = min(pred_norm_all.shape[-2], gt_norm.shape[-2])
    gap_all = (
        pred_norm_all[:, :, :t].float() - gt_norm[:, None, :t].float()
    ).abs().mean(dim=(2, 3))
    return {
        "candidate_residual_gap": gap_all.mean(dim=1),
        "candidate_residual_min_gap": gap_all.min(dim=1).values,
    }


def get_component_probabilities(
    outputs: Dict[str, Any],
    expected_modes: int,
) -> Optional[torch.Tensor]:
    prob = outputs.get("component_probabilities")
    if prob is None:
        logits = outputs.get("mode_logits")
        if logits is not None:
            prob = logits.float().softmax(dim=-1)
    if prob is None:
        return None
    if prob.ndim != 2 or prob.shape[1] != expected_modes:
        return None
    return prob


# -----------------------------------------------------------------------------
# Streaming accumulators
# -----------------------------------------------------------------------------


def update_sum(
    acc: Dict[str, float],
    count: int,
    metrics: Dict[str, torch.Tensor],
) -> int:
    if not metrics:
        return count
    batch_size = next(iter(metrics.values())).shape[0]
    for key, value in metrics.items():
        if value.ndim != 1 or value.shape[0] != batch_size:
            raise ValueError(
                f"Metric {key} must be [B] for scalar accumulation, got {tuple(value.shape)}"
            )
        acc[key] = acc.get(key, 0.0) + float(value.detach().sum().cpu())
    return count + batch_size


def finalize(acc: Dict[str, float], count: int) -> Dict[str, float]:
    return {key: value / max(count, 1) for key, value in sorted(acc.items())}


class PerModeAccumulator:
    """Dataset-level per-mode ADE/FDE/probability/oracle rates."""

    def __init__(self):
        self.count = 0
        self.num_modes: Optional[int] = None
        self.ade_sum: Optional[torch.Tensor] = None
        self.fde_sum: Optional[torch.Tensor] = None
        self.prob_sum: Optional[torch.Tensor] = None
        self.prob_count = 0
        self.oracle_ade_count: Optional[torch.Tensor] = None
        self.oracle_fde_count: Optional[torch.Tensor] = None

    def _init(self, m: int) -> None:
        self.num_modes = m
        self.ade_sum = torch.zeros(m, dtype=torch.float64)
        self.fde_sum = torch.zeros(m, dtype=torch.float64)
        self.prob_sum = torch.zeros(m, dtype=torch.float64)
        self.oracle_ade_count = torch.zeros(m, dtype=torch.float64)
        self.oracle_fde_count = torch.zeros(m, dtype=torch.float64)

    @torch.no_grad()
    def update(
        self,
        ade_all: torch.Tensor,
        fde_all: torch.Tensor,
        probabilities: Optional[torch.Tensor],
    ) -> None:
        if ade_all.ndim != 2 or fde_all.shape != ade_all.shape:
            raise ValueError("ade_all/fde_all must both be [B,M]")
        b, m = ade_all.shape
        if self.num_modes is None:
            self._init(m)
        if m != self.num_modes:
            raise ValueError(f"Number of modes changed: {self.num_modes} -> {m}")

        self.ade_sum += ade_all.detach().double().sum(dim=0).cpu()
        self.fde_sum += fde_all.detach().double().sum(dim=0).cpu()

        oracle_ade = ade_all.argmin(dim=1).detach().cpu()
        oracle_fde = fde_all.argmin(dim=1).detach().cpu()
        self.oracle_ade_count += torch.bincount(oracle_ade, minlength=m).double()
        self.oracle_fde_count += torch.bincount(oracle_fde, minlength=m).double()

        if probabilities is not None:
            prob = probabilities.detach().float()
            prob = prob.clamp_min(0.0)
            prob = prob / prob.sum(dim=1, keepdim=True).clamp_min(1e-12)
            self.prob_sum += prob.double().sum(dim=0).cpu()
            self.prob_count += b

        self.count += b

    def summary(self) -> Dict[str, Any]:
        if self.count == 0 or self.num_modes is None:
            return {}
        result: Dict[str, Any] = {
            "per_mode_ADE": (self.ade_sum / self.count).tolist(),
            "per_mode_FDE": (self.fde_sum / self.count).tolist(),
            "per_mode_oracle_ADE_rate": (self.oracle_ade_count / self.count).tolist(),
            "per_mode_oracle_FDE_rate": (self.oracle_fde_count / self.count).tolist(),
        }
        if self.prob_count > 0:
            result["mean_component_probability"] = (
                self.prob_sum / self.prob_count
            ).tolist()
        return result


# -----------------------------------------------------------------------------
# Config / output
# -----------------------------------------------------------------------------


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


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value)
    return value


def iter_rows(summary: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    for metric, value in summary.items():
        yield {"metric": metric, "value": _csv_value(value)}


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
        self.use_cuda = (
            self.enabled
            and self.device.startswith("cuda")
            and torch.cuda.is_available()
        )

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
                "latency_batch_mean_ms": sum(self.batch_latencies_ms)
                / len(self.batch_latencies_ms),
                "latency_batch_p50_ms": percentile(self.batch_latencies_ms, 0.50),
                "latency_batch_p95_ms": percentile(self.batch_latencies_ms, 0.95),
                "latency_sample_mean_ms": sum(self.sample_latencies_ms)
                / len(self.sample_latencies_ms),
                "throughput_samples_per_s": self.profiled_samples
                / max(total_latency_s, 1e-12),
            }
        )
        if self.peak_allocated_mib:
            out.update(
                {
                    "peak_allocated_mean_mib": sum(self.peak_allocated_mib)
                    / len(self.peak_allocated_mib),
                    "peak_allocated_max_mib": max(self.peak_allocated_mib),
                    "forward_extra_allocated_mean_mib": sum(
                        self.forward_extra_allocated_mib
                    )
                    / len(self.forward_extra_allocated_mib),
                    "forward_extra_allocated_max_mib": max(
                        self.forward_extra_allocated_mib
                    ),
                }
            )
        return out


def add_derived_summary(summary: Dict[str, Any]) -> None:
    """Derived diagnostics that are meaningful only after dataset averaging."""
    pred_ade = summary.get("pred_diversityADE")
    prior_ade = summary.get("prior_diversityADE")
    pred_fde = summary.get("pred_diversityFDE")
    prior_fde = summary.get("prior_diversityFDE")

    if isinstance(pred_ade, (int, float)) and isinstance(prior_ade, (int, float)):
        summary["diversity_gain_pred_minus_prior_ADE"] = pred_ade - prior_ade
        summary["diversity_ratio_pred_over_prior_ADE"] = pred_ade / max(prior_ade, 1e-12)
    if isinstance(pred_fde, (int, float)) and isinstance(prior_fde, (int, float)):
        summary["diversity_gain_pred_minus_prior_FDE"] = pred_fde - prior_fde
        summary["diversity_ratio_pred_over_prior_FDE"] = pred_fde / max(prior_fde, 1e-12)

    # Backward-compatible aliases: exactly the same definition as the old eval.
    if "pred_diversityADE" in summary:
        summary["diversityADE"] = summary["pred_diversityADE"]
    if "pred_diversityFDE" in summary:
        summary["diversityFDE"] = summary["pred_diversityFDE"]
    if "pred_diversityMinADE" in summary:
        summary["diversityMinADE"] = summary["pred_diversityMinADE"]

@torch.no_grad()
def topk_gt_metrics(
    pred_all: torch.Tensor,
    gt_xycs: torch.Tensor,
    k: int = 6,
    rank_by: str = "ADE",
) -> Dict[str, torch.Tensor]:
    """
    Oracle / GT-ranked Top-K evaluation.

    For each scene:
      1. Compute every mode's distance to GT.
      2. Rank M modes by ADE or FDE.
      3. Keep the closest K modes.
      4. Compute accuracy + diversity only among these K modes.

    Args:
        pred_all:
            [B, M, T, 4], metric/world trajectories.
        gt_xycs:
            [B, T, 4].
        k:
            Number of GT-nearest modes to keep.
        rank_by:
            "ADE" or "FDE".

    Returns:
        batch-level [B] metrics.
    """
    pred_all = _as_modes(pred_all, "prediction_all")

    b, m, t_pred, d = pred_all.shape
    if m < k:
        raise ValueError(
            f"Cannot compute GT Top-{k}: only {m} modes available"
        )

    t = min(t_pred, gt_xycs.shape[-2])

    pred_xy = pred_all[:, :, :t, :2]
    gt_xy = gt_xycs[:, None, :t, :2]

    # ---------------------------------------------------------
    # Error of every original mode against GT
    # ---------------------------------------------------------
    point_l2 = torch.linalg.norm(
        pred_xy - gt_xy,
        dim=-1,
    )                                     # [B,M,T]

    ade_all = point_l2.mean(dim=-1)        # [B,M]
    fde_all = point_l2[:, :, -1]           # [B,M]

    rank_by = rank_by.upper()

    if rank_by == "ADE":
        rank_error = ade_all
    elif rank_by == "FDE":
        rank_error = fde_all
    else:
        raise ValueError(
            f"rank_by must be 'ADE' or 'FDE', got {rank_by!r}"
        )

    # ---------------------------------------------------------
    # Select K modes nearest to GT for EACH scene
    # ---------------------------------------------------------
    _, top_idx = torch.topk(
        rank_error,
        k=k,
        dim=1,
        largest=False,   # smallest error = closest to GT
        sorted=True,
    )                    # [B,K]

    # Gather trajectories
    gather_idx = top_idx[:, :, None, None].expand(
        -1, -1, pred_all.shape[2], pred_all.shape[3]
    )

    top_pred = torch.gather(
        pred_all,
        dim=1,
        index=gather_idx,
    )                    # [B,K,T,4]

    # Gather original ADE/FDE
    top_ade = torch.gather(
        ade_all,
        dim=1,
        index=top_idx,
    )                    # [B,K]

    top_fde = torch.gather(
        fde_all,
        dim=1,
        index=top_idx,
    )                    # [B,K]

    prefix = f"gt_top{k}_{rank_by.lower()}"

    result = {
        # ---------------------------------------------
        # accuracy among selected K
        # ---------------------------------------------
        f"{prefix}_minADE":
            top_ade.min(dim=1).values,

        f"{prefix}_minFDE":
            top_fde.min(dim=1).values,

        f"{prefix}_meanADE":
            top_ade.mean(dim=1),

        f"{prefix}_meanFDE":
            top_fde.mean(dim=1),

        # kth closest trajectory error
        f"{prefix}_worstADE":
            top_ade.max(dim=1).values,

        f"{prefix}_worstFDE":
            top_fde.max(dim=1).values,
    }

    # ---------------------------------------------------------
    # Pairwise geometric diversity inside GT-nearest Top-K
    # ---------------------------------------------------------
    result.update(
        pairwise_metrics(
            top_pred,
            prefix,
            probabilities=None,
        )
    )

    return result


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def sample_val14(db_root, map_root, count, seed):
    import nuplan
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    common = Path(nuplan.__file__).parent / "planning/script/config/common"
    scenario_filter = OmegaConf.load(REPO_ROOT / "hdp_nuplan/config/scenario_filter/val14.yaml")
    scenario_filter.log_names = OmegaConf.load(common / "splitter/nuplan.yaml").log_splits.val
    mapping = instantiate(OmegaConf.load(common / "scenario_builder/scenario_mapping/nuplan_scenario_mapping.yaml"))
    builder = NuPlanScenarioBuilder(str(db_root), str(map_root), "", None, "nuplan-maps-v1.0",
                                    scenario_mapping=mapping, verbose=False)
    eligible = sorted(builder.get_scenarios(instantiate(scenario_filter), Sequential()), key=lambda s: s.token)
    if len({s.token for s in eligible}) != len(eligible):
        raise ValueError("Duplicate scenario tokens in filtered val14 pool")
    if len(eligible) < count:
        raise ValueError(f"Requested {count} scenarios, only {len(eligible)} val14 tokens available in {db_root}")
    return random.Random(seed).sample(eligible, count), len(eligible)


@torch.inference_mode()
def evaluate_val14(args):
    import numpy as np
    from nuplan.planning.simulation.controller.log_playback import LogPlaybackController
    from nuplan.planning.simulation.observation.tracks_observation import TracksObservation
    from nuplan.planning.simulation.simulation import Simulation
    from nuplan.planning.simulation.simulation_setup import SimulationSetup
    from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import StepSimulationTimeController
    from hdp_nuplan.data_process.data_processor import DataProcessor
    from hdp_nuplan.data_process.ego_process import get_ego_future_array_from_scenario

    db_root = args.db_root
    if not db_root and os.getenv("NUPLAN_DATA_ROOT"):
        db_root = Path(os.environ["NUPLAN_DATA_ROOT"]) / "nuplan-v1.1/trainval"
    map_root = args.map_root or os.getenv("NUPLAN_MAPS_ROOT")
    if not db_root or not map_root:
        raise ValueError("Set --db-root and --map-root or the matching nuPlan environment variables")
    scenarios, pool_size = sample_val14(db_root, map_root, args.val14_scenarios, args.seed)
    cfg = build_config(args)
    processor = DataProcessor(cfg)
    model = Hyper_Drift_Planner(cfg).to(args.device).eval()
    source = load_planner_checkpoint(model, args.checkpoint, args.device, use_ema=not args.no_ema, strict=True)
    dt = processor.future_time_horizon / processor.num_future_poses
    rows = []
    gt_keys = [f"gt_top6_{rank}_diversity{metric}" for rank in ("ade", "fde") for metric in ("ADE", "FDE")]
    for scenario in tqdm(scenarios, desc="val14", unit="scenario") if tqdm is not None else scenarios:
        sim = Simulation(SimulationSetup(StepSimulationTimeController(scenario), TracksObservation(scenario),
                                         LogPlaybackController(scenario), scenario))
        initialization = sim.initialize()
        current = sim.get_planner_input()
        raw = processor.observation_adapter(current.history, current.traffic_light_data, initialization.map_api,
                                           initialization.route_roadblock_ids, args.device)
        # A token gets the same model draws even when sampled or executed in a different order.
        model_seed = (args.seed + int(scenario.token, 16)) % (2**63 - 1)
        torch.manual_seed(model_seed)
        _, outputs = model(cfg.observation_normalizer(raw))
        pred = outputs["prediction_all"][0].detach().cpu()
        if pred.shape[1] != cfg.future_len:
            raise ValueError(f"{scenario.token}: expected {cfg.future_len} poses, got {pred.shape[1]}")
        masks = candidate_checks(pred, current, initialization.map_api, dt)
        row = scene_metrics(pred, masks)
        row.update(token=scenario.token, log_name=scenario.log_name, scenario_type=scenario.scenario_type,
                   iteration=current.iteration.index, num_poses=pred.shape[1], dt_s=dt, model_seed=model_seed)
        for key, mask in masks.items():
            row[f"{key}_bits"] = "".join("1" if x else "0" for x in mask)
        if args.compare_gt_top6:
            row.update(dict.fromkeys(gt_keys))
            if len(pred) >= 6 and masks["valid_pose"].all():
                gt = get_ego_future_array_from_scenario(scenario, current.history.current_state[0],
                                                        cfg.future_len, cfg.future_len * dt)
                if len(gt) == cfg.future_len and np.isfinite(gt[:, :2]).all():
                    for rank in ("ADE", "FDE"):
                        metrics = topk_gt_metrics(pred[None], torch.as_tensor(gt)[None], rank_by=rank)
                        row.update({k: v.item() for k, v in metrics.items() if k in gt_keys})
        rows.append(row)

    summary = summarize_scenes(rows)
    summary.update(split="val14", available_val14_scenarios=pool_size, sampling="uniform_without_replacement",
                   iteration=0, seed=args.seed, num_poses=cfg.future_len, dt_s=dt, horizon_s=cfg.future_len * dt,
                   checkpoint=resolve_checkpoint(args.checkpoint), checkpoint_weights=source, args_json=args.args_json,
                   anchor_path=cfg.anchor_path, device=args.device, map_root=str(map_root), db_root=str(db_root),
                   max_lateral_speed_mps=MAX_LATERAL_SPEED_MPS, max_steer_rad=MAX_STEER_RAD,
                   scenario_tokens=[r["token"] for r in rows])
    if args.compare_gt_top6:
        complete = [r for r in rows if r[gt_keys[0]] is not None]
        summary["num_gt_top6_scenarios"] = len(complete)
        for key in gt_keys:
            summary[key] = sum(r[key] for r in complete) / len(complete) if complete else None
    if args.scene_csv:
        Path(args.scene_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.scene_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summary


def summarize_runner_report(path):
    import pandas as pd
    frame = pd.read_parquet(path)
    if frame.empty or not frame["succeeded"].all():
        raise ValueError("Expected a completed runner report with all sampled scenarios successful")
    if frame["planner_name"].nunique() != 1 or frame.duplicated(["log_name", "scenario_name"]).any():
        raise ValueError("Expected one planner and one row per distinct scenario")
    data = frame.filter(regex="^candidate_eval_").copy()
    data.columns = data.columns.str.removeprefix("candidate_eval_")
    if "num_candidates" not in data or data["num_candidates"].isna().any():
        raise ValueError("Enable planner.hyper_drift_planner.evaluate_candidates for every scenario")
    if data[["num_poses", "dt_s"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Runner report contains different candidate sampling horizons")
    summary = summarize_scenes(data.to_dict("records"))
    summary.update(iteration=0, num_poses=int(data["num_poses"].iloc[0]), dt_s=float(data["dt_s"].iloc[0]),
                   runner_report=str(path), scenario_tokens=frame["scenario_name"].tolist())
    return summary


def write_summary(summary, args):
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Open-loop trajectory accuracy + detailed multimodal diversity "
            "diagnostics for HDP-nuplan."
        )
    )
    parser.add_argument(
        "--args-json",
        default=(
            "/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/segmode25/2026-09-18-segmode25_noseg_nodrift/args.json"
        ),
        help="Training args.json used to build the model.",
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            "/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/segmode25/2026-09-18-segmode25_noseg_nodrift/model_epoch_80_trainloss_0.0054.pth"
        ),
        help="Planner checkpoint .pth or directory containing latest.pth.",
    )
    parser.add_argument(
        "--train-set",
        default="/home/syk/workspace/preprocess_mini",
        help="Directory of preprocessed .npz files.",
    )
    parser.add_argument(
        "--train-set-list",
        default="/home/syk/workspace/Planner/HDP-nuplan/preprocess_mini.json",
        help="JSON list of preprocessed .npz filenames.",
    )
    parser.add_argument("--anchor-path", help="Override the anchor bank in args.json.")
    parser.add_argument("--val14-scenarios", type=int, metavar="N",
                        help="Evaluate one initial decision per randomly sampled raw val14 scenario.")
    parser.add_argument("--db-root", help="Directory with raw nuPlan trainval log databases.")
    parser.add_argument("--map-root", help="nuPlan maps directory (default: NUPLAN_MAPS_ROOT).")
    parser.add_argument("--scene-csv", help="Write one auditable row per sampled val14 scenario.")
    parser.add_argument("--compare-gt-top6", action="store_true",
                        help="Also compute eval25's GT-ranked Top6 on the same val14 inputs.")
    parser.add_argument("--candidate-runner-report", metavar="PARQUET",
                        help="Summarize a native simulation run with candidate evaluation enabled.")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument(
        "--no-ema",
        action="store_true",
        help="Load raw planner weights instead of EMA weights.",
    )
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-csv", default=None)

    # Optional ablation overrides. Leave unset to use args.json.
    parser.add_argument("--future-len", type=int, default=None)
    parser.add_argument("--num-modes", type=int, default=None)
    parser.add_argument(
        "--prior-type",
        choices=["anchor_gaussian", "fixed_anchor", "learned_query", "random_z"],
        default=None,
    )
    parser.add_argument("--noise-std", type=float, default=None)
    parser.add_argument(
        "--is-seg-decoder",
        type=lambda x: str(x).lower() in ("1", "true", "yes"),
        default=None,
    )
    parser.add_argument("--action-len", type=int, default=None)
    parser.add_argument("--action-overlap", type=int, default=None)
    parser.add_argument("--assemble-method", default=None)

    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use CUDA autocast during model inference.",
    )
    parser.add_argument(
        "--profile-inference",
        action="store_true",
        help="Measure model-forward latency and GPU memory.",
    )
    parser.add_argument(
        "--profile-warmup-batches",
        type=int,
        default=5,
        help="Exclude the first N batches from profiling stats.",
    )
    parser.add_argument(
        "--empty-cache-every",
        type=int,
        default=0,
        help="Call torch.cuda.empty_cache() every N batches; 0 disables it.",
    )

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.candidate_runner_report:
        if args.val14_scenarios is not None:
            parser.error("Choose val14 sampling or a simulation runner report")
        write_summary(summarize_runner_report(args.candidate_runner_report), args)
        return
    if args.val14_scenarios is not None:
        if args.val14_scenarios < 1:
            parser.error("--val14-scenarios must be positive")
        write_summary(evaluate_val14(args), args)
        return
    if args.anchor_path is None:
        # Preserve the original NPZ evaluation default.
        args.anchor_path = "/home/syk/workspace/Planner/HDP-nuplan/hdp_nuplan/data_process/anchor_traj_20_2_astd.pt"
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
    load_planner_checkpoint(
        model,
        args.checkpoint,
        args.device,
        use_ema=not args.no_ema,
    )
    model.eval()

    acc: Dict[str, float] = {}
    count = 0
    per_mode = PerModeAccumulator()
    warned_no_prob = False
    warned_no_prior = False
    warned_no_mode = False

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
            with torch.cuda.amp.autocast(
                enabled=args.amp and args.device.startswith("cuda")
            ):
                _, outputs = model(inputs)
        profiler.stop(
            profile_state,
            batch_idx=batch_idx,
            batch_size=gt_xycs.shape[0],
        )

        pred_all = outputs.get("prediction_all")
        if pred_all is None:
            pred = outputs.get("prediction")
            if pred is None:
                raise KeyError(
                    "Model output has neither 'prediction_all' nor 'prediction'."
                )
            pred_all = pred[:, None]
        pred_all = _as_modes(pred_all, "prediction_all")

        m = pred_all.shape[1]
        probabilities = get_component_probabilities(outputs, expected_modes=m)
        if probabilities is None and m > 1 and not warned_no_prob:
            print(
                "[warn] component_probabilities/mode_logits unavailable or mode "
                "count mismatched; weighted diversity/probability diagnostics skipped."
            )
            warned_no_prob = True

        prior_all = outputs.get("prior_all")
        mode_all = outputs.get("mode_all")
        if prior_all is None and not warned_no_prior:
            print("[warn] outputs['prior_all'] unavailable; prior diversity skipped.")
            warned_no_prior = True
        if mode_all is None and not warned_no_mode:
            print("[warn] outputs['mode_all'] unavailable; anchor-mode diversity skipped.")
            warned_no_mode = True

        metrics, ade_all, fde_all = accuracy_metrics(pred_all, gt_xycs)

        # Prediction diversity. Prefix 'pred_' is retained, then aliased back to
        # legacy diversityADE/diversityFDE at finalization.
        metrics.update(pairwise_metrics(pred_all, "pred", probabilities))

        # Where diversity already exists before the decoder.
        metrics.update(pairwise_metrics(prior_all, "prior"))
        metrics.update(pairwise_metrics(mode_all, "mode"))

        # Does the high-diversity model merely assign tiny probability to distant modes?
        metrics.update(probability_metrics(probabilities))

        # ------------------------------------------------------------
        # Oracle Top-6:
        # select the 6 trajectories closest to GT according to ADE
        # ------------------------------------------------------------
        metrics.update(
            topk_gt_metrics(
                pred_all=pred_all,
                gt_xycs=gt_xycs,
                k=6,
                rank_by="ADE",
            )
        )

        metrics.update(
            topk_gt_metrics(
                pred_all=pred_all,
                gt_xycs=gt_xycs,
                k=6,
                rank_by="FDE",
            )
        )


        # How aggressively does the decoder move candidates away from their priors?
        metrics.update(refinement_metrics(pred_all, prior_all))

        # Preserve the original normalized residual diagnostics.
        metrics.update(residual_gap_metrics(outputs.get("pred_all"), gt_norm))

        batch_size = gt_xycs.shape[0]
        count_before = count
        count = update_sum(acc, count, metrics)
        if count - count_before != batch_size:
            raise RuntimeError("Metric accumulator batch-size mismatch")

        per_mode.update(ade_all, fde_all, probabilities)

        if tqdm is not None:
            progress.set_postfix(samples=count)

        del (
            inputs,
            gt_xycs,
            gt_norm,
            outputs,
            pred_all,
            prior_all,
            mode_all,
            probabilities,
            metrics,
            ade_all,
            fde_all,
        )
        if (
            args.empty_cache_every
            and args.device.startswith("cuda")
            and (batch_idx + 1) % args.empty_cache_every == 0
        ):
            torch.cuda.empty_cache()

    summary: Dict[str, Any] = finalize(acc, count)
    summary["num_samples"] = float(count)
    summary.update(per_mode.summary())
    summary.update(profiler.summary())
    add_derived_summary(summary)

    write_summary(summary, args)


if __name__ == "__main__":
    main()
