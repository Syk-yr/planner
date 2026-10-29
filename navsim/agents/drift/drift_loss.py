"""Drift objectives and trajectory representation helpers.

Ported from ``hdp_nuplan/model/drift_utils/drift.py``.  Only the official
multi-temperature drifting loss is kept: the per-sample ``compute_drift``
variant and feature-space drifting are excluded. Matched reconstruction and
conflict projection live in drift_matched_loss.py.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def _official_cdist(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Pairwise L2 distance ``[B, N, D] x [B, M, D] -> [B, N, M]``."""
    # Direct differences avoid cancellation in ||x||^2 + ||y||^2 - 2<x,y>.
    # In particular, adding masked padding must not change self-distances.
    return torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist").clamp_min(math.sqrt(eps))


def official_drift_target(
    gen: torch.Tensor,
    fixed_pos: torch.Tensor,
    R_list: Tuple[float, ...] = (0.02, 0.05, 0.2),
    positive_mask: Optional[torch.Tensor] = None,
    weight_pos: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Build the frozen official drifting target.

    Args:
        gen: ``[B, C_g, S]`` generated (normalized) trajectories.
        fixed_pos: ``[B, C_p, S]`` positive trajectories (GT and valid refine).
        R_list: temperatures of the multi-scale drift field.

    Returns:
        target ``[B, C_g, S]``, ``scale_inputs`` scalar, diagnostic dict.
    """
    assert gen.dim() == 3, f"gen must be [B, C_g, S], got {tuple(gen.shape)}"
    assert fixed_pos.dim() == 3, f"fixed_pos must be [B, C_p, S], got {tuple(fixed_pos.shape)}"
    B, C_g, S = gen.shape
    C_p = fixed_pos.shape[1]
    assert fixed_pos.shape[0] == B and fixed_pos.shape[2] == S, "gen and fixed_pos shapes disagree"
    if C_p < 1:
        raise ValueError("At least one GT positive is required")
    if not R_list or any(float(r) <= 0 or not math.isfinite(float(r)) for r in R_list):
        raise ValueError("R_list must contain finite positive temperatures")

    if C_g < 2:
        raise ValueError("Drifting requires at least two generated samples for repulsion")
    if positive_mask is None:
        positive_mask = torch.ones((B, C_p), device=gen.device, dtype=torch.bool)
    if positive_mask.shape != (B, C_p):
        raise ValueError("positive_mask must have shape [B, C_p]")
    positive_mask = positive_mask.to(device=gen.device, dtype=torch.bool)
    if weight_pos is None:
        weight_pos = positive_mask.float()
    else:
        if weight_pos.shape != (B, C_p):
            raise ValueError("weight_pos must have shape [B, C_p]")
        weight_pos = weight_pos.detach().to(device=gen.device, dtype=torch.float32)
        if not torch.isfinite(weight_pos).all() or (weight_pos < 0).any():
            raise ValueError("Positive weights must be finite and non-negative")
        weight_pos = weight_pos.masked_fill(~positive_mask, 0.0)
        positive_mask = positive_mask & (weight_pos > 0)
    if not positive_mask.any(dim=1).all():
        raise ValueError("Every scene needs at least one valid positive")
    if not torch.isfinite(gen).all() or not torch.isfinite(fixed_pos[positive_mask]).all():
        raise ValueError("Non-finite generated or positive trajectories in drifting loss")

    # float() alone does not protect einsum from the trainer's autocast.
    with torch.no_grad(), torch.autocast(device_type=gen.device.type, enabled=False):
        old_gen = gen.detach().float()
        fixed_pos = fixed_pos.detach().float().masked_fill(~positive_mask[..., None], 0.0)
        targets = torch.cat([old_gen, fixed_pos], dim=1)
        target_mask = torch.cat([torch.ones((B, C_g), device=gen.device, dtype=torch.bool), positive_mask], dim=1)
        target_weights = torch.cat([torch.ones((B, C_g), device=gen.device), weight_pos], dim=1)
        info: Dict[str, torch.Tensor] = {}

        dist = _official_cdist(old_gen, targets)
        scale = (dist * target_weights[:, None]).sum() / (target_weights.sum() * C_g)
        info["scale"] = scale

        scale_inputs = torch.clamp(scale / math.sqrt(float(S)), min=1e-3)
        info["scale_inputs"] = scale_inputs
        old_gen_scaled = old_gen / scale_inputs
        targets_scaled = targets / scale_inputs
        dist_normed = dist / torch.clamp(scale, min=1e-3)

        # Mask self-connections inside the generated block.
        block_mask = F.pad(torch.eye(C_g, device=gen.device, dtype=torch.float32), (0, C_p)).unsqueeze(0)
        dist_normed = dist_normed + block_mask * 100.0

        force_across_R = torch.zeros_like(old_gen_scaled)
        split_idx = C_g
        for R in R_list:
            logits = -dist_normed / float(R)
            row_logits = logits.masked_fill(~target_mask[:, None], -torch.inf)
            # Column softmax remains finite for padding, which is then removed.
            affinity = torch.exp(0.5 * (F.log_softmax(row_logits, dim=-1) + F.log_softmax(logits, dim=-2)))
            affinity = affinity.masked_fill(block_mask.bool() | ~target_mask[:, None], 0.0)
            affinity = affinity * target_weights[:, None]

            aff_neg = affinity[:, :, :split_idx]
            aff_pos = affinity[:, :, split_idx:]

            sum_pos = aff_pos.sum(dim=-1, keepdim=True)
            r_coeff_neg = -aff_neg * sum_pos
            sum_neg = aff_neg.sum(dim=-1, keepdim=True)
            r_coeff_pos = aff_pos * sum_neg
            R_coeff = torch.cat([r_coeff_neg, r_coeff_pos], dim=2)

            total_force_R = torch.einsum("biy,byx->bix", R_coeff, targets_scaled)
            total_force_R = total_force_R - R_coeff.sum(dim=-1).unsqueeze(-1) * old_gen_scaled

            f_norm_val = (total_force_R**2).mean()
            info[f"loss_{R}"] = f_norm_val

            normalized_force = total_force_R / torch.sqrt(torch.clamp(f_norm_val, min=5e-5))
            force_across_R = force_across_R + normalized_force
            info[f"normalized_force_rms_{R}"] = normalized_force.square().mean().sqrt()

        target = (old_gen_scaled + force_across_R) * scale_inputs
        if not torch.isfinite(target).all():
            raise ValueError("Non-finite drifting target; inspect trajectory magnitude and normalization")

    info = {
        k: (v.mean() if isinstance(v, torch.Tensor) else torch.tensor(float(v), device=gen.device)) for k, v in info.items()
    }
    return target.detach(), scale_inputs.detach(), info


def detached_integral(u: torch.Tensor, detach_window_size: int = 10) -> torch.Tensor:
    """HDP integral: cumulative positions, gradients over the last W increments."""
    if u.ndim < 2:
        raise ValueError("increments must have time and coordinate dimensions")
    if isinstance(detach_window_size, bool) or int(detach_window_size) != detach_window_size or detach_window_size < 1:
        raise ValueError("detach_window_size must be a positive integer")
    window = int(detach_window_size)
    cumulative = torch.cumsum(u, dim=-2)
    if window >= u.shape[-2]:
        return cumulative
    past = torch.cat([torch.zeros_like(cumulative[..., :window, :]), cumulative[..., :-window, :]], dim=-2)
    return cumulative - past + past.detach()


def ego_planning_hybrid_loss(
    prediction_norm: torch.Tensor, target_poses: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
    *, gt_idx: torch.Tensor, gt_weight: float = 0.5,
) -> torch.Tensor:
    """Integrated XY supervision for every mode, with extra GT-winner mass.

    Predictions are [B,M,T,4]; targets are the reconstruction-matched absolute
    poses [B,M,T,3]. The GT winner must target GT; other modes target their
    nearest valid GT/refine, using the same frozen whole-trajectory assignment.
    Average squared XY distance over time, then mix gt_weight * winner with
    (1 - gt_weight) * all-mode mean. At M=20 and gt_weight=.5, the winner has
    mass .525 and each other mode .025. Total mode mass stays one.
    FP32 positions cover the full horizon; gradients retain the 10-step window.
    """
    if (prediction_norm.ndim != 4 or prediction_norm.shape[-1] != 4 or
            min(prediction_norm.shape) < 1 or
            target_poses.shape != (*prediction_norm.shape[:-1], 3)):
        raise ValueError("Hybrid prediction/targets must be [B,M,T,4/3] with shared B,M,T")
    batch, modes = prediction_norm.shape[:2]
    if (gt_idx.shape != (batch,) or gt_idx.dtype != torch.long or
            gt_idx.device != prediction_norm.device or
            (gt_idx < 0).any() or (gt_idx >= modes).any()):
        raise ValueError("Hybrid GT winner indices must be valid int64 [B] on the prediction device")
    if not math.isfinite(gt_weight) or not 0 <= gt_weight <= 1:
        raise ValueError("Hybrid gt_weight must be finite and in [0,1]")
    with torch.autocast(device_type=prediction_norm.device.type, enabled=False):
        increments = prediction_norm.float() * std.float() + mean.float()
        positions = detached_integral(increments[..., :2], detach_window_size=10)
        errors = (positions - target_poses[..., :2].detach().float()).square().sum(dim=-1).mean(dim=-1)
        winner = errors.gather(1, gt_idx[:, None]).mean()
        return gt_weight * winner + (1 - gt_weight) * errors.mean()


def trajectory_to_drift_features(
    poses: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """``(x, y, heading)`` poses -> normalized Drift increments.

    The Drift state is ``(dx, dy, cos, sin)`` where ``dx/dy`` are per-step
    displacements in the ego frame.  This mirrors ``StateNormalizer`` in HDP.
    """
    if poses.shape[-1] != 3:
        raise ValueError(f"Expected poses [..., T, 3], got {tuple(poses.shape)}")
    xy = poses[..., :2]
    increments = torch.cat([xy[..., :1, :], xy[..., 1:, :] - xy[..., :-1, :]], dim=-2)
    yaw = poses[..., 2]
    features = torch.cat([increments, yaw.cos().unsqueeze(-1), yaw.sin().unsqueeze(-1)], dim=-1)
    return (features - mean) / std
