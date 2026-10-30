"""Drift objectives and trajectory representation helpers.

Conditional, probability-weighted mean-shift fields on complete trajectories.
The historical ``official_drift_target`` API is retained for callers; positive
and negative means are now normalized separately, without reconstruction gates.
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
    """Build a frozen multi-temperature, weighted mean-shift target.

    Args:
        gen: ``[B, C_g, S]`` generated trajectories in a shared coordinate space.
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
        positive_mass = weight_pos.sum(dim=1, keepdim=True)
        if not torch.isfinite(positive_mass).all() or (positive_mass <= 0).any():
            raise ValueError("Each scene requires finite positive probability mass")
        weight_pos = weight_pos / positive_mass
        targets = torch.cat([old_gen, fixed_pos], dim=1)
        target_weights = torch.cat([torch.ones((B, C_g), device=gen.device), weight_pos], dim=1)
        info: Dict[str, torch.Tensor] = {}

        dist = _official_cdist(old_gen, targets)
        scale = (dist * target_weights[:, None]).sum() / (target_weights.sum() * C_g)
        info["scale"] = scale

        scale_inputs = torch.clamp(scale / math.sqrt(float(S)), min=1e-3)
        info["scale_inputs"] = scale_inputs
        old_gen_scaled = old_gen / scale_inputs
        # Center only for numerical accuracy; the field is translation invariant.
        origin = old_gen.mean(dim=1, keepdim=True)
        gen_centered = (old_gen - origin) / scale_inputs
        pos_centered = (fixed_pos - origin) / scale_inputs
        dist_normed = dist / torch.clamp(scale, min=1e-3)

        self_mask = torch.eye(C_g, device=gen.device, dtype=torch.bool)[None]
        log_weights = weight_pos.log().masked_fill(~positive_mask, -torch.inf)
        force_across_R = torch.zeros_like(old_gen_scaled)
        for R in R_list:
            pos_logits = -dist_normed[:, :, C_g:] / float(R) + log_weights[:, None]
            neg_logits = (-dist_normed[:, :, :C_g] / float(R)).masked_fill(self_mask, -torch.inf)
            # Log-domain normalization keeps attraction active even when all
            # positives are far away. Splitting a positive's mass is invariant.
            aff_pos = F.softmax(pos_logits, dim=-1)
            aff_neg = F.softmax(neg_logits, dim=-1)
            total_force_R = torch.bmm(aff_pos, pos_centered) - torch.bmm(aff_neg, gen_centered)

            f_norm_val = (total_force_R**2).mean()
            info[f"loss_{R}"] = f_norm_val

            normalized_force = total_force_R / torch.sqrt(torch.clamp(f_norm_val, min=1e-8))
            force_across_R = force_across_R + normalized_force
            info[f"normalized_force_rms_{R}"] = normalized_force.square().mean().sqrt()
            per_mode_rms = normalized_force.square().mean(dim=-1).sqrt()
            info[f"mode_force_rms_median_{R}"] = per_mode_rms.median()
            info[f"mode_force_weak_fraction_{R}"] = (per_mode_rms < 1e-3).float().mean()

        # A distribution diagnostic, not the normalized drift regression loss.
        positive_dist = _official_cdist(fixed_pos, fixed_pos)
        cross = (dist[:, :, C_g:] * weight_pos[:, None]).sum(-1).mean()
        within_positive = (positive_dist * weight_pos[:, :, None] * weight_pos[:, None, :]).sum((1, 2)).mean()
        info["feature_energy_distance"] = (2 * cross - dist[:, :, :C_g].mean() - within_positive).clamp_min(0)
        target = old_gen + force_across_R * scale_inputs
        if not torch.isfinite(target).all():
            raise ValueError("Non-finite drifting target; inspect trajectory magnitude and normalization")

    info = {
        k: (v.mean() if isinstance(v, torch.Tensor) else torch.tensor(float(v), device=gen.device)) for k, v in info.items()
    }
    return target.detach(), scale_inputs.detach(), info


def drift_features_to_trajectory(
    features: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
) -> torch.Tensor:
    """Normalized increments -> complete ego-frame XY/cos/sin, with full gradients."""
    if features.ndim < 2 or features.shape[-1] != 4:
        raise ValueError("Expected normalized trajectory features [..., T, 4]")
    increments = features.float() * std.to(features.device).float() + mean.to(features.device).float()
    return torch.cat([increments[..., :2].cumsum(dim=-2), increments[..., 2:]], dim=-1)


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

def matched_trajectory_loss(
    pred, positives, weights, rec_metric, *, rec_weight=1.0,
    drift_weight=0.05, temperatures=(0.02, 0.05, 0.2),
    gt_idx=None, state_mean=None, state_std=None,
):
    """Return rec, drift, diagnostics and GT winner indices [B].

    rec_metric is mean L1 over time and the four normalized increment features.
    The decoder supplies the fixed-anchor Select label as gt_idx. The optional
    nearest-prediction fallback only supports standalone loss callers. Other
    modes target their closest valid support; assignments are detached.
    A .1 weak-rec budget covers all modes. With the decoder's normalizer, drift
    uses complete physical ego-frame XY/cos/sin, not increments or segments.
    """
    if pred.ndim != 4 or positives.ndim != 4 or pred.shape[0] != positives.shape[0] or pred.shape[2:] != positives.shape[2:]:
        raise ValueError('pred/positives must be [B,M/P,T,D] with shared B,T,D')
    if min(*pred.shape, positives.shape[1]) < 1:
        raise ValueError('batch, modes, positives, time and features must be non-empty')
    if weights.shape != positives.shape[:2]:
        raise ValueError('positive weights must be [B,P]')
    for name, value in [('rec_weight', rec_weight), ('drift_weight', drift_weight)]:
        if not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f'{name} must be finite and non-negative')
    pred = pred.float()
    positives = positives.detach().to(pred)
    weights = weights.detach().to(pred)
    if not torch.isfinite(weights).all() or (weights < 0).any() or not (weights[:, 0] > 0).all():
        raise ValueError('weights must be finite, non-negative, with positive GT mass')
    valid = weights > 0
    if not torch.isfinite(pred).all() or not torch.isfinite(positives[valid]).all():
        raise ValueError('predictions and valid positives must be finite')
    positives = positives.masked_fill(~valid[..., None, None], 0.)
    batch, modes, steps, dims = pred.shape
    size = steps * dims
    if (state_mean is None) != (state_std is None):
        raise ValueError('Provide both state_mean and state_std for trajectory-space drift')
    if state_std is not None:
        if (dims != 4 or state_mean.shape != (4,) or state_std.shape != (4,) or
                not torch.isfinite(state_mean).all() or not torch.isfinite(state_std).all() or
                (state_std <= 0).any()):
            raise ValueError('Trajectory normalizer must contain four finite values and positive std')
    if gt_idx is not None and (gt_idx.shape != (batch,) or gt_idx.dtype != torch.long or
                              gt_idx.device != pred.device or (gt_idx < 0).any() or (gt_idx >= modes).any()):
        raise ValueError('gt_idx must contain one valid anchor label per scene')
    batch_idx = torch.arange(batch, device=pred.device)
    eps = 0.1  # inherited relaxed-rec budget; no new tunable parameter
    with torch.no_grad():
        costs = torch.stack([
            rec_metric(pred.detach(), target[:, None].expand_as(pred))
            for target in positives.unbind(1)
        ], dim=-1).masked_fill(~valid[:, None], torch.inf)
        oracle_idx = costs[:, :, 0].argmin(1)
        gt_idx = oracle_idx if gt_idx is None else gt_idx.detach()
        nearest = costs.argmin(-1)
        nearest[batch_idx, gt_idx] = 0  # Select's labelled mode must regress to GT.
        targets = positives.gather(1, nearest[..., None, None].expand(-1, -1, steps, dims))
        mass = pred.new_full((batch, modes), eps / modes)
        mass[batch_idx, gt_idx] += 1. - eps

    errors = rec_metric(pred, targets)
    loss_rec = (errors * mass).sum(1).mean() * rec_weight
    with torch.no_grad():
        rec_grad = ((pred.detach() - targets).sign() * mass[..., None, None]
                    * (rec_weight / size)).flatten(2)
        rec_norm = rec_grad.flatten(1).norm(dim=1)
        gt_rec = errors[batch_idx, gt_idx]
        info = {
            'matched_positive_idx': nearest,
            'matched_gt_rec': gt_rec.mean(),
            'matched_gt_oracle_gap': (gt_rec - costs[:, :, 0].min(1).values).mean(),
            'matched_gt_nonoracle_fraction': (gt_idx != oracle_idx).float().mean(),
            'rec_gt_contribution': (1. - eps) * rec_weight * gt_rec.mean(),
            'rec_support_contribution': eps * rec_weight * errors.mean(),
            'all_mode_support_rec': errors.mean(),
            'worst_mode_support_rec': errors.max(1).values.mean(),
            'rec_refine_mode_fraction': (nearest > 0).float().mean(),
            'rec_supervised_mode_fraction': (mass > 0).float().mean() * (rec_weight > 0),
            'matched_rec_output_grad_norm': rec_norm.mean(),
        }
    zeros = ('raw', 'projected_raw', 'effective_weight', 'output_grad_norm',
             'output_grad_rec_ratio', 'rec_grad_cosine_before', 'rec_grad_cosine',
             'gt_rec_grad_cosine_before', 'gt_rec_grad_cosine',
             'projection_fraction', 'retained_grad_norm_ratio', 'scale_inputs')
    info.update({key: pred.new_zeros(()) for key in zeros})
    loss_drift = pred.flatten()[0] * 0.
    if drift_weight == 0:
        return loss_rec, loss_drift, info, gt_idx

    field_pred, field_pos = pred, positives
    if state_std is not None:
        field_pred = drift_features_to_trajectory(pred, state_mean, state_std)
        field_pos = drift_features_to_trajectory(positives, state_mean, state_std)
    gen = field_pred.flatten(2)
    target, scale, drift_info = official_drift_target(
        gen=gen, fixed_pos=field_pos.flatten(2), weight_pos=weights,
        R_list=temperatures,
    )
    diff = (gen - target) / scale
    loss_drift = diff.square().mean() * drift_weight

    with torch.no_grad():
        def cosine(a, b):
            denominator = a.norm(dim=-1) * b.norm(dim=-1)
            return (a * b).sum(-1) / torch.where(denominator > 0, denominator, torch.ones_like(denominator))

        factor = 2 * drift_weight / (modes * size * scale)
        gradient = (diff.detach() * factor).reshape_as(pred)
        if state_std is not None:
            # Adjoint of the full cumulative integral, in decoder increment
            # coordinates, so drift/rec gradient diagnostics remain comparable.
            xy_grad = gradient[..., :2].flip(-2).cumsum(-2).flip(-2)
            gradient = torch.cat([xy_grad, gradient[..., 2:]], -1) * state_std.to(pred)
        gradient = gradient.flatten(2)
        grad_norm = gradient.flatten(1).norm(dim=1)
        ratio = grad_norm / torch.where(rec_norm > 0, rec_norm, torch.ones_like(rec_norm))
        info.update(drift_info)
        info.update({
            'raw': diff.detach().square().mean(),
            'projected_raw': diff.detach().square().mean(),  # Legacy log name; no projection.
            'effective_weight': pred.new_tensor(drift_weight),
            'output_grad_norm': grad_norm.mean(),
            'output_grad_rec_ratio': (ratio * (rec_norm > 0)).sum() / (rec_norm > 0).sum().clamp_min(1),
            'rec_grad_cosine_before': cosine(gradient.flatten(1), rec_grad.flatten(1)).mean(),
            'rec_grad_cosine': cosine(gradient.flatten(1), rec_grad.flatten(1)).mean(),
            'gt_rec_grad_cosine_before': cosine(gradient[batch_idx, gt_idx], rec_grad[batch_idx, gt_idx]).mean(),
            'gt_rec_grad_cosine': cosine(gradient[batch_idx, gt_idx], rec_grad[batch_idx, gt_idx]).mean(),
            'projection_fraction': pred.new_zeros(()),
            'retained_grad_norm_ratio': pred.new_ones(()),
            'scale_inputs': scale,
        })
    return loss_rec, loss_drift, info, gt_idx
