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
from typing import Dict
from scipy.optimize import linear_sum_assignment

import torch
import torch.nn.functional as F
from navsim.agents.drift.drift_features import BoundingBox2DIndex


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
    pred, positives, weights, *, gt_idx, rec_weight=1.0,
    drift_weight=0.05, temperatures=(0.02, 0.05, 0.2),
):
    """DD pose L1 with existing all-mode matching; drift only on full XY.

    Poses are physical [B,M,8,3] (x,y,heading). The fixed-anchor class is
    bound to human GT; other modes match valid supports by mean XY distance.
    No interpolated labels, heading field, hybrid loss or extra loss weight.
    """
    if (pred.ndim != 4 or pred.shape[-2:] != (8, 3) or positives.ndim != 4 or
            positives.shape[0] != pred.shape[0] or positives.shape[2:] != (8, 3) or
            min(*pred.shape, positives.shape[1]) < 1):
        raise ValueError('Expected physical poses [B,M/P,8,3]')
    batch, modes, steps, dims = pred.shape
    if weights.shape != positives.shape[:2]:
        raise ValueError('Positive weights must be [B,P]')
    if (gt_idx.shape != (batch,) or gt_idx.dtype != torch.long or
            gt_idx.device != pred.device or (gt_idx < 0).any() or (gt_idx >= modes).any()):
        raise ValueError('gt_idx must contain one fixed-anchor label per scene')
    for value in (rec_weight, drift_weight):
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError('Loss weights must be finite and non-negative')
    pred = pred.float()
    positives, weights = positives.detach().to(pred), weights.detach().to(pred)
    if not torch.isfinite(weights).all() or (weights < 0).any() or not (weights[:, 0] > 0).all():
        raise ValueError('Positive weights must be finite, non-negative and include GT')
    valid = weights > 0
    if not torch.isfinite(pred).all() or not torch.isfinite(positives[valid]).all():
        raise ValueError('Non-finite predicted or valid target poses')
    positives = positives.masked_fill(~valid[..., None, None], 0.)
    batch_idx = torch.arange(batch, device=pred.device)
    with torch.no_grad():
        costs = (pred.detach()[:, :, None, :, :2] - positives[:, None, :, :, :2]).norm(dim=-1).mean(-1)
        costs = costs.masked_fill(~valid[:, None], torch.inf)
        support_ade, nearest = costs.min(dim=-1)
        nearest[batch_idx, gt_idx] = 0
        targets = positives.gather(1, nearest[..., None, None].expand(-1, -1, steps, dims))
        eps = 0.1
        weak_budget = eps * (modes - 1) / modes
        # Only weak modes beyond 2 m from every valid support gain relative weight.
        priority = (support_ade / 2.0).clamp_min(1.0)
        priority[batch_idx, gt_idx] = 0.0
        mass = weak_budget * priority / priority.sum(dim=1, keepdim=True).clamp_min(1.0)
        mass[batch_idx, gt_idx] = 1.0 - weak_budget
    errors = (pred - targets).abs().mean(dim=(-2, -1))
    loss_rec = rec_weight * (errors * mass).sum(1).mean()
    gen = pred[..., :2].flatten(2)
    loss_drift = gen.sum() * 0.
    info = {}
    field_gradient = torch.zeros_like(pred)
    if drift_weight:
        target, scale, info = official_drift_target(
            gen, positives[..., :2].flatten(2), weight_pos=weights, R_list=temperatures)
        diff = (gen - target) / scale
        loss_drift = drift_weight * diff.square().mean()
        # Per-scene gradients (omit common 1/B) for comparison with pose L1.
        field_gradient[..., :2] = (2 * drift_weight * diff.detach() /
                                    (modes * steps * 2 * scale)).reshape(batch, modes, steps, 2)
        info.update(raw=diff.detach().square().mean(), scale_inputs=scale)
    else:
        info.update(raw=pred.new_zeros(()), scale_inputs=pred.new_zeros(()))
    with torch.no_grad():
        rec_gradient = (pred - targets).sign() * mass[..., None, None] * rec_weight / (steps * dims)
        rec_flat, field_flat = rec_gradient.flatten(1), field_gradient.flatten(1)
        rec_norm, field_norm = rec_flat.norm(dim=-1), field_flat.norm(dim=-1)
        ratio = field_norm / rec_norm.clamp_min(1e-12)
        cosine = F.cosine_similarity(rec_flat, field_flat, dim=-1)
        info.update(
            matched_positive_idx=nearest, matched_gt_rec=errors[batch_idx, gt_idx].mean(),
            all_mode_support_rec=errors.mean(), worst_mode_support_rec=errors.max(1).values.mean(),
            rec_refine_mode_fraction=(nearest > 0).float().mean(),
            rec_supervised_mode_fraction=pred.new_tensor(float(rec_weight > 0)),
            matched_rec_output_grad_norm=rec_norm.mean(), output_grad_norm=field_norm.mean(),
            output_grad_rec_ratio=ratio.mean(), rec_grad_cosine=cosine.mean(),
            effective_weight=pred.new_tensor(drift_weight),
        )
    return loss_rec, loss_drift, info, gt_idx


def transfuser_loss(
    targets: Dict[str, torch.Tensor], predictions: Dict[str, torch.Tensor], config
):
    """
    Helper function calculating complete loss of Transfuser
    :param targets: dictionary of name tensor pairings
    :param predictions: dictionary of name tensor pairings
    :param config: global Transfuser config
    :return: combined loss value
    """
    # import ipdb; ipdb.set_trace()
    if "trajectory_loss" in predictions:
        trajectory_loss = predictions["trajectory_loss"]
    else:
        trajectory_loss = F.l1_loss(predictions["trajectory"], targets["trajectory"])
    agent_class_loss, agent_box_loss = _agent_loss(targets, predictions, config)
    bev_semantic_loss = F.cross_entropy(
        predictions["bev_semantic_map"], targets["bev_semantic_map"].long()
    )
    if 'diffusion_loss' in predictions:
        diffusion_loss = predictions['diffusion_loss']
    else:
        diffusion_loss = 0
    loss = (
        config.trajectory_weight * trajectory_loss
        + config.diff_loss_weight * diffusion_loss
        + config.agent_class_weight * agent_class_loss
        + config.agent_box_weight * agent_box_loss
        + config.bev_semantic_weight * bev_semantic_loss
    )
    loss_dict = {
        'loss': loss,
        'trajectory_loss': config.trajectory_weight*trajectory_loss,
        'diffusion_loss': config.diff_loss_weight*diffusion_loss,
        'agent_class_loss': config.agent_class_weight*agent_class_loss,
        'agent_box_loss': config.agent_box_weight*agent_box_loss,
        'bev_semantic_loss': config.bev_semantic_weight*bev_semantic_loss
    }
    if "trajectory_loss_dict" in predictions:
        trajectory_loss_dict = predictions["trajectory_loss_dict"]
        loss_dict.update(trajectory_loss_dict)
    # import ipdb; ipdb.set_trace()
    return loss_dict


def _agent_loss(
    targets: Dict[str, torch.Tensor], predictions: Dict[str, torch.Tensor], config):
    """
    Hungarian matching loss for agent detection
    :param targets: dictionary of name tensor pairings
    :param predictions: dictionary of name tensor pairings
    :param config: global Transfuser config
    :return: detection loss
    """

    gt_states, gt_valid = targets["agent_states"], targets["agent_labels"]
    pred_states, pred_logits = predictions["agent_states"], predictions["agent_labels"]

    if config.latent:
        rad_to_ego = torch.arctan2(
            gt_states[..., BoundingBox2DIndex.Y],
            gt_states[..., BoundingBox2DIndex.X],
        )

        in_latent_rad_thresh = torch.logical_and(
            -config.latent_rad_thresh <= rad_to_ego,
            rad_to_ego <= config.latent_rad_thresh,
        )
        gt_valid = torch.logical_and(in_latent_rad_thresh, gt_valid)

    # save constants
    batch_dim, num_instances = pred_states.shape[:2]
    num_gt_instances = gt_valid.sum()
    num_gt_instances = num_gt_instances if num_gt_instances > 0 else num_gt_instances + 1

    ce_cost = _get_ce_cost(gt_valid, pred_logits)
    l1_cost = _get_l1_cost(gt_states, pred_states, gt_valid)

    cost = config.agent_class_weight * ce_cost + config.agent_box_weight * l1_cost
    cost = cost.cpu()

    indices = [linear_sum_assignment(c) for i, c in enumerate(cost)]
    matching = [
        (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
        for i, j in indices
    ]
    idx = _get_src_permutation_idx(matching)

    pred_states_idx = pred_states[idx]
    gt_states_idx = torch.cat([t[i] for t, (_, i) in zip(gt_states, indices)], dim=0)

    pred_valid_idx = pred_logits[idx]
    gt_valid_idx = torch.cat([t[i] for t, (_, i) in zip(gt_valid, indices)], dim=0).float()

    l1_loss = F.l1_loss(pred_states_idx, gt_states_idx, reduction="none")
    l1_loss = l1_loss.sum(-1) * gt_valid_idx
    l1_loss = l1_loss.view(batch_dim, -1).sum() / num_gt_instances

    ce_loss = F.binary_cross_entropy_with_logits(pred_valid_idx, gt_valid_idx, reduction="none")
    ce_loss = ce_loss.view(batch_dim, -1).mean()

    return ce_loss, l1_loss


@torch.no_grad()
def _get_ce_cost(gt_valid: torch.Tensor, pred_logits: torch.Tensor) -> torch.Tensor:
    """
    Function to calculate cross-entropy cost for cost matrix.
    :param gt_valid: tensor of binary ground-truth labels
    :param pred_logits: tensor of predicted logits of neural net
    :return: bce cost matrix as tensor
    """

    # NOTE: numerically stable BCE with logits
    # https://github.com/pytorch/pytorch/blob/c64e006fc399d528bb812ae589789d0365f3daf4/aten/src/ATen/native/Loss.cpp#L214
    gt_valid_expanded = gt_valid[:, :, None].detach().float()  # (b, n, 1)
    pred_logits_expanded = pred_logits[:, None, :].detach()  # (b, 1, n)

    max_val = torch.relu(-pred_logits_expanded)
    helper_term = max_val + torch.log(
        torch.exp(-max_val) + torch.exp(-pred_logits_expanded - max_val)
    )
    ce_cost = (1 - gt_valid_expanded) * pred_logits_expanded + helper_term  # (b, n, n)
    ce_cost = ce_cost.permute(0, 2, 1)

    return ce_cost


@torch.no_grad()
def _get_l1_cost(
    gt_states: torch.Tensor, pred_states: torch.Tensor, gt_valid: torch.Tensor
) -> torch.Tensor:
    """
    Function to calculate L1 cost for cost matrix.
    :param gt_states: tensor of ground-truth bounding boxes
    :param pred_states: tensor of predicted bounding boxes
    :param gt_valid: mask of binary ground-truth labels
    :return: l1 cost matrix as tensor
    """

    gt_states_expanded = gt_states[:, :, None, :2].detach()  # (b, n, 1, 2)
    pred_states_expanded = pred_states[:, None, :, :2].detach()  # (b, 1, n, 2)
    l1_cost = gt_valid[..., None].float() * (gt_states_expanded - pred_states_expanded).abs().sum(
        dim=-1
    )
    l1_cost = l1_cost.permute(0, 2, 1)
    return l1_cost


def _get_src_permutation_idx(indices):
    """
    Helper function to align indices after matching
    :param indices: matched indices
    :return: permuted indices
    """
    # permute predictions following indices
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for (src, _) in indices])
    return batch_idx, src_idx
