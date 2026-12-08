"""Pose reconstruction and scene-conditional multi-temperature drift field."""
import math
from typing import Dict, Tuple, Optional

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def pose_difference(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    difference = pred.float() - target.float()
    yaw = difference[..., 2:]
    return torch.cat((difference[..., :2], torch.atan2(yaw.sin(), yaw.cos())), dim=-1)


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


@torch.no_grad()
def _cover_assignment(pred, prior, positives, weights):
    """Reserve the closest generated mode for GT, then cover each remaining valid target once."""
    valid = weights > 0
    costs = pose_difference(pred[:, :, None], positives[:, None]).abs().mean((-2, -1))
    gt_idx = costs[:, :, 0].argmin(1)
    # SciPy solves small rectangular problems on CPU. Transfer the batch together.
    weighted = (costs * weights[:, None]).cpu().numpy()
    assignments = torch.full(pred.shape[:2], -1, dtype=torch.long)
    for b, (gt_mode, active) in enumerate(zip(gt_idx.tolist(), valid.cpu())):
        assignments[b, gt_mode] = 0
        supports = active.nonzero().flatten()[1:]
        if len(supports):
            modes = [m for m in range(pred.shape[1]) if m != gt_mode]
            if len(supports) > len(modes):
                raise ValueError("One-to-one coverage requires at least as many modes as valid positives")
            rows, cols = linear_sum_assignment(weighted[b][modes][:, supports.numpy()])
            assignments[b, [modes[r] for r in rows]] = supports[cols]
    assignments = assignments.to(pred.device)
    covered = assignments >= 0

    safe = valid.clone()
    safe[:, 0] = ~valid[:, 1:].any(1)
    distance = (prior[:, :, None, :, :2] - positives[:, None, :, :, :2]).norm(dim=-1).mean(-1)
    nearest = distance.masked_fill(~safe[:, None], torch.inf).argmin(-1)
    targets = torch.where(covered, assignments, nearest)
    cover_mass = weights.gather(1, targets) * covered
    weak_mass = (~covered).float() / (~covered).sum(1, keepdim=True).clamp_min(1)
    return targets, gt_idx, cover_mass, weak_mass


def matched_trajectory_loss(
    pred, positives, weights, *, prior=None, gt_idx=None, relaxed_wta_eps=.05, rec_weight=1.0,
    drift_weight=0.05, temperatures=(0.02, 0.05, 0.2),
):
    """Use CRZR coverage with the sampled prior, or fixed-anchor reconstruction for the baseline."""
    if (pred.ndim != 4 or pred.shape[-2:] != (8, 3) or positives.ndim != 4 or
            positives.shape[0] != pred.shape[0] or positives.shape[2:] != (8, 3) or
            min(*pred.shape, positives.shape[1]) < 1):
        raise ValueError('Expected physical poses [B,M/P,8,3]')
    batch, modes, steps, dims = pred.shape
    if weights.shape != positives.shape[:2]:
        raise ValueError('Positive weights must be [B,P]')
    if prior is None:
        if (gt_idx is None or gt_idx.shape != (batch,) or gt_idx.dtype != torch.long or
                gt_idx.device != pred.device or (gt_idx < 0).any() or (gt_idx >= modes).any()):
            raise ValueError('Baseline reconstruction needs one fixed-anchor index per scene')
    elif (gt_idx is not None or prior.shape != pred.shape or not torch.isfinite(prior).all()
          or not 0 <= relaxed_wta_eps <= 1):
        raise ValueError('Coverage needs paired finite prior poses and epsilon in [0,1]')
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
    if prior is not None:
        nearest, gt_idx, cover_mass, weak_mass = _cover_assignment(pred, prior.detach().float(), positives, weights)
        mass = (1 - relaxed_wta_eps) * cover_mass + relaxed_wta_eps * weak_mass
    else:
        costs = (pred.detach()[:, :, None, :, :2] - positives[:, None, :, :, :2]).norm(dim=-1).mean(-1)
        costs = costs.masked_fill(~valid[:, None], torch.inf)
        support_ade, nearest = costs.min(dim=-1)
        nearest[batch_idx, gt_idx] = 0
        eps = 0.1
        weak_budget = eps * (modes - 1) / modes
        # Only weak modes beyond 2 m from every valid support gain relative weight.
        priority = (support_ade / 2.0).clamp_min(1.0)
        priority[batch_idx, gt_idx] = 0.0
        mass = weak_budget * priority / priority.sum(dim=1, keepdim=True).clamp_min(1.0)
        mass[batch_idx, gt_idx] = 1.0 - weak_budget
    targets = positives.gather(1, nearest[..., None, None].expand(-1, -1, steps, dims))
    residual = pose_difference(pred, targets)
    errors = residual.abs().mean(dim=(-2, -1))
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
        if prior is not None:
            info.update(loss_rec_cover=(cover_mass * errors).sum(1).mean(),
                        loss_rec_unmatched=(weak_mass * errors).sum(1).mean())
        rec_gradient = residual.sign() * mass[..., None, None] * rec_weight / (steps * dims)
        rec_flat, field_flat = rec_gradient.flatten(1), field_gradient.flatten(1)
        rec_norm, field_norm = rec_flat.norm(dim=-1), field_flat.norm(dim=-1)
        ratio = field_norm / rec_norm.clamp_min(1e-12)
        cosine = F.cosine_similarity(rec_flat, field_flat, dim=-1)
        info.update(
            matched_positive_idx=nearest, matched_gt_rec=errors[batch_idx, gt_idx].mean(),
            all_mode_support_rec=errors.mean(), worst_mode_support_rec=errors.max(1).values.mean(),
            rec_refine_mode_fraction=(nearest > 0).float().mean(),
            rec_supervised_mode_fraction=((rec_weight * mass) > 0).float().mean(),
            matched_rec_output_grad_norm=rec_norm.mean(), output_grad_norm=field_norm.mean(),
            output_grad_rec_ratio=ratio.mean(), rec_grad_cosine=cosine.mean(),
            effective_weight=pred.new_tensor(drift_weight),
        )
    return loss_rec, loss_drift, info, gt_idx
