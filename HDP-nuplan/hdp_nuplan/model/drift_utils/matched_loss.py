"""Matched L1 supervision with drift corrections only where objectives conflict.

Every mode remains in the drifting field. Projection acts on output gradients,
not shared parameter gradients, so planning quality must still be evaluated.
"""
import math
import numpy as np
import torch

from .drift import official_drift_target


def match_positives(costs, weights, gt_priority=True):
    """Each valid label gets a distinct mode; padded labels consume no modes."""
    from scipy.optimize import linear_sum_assignment

    batch, modes, positives = costs.shape
    cost_cpu = costs.detach().float().cpu().numpy()
    weight_cpu = weights.detach().float().cpu().numpy()
    matched = np.zeros((batch, positives), dtype=np.int64)
    for b in range(batch):
        active = np.flatnonzero(weight_cpu[b] > 0)
        if not len(active) or active[0] != 0:
            raise ValueError("GT must have positive weight")
        if len(active) > modes:
            raise ValueError("Matched loss requires at least one mode per valid positive")
        if gt_priority:
            gt_mode = int(cost_cpu[b, :, 0].argmin())
            matched[b, 0] = gt_mode
            active = active[active != 0]
            available = np.flatnonzero(np.arange(modes) != gt_mode)
        else:
            available = np.arange(modes)
        if len(active):
            matrix = cost_cpu[b][np.ix_(available, active)].T * weight_cpu[b, active, None]
            rows, cols = linear_sum_assignment(matrix)
            matched[b, active[rows]] = available[cols]
    return torch.as_tensor(matched, device=costs.device)


@torch.no_grad()
def project_drift_conflicts(residual, rec_gradient, exact_coordinates):
    """Nearest residual with no local L1 conflict, independently per mode.

    At a supervised L1 kink, first keep the already-exact coordinate fixed.
    Elsewhere project onto <residual, rec_gradient> >= 0. Unsupervised modes
    have zero rec_gradient and no exact-coordinate mask, and are unchanged.
    All tensors have shape [B,M,S]. This is a frozen target correction.
    """
    restricted = residual.masked_fill(exact_coordinates, 0.0)
    dot = (restricted * rec_gradient).sum(-1, keepdim=True)
    norm_sq = rec_gradient.square().sum(-1, keepdim=True)
    denominator = torch.where(norm_sq > 0, norm_sq, torch.ones_like(norm_sq))
    return restricted - dot.clamp_max(0) / denominator * rec_gradient


def matched_trajectory_loss(
    pred, positives, weights, rec_metric, *, rec_weight=1.0,
    drift_weight=0.05, temperatures=(0.02, 0.05, 0.2), gt_priority=True,
    xy_normalizer=None,
):
    """Return rec, drift, scalar diagnostics, and the [B,P] positive-to-mode assignment.

    With xy_normalizer, estimate and fit the field on cumulative metric XY.
    Matching and conflict projection use the original normalized output coordinates.
    rec_metric must be this planner's mean L1 on these coordinates.
    No epoch schedule or gradient-ratio threshold is used. Drift's existing
    coefficient remains explicit because direction and strength are distinct.
    """
    if pred.ndim != 4 or positives.ndim != 4 or pred.shape[0] != positives.shape[0] or pred.shape[2:] != positives.shape[2:]:
        raise ValueError("pred/positives must be [B,M/P,T,D] with shared B,T,D")
    if min(*pred.shape, positives.shape[1]) < 1:
        raise ValueError("batch, modes, positives, time and features must be non-empty")
    if weights.shape != positives.shape[:2]:
        raise ValueError("positive weights must be [B,P]")
    for name, val in [('rec_weight', rec_weight), ('drift_weight', drift_weight)]:
        if not math.isfinite(float(val)) or float(val) < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    pred = pred.float()
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()) or not bool((weights[:, 0] > 0).all()):
        raise ValueError("weights must be finite, non-negative, with positive GT mass")
    if not bool(torch.isfinite(pred).all()) or not bool(torch.isfinite(positives).all()):
        raise ValueError("predictions and sanitized positive trajectories must be finite")
    batch, modes, steps, dims = pred.shape
    size = steps * dims
    time_w = pred.new_ones(steps)
    with torch.no_grad():
        costs = torch.stack([
            rec_metric(pred.detach(), target[:, None].expand_as(pred))
            for target in positives.unbind(1)
        ], dim=-1)
    assignment = match_positives(costs, weights, gt_priority)
    index = assignment[:, :, None, None].expand(-1, -1, steps, dims)
    selected = pred.gather(1, index)
    selected_cost = rec_metric(selected, positives)
    loss_rec = (selected_cost * weights).sum(1).mean() * rec_weight

    with torch.no_grad():
        valid = weights > 0
        ref_valid = valid[:, 1:]
        ref_count = ref_valid.sum().clamp_min(1)
        gt_oracle = costs[:, :, 0].min(1).values
        # Exact L1 derivative before the common batch-mean factor.
        selected_grad = ((selected.detach() - positives).sign()
                         * time_w[None, None, :, None]
                         * weights[:, :, None, None] * (rec_weight / size))
        rec_grad = torch.zeros_like(pred).scatter_add_(1, index, selected_grad).flatten(2)
        rec_norm = rec_grad.flatten(1).norm(dim=1)
        exact_selected = ((selected.detach() == positives) & valid[:, :, None, None]
                          & (time_w[None, None, :, None] > 0) & (rec_weight > 0))
        exact = torch.zeros_like(pred, dtype=torch.long).scatter_add_(1, index, exact_selected.long()) > 0
        info = {
            'matched_gt_rec': selected_cost[:, 0].detach().mean(),
            'matched_gt_oracle_gap': (selected_cost[:, 0].detach() - gt_oracle).mean(),
            'matched_gt_nonoracle_fraction': (assignment[:, 0] != costs[:, :, 0].argmin(1)).float().mean(),
            'matched_refine_rec': (selected_cost[:, 1:].detach() * ref_valid).sum() / ref_count,
            'matched_refine_min_rec': (costs[:, :, 1:].min(1).values * ref_valid).sum() / ref_count,
            'matched_rec_gt_contribution': (selected_cost[:, 0].detach() * weights[:, 0]).mean() * rec_weight,
            'matched_rec_refine_contribution': (selected_cost[:, 1:].detach() * weights[:, 1:]).sum(1).mean() * rec_weight,
            'matched_rec_output_grad_norm': rec_norm.mean(),
            'matched_rec_grad_nonzero_fraction': (rec_norm > 0).float().mean(),
        }

    zeros = ('raw', 'projected_raw', 'effective_weight', 'output_grad_norm',
             'output_grad_rec_ratio', 'rec_grad_cosine_before', 'rec_grad_cosine',
             'gt_rec_grad_cosine_before', 'gt_rec_grad_cosine',
             'projection_fraction', 'retained_grad_norm_ratio', 'scale_inputs')
    info.update({key: pred.new_zeros(()) for key in zeros})
    loss_drift = pred.flatten()[0] * 0.0
    if drift_weight == 0:
        return loss_rec, loss_drift, info, assignment

    field_pred, field_pos = pred, positives.detach()
    field_pred = xy_normalizer.inverse(pred)[..., :2].cumsum(dim=-2)
    field_pos = xy_normalizer.inverse(field_pos)[..., :2].cumsum(dim=-2)
    gen = field_pred.flatten(2)
    with torch.autocast(device_type=pred.device.type, enabled=False):
        target, scale, drift_info = official_drift_target(
            gen=gen, fixed_pos=field_pos.flatten(2), weight_pos=weights,
            R_list=temperatures,
        )
    diff = (gen - target.detach()) / scale.detach()
    with torch.no_grad():
        field_dims = field_pred.shape[-1]
        native = diff.detach().reshape_as(field_pred)
        # A maps normalized increments to positions. Pull the residual back
        # with A^T before comparing it to the matched L1 gradient.
        std_xy = xy_normalizer.std.to(pred)[..., :2]
        native = native.flip((-2,)).cumsum(-2).flip((-2,)) * std_xy
        projected = native
        # Include zero heading derivatives in native-space gradient diagnostics.
        pad = (0, dims - field_dims)
        native = torch.nn.functional.pad(native, pad).flatten(2)
        projected = torch.nn.functional.pad(projected, pad).flatten(2)
    corrected_diff = diff
    loss_drift = corrected_diff.square().mean() * drift_weight

    with torch.no_grad():
        def cosine(a, b):
            denominator = a.norm(dim=-1) * b.norm(dim=-1)
            return (a * b).sum(-1) / torch.where(denominator > 0, denominator, torch.ones_like(denominator))

        factor = 2 * drift_weight / (modes * gen.shape[-1] * scale.detach())
        original_grad = native * factor
        gradient = projected * factor
        original_norm = original_grad.flatten(1).norm(dim=1)
        grad_norm = gradient.flatten(1).norm(dim=1)
        batch_idx = torch.arange(batch, device=pred.device)
        gt_idx = assignment[:, 0]
        matched_correction = (native - projected).gather(1, assignment[:, :, None].expand(-1, -1, size))
        affected = matched_correction.abs().sum(-1) > 0
        ratio = grad_norm / torch.where(rec_norm > 0, rec_norm, torch.ones_like(rec_norm))
        info.update(drift_info)
        info.update({
            'raw': diff.detach().square().mean(),
            'projected_raw': corrected_diff.detach().square().mean(),
            'effective_weight': pred.new_tensor(drift_weight),
            'output_grad_norm': grad_norm.mean(),
            'output_grad_rec_ratio': (ratio * (rec_norm > 0)).sum() / (rec_norm > 0).sum().clamp_min(1),
            'rec_grad_cosine_before': cosine(original_grad.flatten(1), rec_grad.flatten(1)).mean(),
            'rec_grad_cosine': cosine(gradient.flatten(1), rec_grad.flatten(1)).mean(),
            'gt_rec_grad_cosine_before': cosine(original_grad[batch_idx, gt_idx], rec_grad[batch_idx, gt_idx]).mean(),
            'gt_rec_grad_cosine': cosine(gradient[batch_idx, gt_idx], rec_grad[batch_idx, gt_idx]).mean(),
            'projection_fraction': (affected & valid).sum() / valid.sum().clamp_min(1),
            'retained_grad_norm_ratio': (grad_norm / torch.where(original_norm > 0, original_norm, torch.ones_like(original_norm))).mean(),
            'scale_inputs': scale.detach(),
        })
    return loss_rec, loss_drift, info, assignment
