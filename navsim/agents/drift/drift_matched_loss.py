"""GT winner plus weak, uniform supervision of every mode to trusted support.

Refine labels are optional destinations, never mandatory one-to-one targets.
Drift projection protects the complete reconstruction gradient per output mode;
it does not constrain shared parameter updates or certify driving safety.
"""
import math
import torch

from .drift_loss import official_drift_target


@torch.no_grad()
def project_drift_conflicts(residual, rec_gradient, exact_coordinates):
    """Keep L1 kinks fixed and remove the opposing reconstruction component."""
    restricted = residual.masked_fill(exact_coordinates, 0.0)
    gradient = rec_gradient.masked_fill(exact_coordinates, 0.0)
    dot = (restricted * gradient).sum(-1, keepdim=True)
    norm_sq = gradient.square().sum(-1, keepdim=True)
    denominator = torch.where(norm_sq > 0, norm_sq, torch.ones_like(norm_sq))
    return restricted - dot.clamp_max(0) / denominator * gradient


def matched_trajectory_loss(
    pred, positives, weights, rec_metric, *, rec_weight=1.0,
    drift_weight=0.05, temperatures=(0.02, 0.05, 0.2),
):
    """Return rec, drift, diagnostics and GT winner indices [B].

    rec_metric is mean L1 over time and the four normalized increment features.
    The GT-nearest mode always targets GT. Every other mode targets its closest
    valid GT/refine trajectory. Targets and discrete assignments are detached.
    The existing weak-rec budget .05 is shared uniformly across ALL modes,
    including distant ones. No softmax temperature or confidence knob is added.
    Positive weights affect the drifting field, not mandatory label coverage.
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
    batch_idx = torch.arange(batch, device=pred.device)
    eps = 0.1  # inherited relaxed-rec budget; no new tunable parameter
    with torch.no_grad():
        costs = torch.stack([
            rec_metric(pred.detach(), target[:, None].expand_as(pred))
            for target in positives.unbind(1)
        ], dim=-1).masked_fill(~valid[:, None], torch.inf)
        gt_idx = costs[:, :, 0].argmin(1)
        nearest = costs.argmin(-1)
        nearest[batch_idx, gt_idx] = 0  # the human winner stays on the human GT
        targets = positives.gather(1, nearest[..., None, None].expand(-1, -1, steps, dims))
        mass = pred.new_full((batch, modes), eps / modes)
        mass[batch_idx, gt_idx] += 1. - eps

    errors = rec_metric(pred, targets)
    loss_rec = (errors * mass).sum(1).mean() * rec_weight
    with torch.no_grad():
        rec_grad = ((pred.detach() - targets).sign() * mass[..., None, None]
                    * (rec_weight / size)).flatten(2)
        exact = (pred.detach() == targets).flatten(2) & (rec_weight > 0)
        rec_norm = rec_grad.flatten(1).norm(dim=1)
        gt_rec = errors[batch_idx, gt_idx]
        info = {
            'matched_positive_idx': nearest,
            'matched_gt_rec': gt_rec.mean(),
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

    gen = pred.flatten(2)
    target, scale, drift_info = official_drift_target(
        gen=gen, fixed_pos=positives.flatten(2), weight_pos=weights,
        R_list=temperatures,
    )
    diff = (gen - target) / scale
    projected = project_drift_conflicts(diff.detach(), rec_grad, exact)
    correction = (diff.detach() - projected).detach()
    corrected_diff = diff - correction
    loss_drift = corrected_diff.square().mean() * drift_weight

    with torch.no_grad():
        def cosine(a, b):
            denominator = a.norm(dim=-1) * b.norm(dim=-1)
            return (a * b).sum(-1) / torch.where(denominator > 0, denominator, torch.ones_like(denominator))

        factor = 2 * drift_weight / (modes * size * scale)
        original_grad = diff.detach() * factor
        gradient = corrected_diff.detach() * factor
        original_norm = original_grad.flatten(1).norm(dim=1)
        grad_norm = gradient.flatten(1).norm(dim=1)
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
            'projection_fraction': (correction.abs().sum(-1) > 0).float().mean(),
            'retained_grad_norm_ratio': (grad_norm / torch.where(original_norm > 0, original_norm, torch.ones_like(original_norm))).mean(),
            'scale_inputs': scale,
        })
    return loss_rec, loss_drift, info, gt_idx
