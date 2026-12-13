"""Calibration and latent supervision for the frozen-proposal pointwise selector."""
import torch
from torch.nn import functional as F

from .selector import nav1_log_terms, nav1_selection_scores


def _bernoulli_kl(student, teacher):
    student, teacher = student.float(), teacher.detach().float()
    return (teacher.sigmoid() * (F.logsigmoid(teacher) - F.logsigmoid(student))
            + (-teacher).sigmoid() * (F.logsigmoid(-teacher) - F.logsigmoid(-student)))


def _utility_attributions(logits):
    """Exact straight-path contributions for ordered pairs [better, worse, channel]."""
    gates, terms = nav1_log_terms(logits)
    log_sum = terms.logsumexp(-1)
    left, right = log_sum[:, :, None], log_sum[:, None, :]
    high = torch.maximum(left, right).unsqueeze(-1)
    gap = (left - right).abs()
    # Scale additive terms by the larger sum. The reciprocal logarithmic mean
    # in these coordinates is gap / (1 - exp(-gap)), with limit one at equality.
    denominator = -torch.expm1(-gap)
    factor = torch.where(gap == 0, 1., gap / denominator.masked_fill(gap == 0, 1.))
    additive = ((terms[:, :, None] - high).exp() - (terms[:, None, :] - high).exp()) * factor.unsqueeze(-1)
    veto = gates[:, :, None] - gates[:, None, :]
    parts = torch.cat((veto, torch.zeros_like(veto[..., :1]), additive), dim=-1)
    return gates[..., 0] + gates[..., 1] + log_sum, parts


@torch.no_grad()
def _frontier_weights(student, teacher, latent, native_scale, config):
    teacher_u, teacher_parts = _utility_attributions(teacher)
    student_u, student_parts = _utility_attributions(student)
    temperature = config.rank_temperature
    teacher_rank = ((teacher_u - teacher_u.amax(1, keepdim=True)) / temperature).softmax(1)
    student_rank = ((student_u - student_u.amax(1, keepdim=True)) / temperature).softmax(1)
    gap = teacher_u[:, :, None] - teacher_u[:, None, :]
    distance = torch.cdist(latent, latent, compute_mode="donot_use_mm_for_euclid_dist")
    # psi(kappa) = kappa / (1 + kappa). Only teacher-superior pairs have mass.
    positive_gap = gap.clamp_min(0.)
    slope_weight = positive_gap / (positive_gap + distance / native_scale[:, None, None] + 1e-6)
    pair_mass = teacher_rank[:, :, None] * student_rank[:, None, :] * slope_weight
    deficit = pair_mass.unsqueeze(-1) * (teacher_parts - student_parts).relu()
    lower = deficit.sum(1) * (student > teacher)
    upper = deficit.sum(2) * (student < teacher)
    lipschitz_sq = teacher.new_tensor((1., 1., 0., (5/12)**2, (5/12)**2, (2/12)**2))
    return 1. + config.frontier_weight * teacher.shape[1] * lipschitz_sq * (lower + upper)


@torch.no_grad()
def _hard_indices(anchors, utility, poses, count):
    """Nearest distinct trajectories in the lower half of the native utility ranking."""
    batch = torch.arange(len(poses), device=poses.device)[:, None]
    low = utility.argsort(dim=1, stable=True)[:, :anchors.shape[1] // 2]
    geometry = anchors[batch, low].flatten(2).float()
    distance = torch.cdist(geometry, poses.flatten(2).float(), compute_mode="donot_use_mm_for_euclid_dist").amin(-1)
    duplicates = torch.cdist(geometry, geometry, compute_mode="donot_use_mm_for_euclid_dist").eq(0).tril(-1).any(-1)
    # Exact deployment matches already receive both calibration and latent supervision.
    distance = distance.masked_fill(duplicates | (distance == 0), torch.inf)
    chosen = distance.argsort(dim=1, stable=True)[:, :count]
    return low.gather(1, chosen), distance.gather(1, chosen).isfinite()


def frontier_losses(
    selector, output, poses, scene, ego, labels, config,
    *, hard_output=None, hard_index=None, hard_valid=None, native_u=None,
):
    teacher = labels["student_subscore_logits"].detach().float()
    native = labels["native_teacher_latent"].detach().float()
    center = native.mean(1, keepdim=True)
    scale = (native - center).norm(dim=-1).mean(1).clamp_min(1e-6)
    latent = labels["student_teacher_latent"].detach().float()
    student = output["subscore_logits"].float()
    weights = _frontier_weights(student, teacher, latent, scale, config)
    calibrated = (weights * _bernoulli_kl(student, teacher)).sum(-1).mean()
    total = calibrated
    losses = {"loss_frontier_kl": calibrated.detach()}

    native_logits = labels["teacher_subscore_logits"].detach().float()
    if native_u is None:
        native_u = nav1_selection_scores(native_logits)
    target_u = nav1_selection_scores(teacher)
    valid = torch.ones_like(target_u, dtype=torch.bool)
    z_base = output["z_base"]
    delta = output["z_4s"] - z_base
    if config.hard_negative_count:
        batch = torch.arange(len(poses), device=poses.device)[:, None]
        if hard_output is not None:
            if hard_index is None or hard_valid is None:
                raise ValueError("Precomputed hard_output requires hard_index and hard_valid")
            index, hard = hard_index, hard_output
        else:
            anchors = labels["teacher_trajectories"]
            index, hard_valid = _hard_indices(anchors, native_u, poses, config.hard_negative_count)
            hard = selector(anchors[batch, index], scene, ego)
        hard_kl = _bernoulli_kl(hard["subscore_logits"], native_logits[batch, index]).sum(-1)
        hard_loss = (hard_kl.masked_fill(~hard_valid, 0.).sum(1) / hard_valid.sum(1).clamp_min(1)).mean()
        total = total + config.hard_negative_weight * hard_loss
        losses["loss_hard_kl"] = hard_loss.detach()
        delta = torch.cat((delta, hard["z_4s"] - hard["z_base"]), 1)
        latent = torch.cat((latent, native[batch, index]), 1)
        target_u = torch.cat((target_u, native_u[batch, index]), 1)
        valid = torch.cat((valid, hard_valid), 1)

    total = config.quality_weight * total
    if config.latent_distill_weight:
        with torch.autocast(device_type=poses.device.type, enabled=False):
            base_loss = F.huber_loss(selector.base_readout(z_base.float()), center)
            error = F.huber_loss(selector.diff_readout(delta.float()), latent - center, reduction="none").mean(-1)
            emphasis = 1. + config.latent_utility_weight * (target_u - native_u.mean(1, keepdim=True)).abs()
            diff_loss = ((emphasis * error).masked_fill(~valid, 0.).sum(1) / valid.sum(1)).mean()
        total = total + config.latent_distill_weight * (base_loss + diff_loss)
        losses.update(loss_latent_base=base_loss.detach(), loss_latent_diff=diff_loss.detach())
    return dict(loss=total, **losses)
