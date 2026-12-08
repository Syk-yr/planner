"""Cache fields for World4Scorer and GT assignment for drift reconstruction."""

from typing import Dict, Mapping, Union

import torch
from torch import Tensor

from .selector import SUBSCORE_NAMES, nav1_selection_scores


@torch.no_grad()
def pack_world4scorer_targets(proposals: Tensor, pred_logit: Union[Mapping[str, Tensor], Tensor],
                              *, to_cpu: bool = True) -> Dict[str, Tensor]:
    """Pack a complete native group, using named columns or already ordered logits."""
    if proposals.ndim != 4 or proposals.shape[-2:] != (8, 3) or proposals.shape[1] == 0:
        raise ValueError("Expected teacher proposals [B,K,8,3]")
    logits = pred_logit if isinstance(pred_logit, Tensor) else torch.stack([pred_logit[name] for name in SUBSCORE_NAMES], dim=-1)
    if logits.shape != (*proposals.shape[:2], len(SUBSCORE_NAMES)):
        raise ValueError("Each teacher candidate needs six paired subscores")
    if not torch.isfinite(proposals).all() or not torch.isfinite(logits).all():
        raise ValueError("Non-finite teacher poses or subscore logits")
    device = torch.device("cpu") if to_cpu else proposals.device
    logits = logits.detach().to(device=device, dtype=torch.float32)
    return {
        "teacher_trajectories": proposals.detach().to(device=device, dtype=torch.float32),
        "teacher_subscore_logits": logits,
        "teacher_selection_scores": nav1_selection_scores(logits),
    }


@torch.no_grad()
def gt_anchor_indices(fixed_anchor_xy: Tensor, gt_poses: Tensor) -> Tensor:
    """Assign the GT reconstruction mode by eight-point XY ADE of unperturbed anchors."""
    if gt_poses.ndim != 3 or gt_poses.shape[1:] != (8, 3):
        raise ValueError("Expected GT ego poses [B,8,3]")
    if fixed_anchor_xy.ndim == 3:
        fixed_anchor_xy = fixed_anchor_xy.unsqueeze(0)
    if (
        fixed_anchor_xy.ndim != 4
        or fixed_anchor_xy.shape[0] not in (1, gt_poses.shape[0])
        or fixed_anchor_xy.shape[1] == 0
        or fixed_anchor_xy.shape[-2:] != (8, 2)
    ):
        raise ValueError("Expected fixed anchor XY coordinates [M,8,2] or [B,M,8,2]")
    delta = gt_poses.float()[:, None, :, :2] - fixed_anchor_xy.float()
    if not torch.isfinite(delta).all():
        raise ValueError("Non-finite GT or fixed anchor coordinates")
    return torch.linalg.vector_norm(delta, dim=-1).mean(dim=-1).argmin(dim=1)


@torch.no_grad()
def teacher_positive_bank(gt: Tensor, targets: Mapping[str, Tensor], config, current_velocity=None):
    """Select distinct teacher supports using the same physical scales for the whole scene."""
    poses = targets["teacher_trajectories"].float()
    logits = targets["teacher_subscore_logits"].float()
    if poses.ndim != 4 or poses.shape[1] == 0 or poses.shape[2:] != (8, 3) or gt.shape != (poses.shape[0], 8, 3):
        raise ValueError("Teacher and GT trajectories must share [8,3] ego-frame poses")
    if logits.shape != (*poses.shape[:2], 6) or not all(torch.isfinite(x).all() for x in (gt, poses, logits)):
        raise ValueError("Teacher cache needs finite paired coordinates and six subscores")
    xy = poses[..., :2]
    steps = torch.diff(xy, dim=2, prepend=torch.zeros_like(xy[:, :, :1]))
    # Delta velocity is a vector, so a high-speed reversal is rejected, too.
    eligible = steps.norm(dim=-1).amax(-1) <= config.max_step_distance
    if current_velocity is not None:
        if current_velocity.shape != (len(gt), 2) or not current_velocity.isfinite().all():
            raise ValueError("Expected finite current ego velocity [B,2] in the trajectory frame")
        initial_change = steps[:, :, 0] / .5 - current_velocity.float()[:, None]
        eligible &= initial_change.norm(dim=-1) <= config.max_speed_change
    eligible &= steps.diff(dim=2).norm(dim=-1).amax(-1) / .5 <= config.max_speed_change
    thresholds = logits.new_tensor([config.gate_nc, config.gate_dac, config.gate_ddc, config.gate_ttc])
    eligible &= (logits[..., :4].sigmoid() >= thresholds).all(-1)
    if config.dedup_lat_scale:
        travel = xy[:, :, -1].norm(dim=-1).masked_fill(~eligible, 0.).amax(dim=1)
        travel = torch.maximum(travel, gt[:, -1, :2].norm(dim=-1))
        lon_scale = (config.dedup_lon_ratio * travel).clamp_min(config.dedup_lon_min)
        scale = torch.stack((lon_scale, torch.full_like(lon_scale, config.dedup_lat_scale)), dim=-1)[:, None, None]
        threshold = 1.
    else:
        scale, threshold = 1., config.min_pairwise_distance

    def distinct_from(reference):
        return ((xy - reference[:, None, :, :2]) / scale).norm(dim=-1).mean(-1) >= threshold

    eligible &= distinct_from(gt)
    scores = nav1_selection_scores(logits)
    batch = torch.arange(len(gt), device=gt.device)
    slots = config.max_teacher_positives
    if config.architecture_mode == "crzr":
        slots = min(slots, 8, config.num_modes - 1)
    selected = gt[:, None].expand(-1, 1 + slots, -1, -1).clone()
    selected_scores = scores.new_zeros(len(gt), slots)
    valid = torch.zeros_like(selected_scores, dtype=torch.bool)
    for slot in range(slots):
        index = scores.masked_fill(~eligible, -torch.inf).argmax(dim=1)
        active = eligible[batch, index]
        candidate = poses[batch, index]
        selected[:, slot + 1] = torch.where(active[:, None, None], candidate, gt)
        selected_scores[:, slot] = scores[batch, index]
        valid[:, slot] = active
        eligible &= distinct_from(candidate)
        eligible[batch, index] = False
    if slots == 0:
        return selected, gt.new_ones(len(gt), 1)
    active = valid.any(dim=1, keepdim=True)
    weight_logits = torch.zeros_like(selected_scores)
    if config.positive_weight_mode == "utility_softmax":
        best = selected_scores.masked_fill(~valid, -torch.inf).amax(1, keepdim=True)
        weight_logits = (selected_scores - torch.where(active, best, 0.)) / config.positive_temperature
    weight_logits = weight_logits.masked_fill(~valid, -torch.inf)
    distribution = torch.where(active, weight_logits, 0.).softmax(dim=1) * valid
    teacher_mass = distribution * (1. - config.gt_majority_mass)
    return selected, torch.cat((1. - teacher_mass.sum(1, keepdim=True), teacher_mass), dim=1)
