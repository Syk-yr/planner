from typing import Dict
from scipy.optimize import linear_sum_assignment

import torch
import torch.nn.functional as F

from navsim.agents.driftingdrive.drift_config import DriftConfig
from navsim.agents.driftingdrive.drift_features import BoundingBox2DIndex


def drift_loss(
    targets: Dict[str, torch.Tensor],
    predictions: Dict[str, torch.Tensor],
    config: DriftConfig,
) -> Dict[str, torch.Tensor]:
    """
    Complete loss for Drifting-TransFuser.
    Returns a dict with scalar 'loss' and each sub-loss for logging.
    """

    if "trajectory_loss" in predictions:
        trajectory_loss = predictions["trajectory_loss"]
    else:
        trajectory_loss = F.l1_loss(predictions["trajectory"], targets["trajectory"])

    trajectory_hybrid_loss = predictions.get(
        "trajectory_hybrid_loss",
        torch.tensor(0.0, device=trajectory_loss.device),
    )

    if "agent_states" in predictions and "agent_labels" in predictions:
        agent_class_loss, agent_box_loss = _agent_loss(targets, predictions, config)
    else:
        device = trajectory_loss.device
        agent_class_loss = torch.tensor(0.0, device=device)
        agent_box_loss = torch.tensor(0.0, device=device)

    if config.use_bev_semantic and "bev_semantic_map" in predictions and "bev_semantic_map" in targets:
        bev_semantic_loss = F.cross_entropy(
            predictions["bev_semantic_map"], targets["bev_semantic_map"].long()
        )
    else:
        bev_semantic_loss = torch.tensor(0.0, device=trajectory_loss.device)

    # compatibility: keep diffusion_loss key if some trainer/logger expects it
    diffusion_loss = predictions.get("diffusion_loss", torch.tensor(0.0, device=trajectory_loss.device))

    planner_loss = trajectory_loss + config.planning_hybrid_loss * trajectory_hybrid_loss

    total_loss = (
        config.trajectory_weight * planner_loss
        + config.diff_loss_weight * diffusion_loss
        + config.agent_class_weight * agent_class_loss
        + config.agent_box_weight * agent_box_loss
        + config.bev_semantic_weight * bev_semantic_loss
    )

    loss_dict = {
        "loss": total_loss,
        "trajectory_loss": config.trajectory_weight * trajectory_loss,
        "trajectory_hybrid_loss": config.trajectory_weight * config.planning_hybrid_loss * trajectory_hybrid_loss,
        "diffusion_loss": config.diff_loss_weight * diffusion_loss,
        "agent_class_loss": config.agent_class_weight * agent_class_loss,
        "agent_box_loss": config.agent_box_weight * agent_box_loss,
        "bev_semantic_loss": config.bev_semantic_weight * bev_semantic_loss,
    }

    if "trajectory_loss_dict" in predictions:
        for k, v in predictions["trajectory_loss_dict"].items():
            if isinstance(v, torch.Tensor):
                loss_dict[k] = v

    return loss_dict


def _agent_loss(
    targets: Dict[str, torch.Tensor],
    predictions: Dict[str, torch.Tensor],
    config: DriftConfig,
):
    """
    Hungarian matching loss for agent detection.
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

    batch_dim, _ = pred_states.shape[:2]
    num_gt_instances = gt_valid.sum()
    num_gt_instances = num_gt_instances if num_gt_instances > 0 else num_gt_instances + 1

    ce_cost = _get_ce_cost(gt_valid, pred_logits)
    l1_cost = _get_l1_cost(gt_states, pred_states, gt_valid)

    cost = config.agent_class_weight * ce_cost + config.agent_box_weight * l1_cost
    cost = cost.detach().cpu()

    indices = [linear_sum_assignment(c) for c in cost]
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
    Function to calculate cross-entropy cost for Hungarian cost matrix.

    Args:
        gt_valid:    [B, N_gt] bool/float
        pred_logits: [B, N_pred]

    Returns:
        ce_cost:     [B, N_pred, N_gt]
    """
    gt_valid_expanded = gt_valid[:, :, None].detach().float()   # [B, N_gt, 1]
    pred_logits_expanded = pred_logits[:, None, :].detach()     # [B, 1, N_pred]

    # numerically stable BCE-with-logits
    max_val = torch.relu(-pred_logits_expanded)
    helper_term = max_val + torch.log(
        torch.exp(-max_val) + torch.exp(-pred_logits_expanded - max_val)
    )
    ce_cost = (1 - gt_valid_expanded) * pred_logits_expanded + helper_term  # [B, N_gt, N_pred]
    ce_cost = ce_cost.permute(0, 2, 1)  # [B, N_pred, N_gt]

    return ce_cost


@torch.no_grad()
def _get_l1_cost(
    gt_states: torch.Tensor,
    pred_states: torch.Tensor,
    gt_valid: torch.Tensor,
) -> torch.Tensor:
    """
    Function to calculate L1 cost for Hungarian cost matrix.

    Args:
        gt_states:   [B, N_gt, D]
        pred_states: [B, N_pred, D]
        gt_valid:    [B, N_gt]

    Returns:
        l1_cost:     [B, N_pred, N_gt]
    """
    gt_states_expanded = gt_states[:, :, None, :2].detach()      # [B, N_gt, 1, 2]
    pred_states_expanded = pred_states[:, None, :, :2].detach()  # [B, 1, N_pred, 2]
    l1_cost = gt_valid[..., None].float() * (
        gt_states_expanded - pred_states_expanded
    ).abs().sum(dim=-1)                                           # [B, N_gt, N_pred]
    l1_cost = l1_cost.permute(0, 2, 1)                            # [B, N_pred, N_gt]
    return l1_cost


def _get_src_permutation_idx(indices):
    batch_idx = torch.cat(
        [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
    )
    src_idx = torch.cat([src for (src, _) in indices])
    return batch_idx, src_idx