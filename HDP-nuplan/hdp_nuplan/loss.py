from typing import Any, Callable, Dict, List, Tuple, Optional
import torch
import torch.nn as nn

from hdp_nuplan.utils.normalizer import StateNormalizer
from hdp_nuplan.utils.traj_kinematics import detached_integral


def diffusion_loss_func(
    model: nn.Module,
    inputs: Dict[str, torch.Tensor],
    sde,

    futures: Tuple[torch.Tensor, torch.Tensor],
    
    norm: StateNormalizer,
    loss: Dict[str, Any],

    model_type: str,
    supervision_type: str = None,
    eps: float = 1e-3,
):
    ego_future, neighbors_future, neighbor_future_mask = futures
    B, T, _ = ego_future.shape
    ego_future_vel = torch.diff(
        torch.cat([torch.zeros_like(ego_future[:, :1, :], device=ego_future.device), ego_future], dim=-2),
        dim=-2
    )
    ego_future_vel[..., 2:] = ego_future[..., 2:]
    all_gt = norm(ego_future_vel)

    t = torch.rand(B, device=all_gt.device) * (1 - eps) + eps # [B,]
    z = torch.randn_like(all_gt, device=all_gt.device) # [B, T, 4]

    mean, std = sde.marginal_prob(all_gt, t)
    std = std.view(-1, *([1] * (len(all_gt.shape)-1)))

    xT = mean + std * z
    
    v = sde.transform("noise->v", z, t, xT)
    
    merged_inputs = {
        **inputs,
        "sampled_trajectories": xT,
        "diffusion_time": t,
    }

    _, decoder_output = model(merged_inputs) # [B, T, 4]
    score = decoder_output["score"] # [B, T, 4]

    
    ##########################################################################
    # Transformation of model prediction and loss space
    # The model outputs *model_type* and is supervised with *supervision_type*
    ##########################################################################
    supervision_type = supervision_type if supervision_type is not None else model_type
    pred_pattern = f"{model_type}->{supervision_type}"
    score = sde.transform(pred_pattern, score, t, xT)

    if supervision_type == "score":
        dpm_loss = torch.sum((score * std + z)**2, dim=-1) # to avoid exploding variance
    elif supervision_type == "x_start":
        dpm_loss = torch.sum((score - all_gt)**2, dim=-1)
    elif supervision_type == "noise":
        dpm_loss = torch.sum((score - z)**2, dim=-1)
    elif supervision_type == "v":
        dpm_loss = torch.sum((score - v)**2, dim=-1) 
    loss["ego_planning_loss"] = dpm_loss.mean()
    
    ##########################################################################
    #                              Hybrid Loss                               #
    # Integration performed in \tau_0 space
    ##########################################################################
    pred_v = sde.transform(f"{model_type}->x_start", score, t, xT)
    pred_v = norm.inverse(pred_v)
    pred_x = detached_integral(pred_v[..., :2], detach_window_size=10)
    loss["ego_planning_hybrid_loss"] = torch.sum((pred_x - ego_future[..., :2])**2, dim=-1).mean()

    assert not torch.isnan(dpm_loss).sum(), f"loss cannot be nan, z={z}"

    return loss, decoder_output


def build_normalized_ego_future(
    ego_future: torch.Tensor,
    norm: StateNormalizer,
) -> torch.Tensor:
    """
    Convert future trajectory in global/local frame:
        [B, T, 4] = [x, y, cos, sin]
    into normalized incremental state:
        [B, T, 4]
    """
    ego_future_vel = torch.diff(
        torch.cat(
            [torch.zeros_like(ego_future[:, :1, :], device=ego_future.device), ego_future],
            dim=-2
        ),
        dim=-2
    )
    ego_future_vel[..., 2:] = ego_future[..., 2:]
    ego_future_norm = norm(ego_future_vel)
    return ego_future_norm


def drift_loss_func(
    model: nn.Module,
    inputs: Dict[str, torch.Tensor],
    futures: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    norm: StateNormalizer,
    loss: Dict[str, Any],
):
    """
    Drift-based one-step trajectory generation loss.

    Args:
        model:
            planner model
        inputs:
            normalized observation inputs
        futures:
            (ego_future, neighbors_future, neighbor_future_mask)
            only ego_future is used for planner supervision right now
        norm:
            state normalizer
        loss:
            dict to be filled and returned
    """
    ego_future, neighbors_future, neighbor_future_mask = futures
    del neighbors_future, neighbor_future_mask  # reserved for future extensions
    ego_future_norm = build_normalized_ego_future(ego_future, norm)  # [B, T, 4]
    
    gt_traj = ego_future_norm
    joint_actor_valid_mask = None

    merged_inputs = {
        **inputs,
        "sampled_trajectories": gt_traj,
        "joint_actor_valid_mask": joint_actor_valid_mask,
    }

    _, decoder_output = model(merged_inputs)

    pred_ego_norm = decoder_output["prediction"]      # [B, T, 4] during training
    # gt_norm = decoder_output["target"]            # [B, T, 4]
    # core losses from decoder
    loss["ego_planning_loss"] = decoder_output["loss"]
    loss["ego_planning_rec_loss"] = decoder_output["loss_ego_rec"] 
    loss["neighbor_prediction_loss"] = decoder_output["loss_nbr_rec"] if 'loss_nbr_rec' in decoder_output else torch.tensor(0., device=decoder_output["loss_ego_rec"].device)
    loss["ego_planning_drift_loss"] = decoder_output["loss_drift"]
    loss["ego_planning_consistency_loss"] = decoder_output["loss_consistency"] if 'loss_consistency' in decoder_output else torch.tensor(0., device=decoder_output["loss_ego_rec"].device)

    # optional hybrid position-space loss for logging / compatibility
    pred_v = norm.inverse(pred_ego_norm)
    pred_x = detached_integral(pred_v[..., :2], detach_window_size=10)

    loss["ego_planning_hybrid_loss"] = torch.sum(
        (pred_x - ego_future[..., :2]) ** 2,
        dim=-1
    ).mean()

    assert not torch.isnan(loss["ego_planning_loss"]).any(), "loss cannot be nan"

    return loss, decoder_output

def diffusion_rl_loss_func(
    model: nn.Module,
    inputs: Dict[str, torch.Tensor],
    sde,
    futures: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    norm: StateNormalizer,
    loss: Dict[str, Any],
    model_type: str,
    supervision_type: str = None,
    sample_weights: Optional[torch.Tensor] = None,
    planning_hybrid_loss: float = 0.1,
    bc_coef: float = 0.0,
    eps: float = 1e-3,
):
    """
    RL post-training loss: weighted regression on diffusion + hybrid loss.

    sample_weights: [B] non-negative weights, usually exp(beta * normalized_reward)
    bc_coef: optional extra IL regularization coefficient
    """
    loss, decoder_output = diffusion_loss_func(
        model=model,
        inputs=inputs,
        sde=sde,
        futures=futures,
        norm=norm,
        loss=loss,
        model_type=model_type,
        supervision_type=supervision_type,
        eps=eps,
    )

    dpm_per_sample = loss["ego_planning_loss_per_sample"]           # [B]
    hybrid_per_sample = loss["ego_planning_hybrid_loss_per_sample"] # [B]
    total_per_sample = dpm_per_sample + planning_hybrid_loss * hybrid_per_sample

    if sample_weights is None:
        sample_weights = torch.ones_like(total_per_sample)

    sample_weights = sample_weights.detach()
    sample_weights = torch.clamp(sample_weights, min=0.0)

    weight_sum = sample_weights.sum().clamp_min(1e-6)
    weighted_rl_loss = (sample_weights * total_per_sample).sum() / weight_sum

    # optional BC anchor to avoid policy drift
    il_loss = total_per_sample.mean()
    final_loss = weighted_rl_loss + bc_coef * il_loss

    loss["sample_weights"] = sample_weights
    loss["weight_mean"] = sample_weights.mean()
    loss["weight_max"] = sample_weights.max()
    loss["weight_min"] = sample_weights.min()

    loss["rl_loss"] = weighted_rl_loss
    loss["bc_loss"] = il_loss
    loss["loss"] = final_loss

    return loss, decoder_output