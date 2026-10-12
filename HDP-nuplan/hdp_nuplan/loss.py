from typing import Any, Callable, Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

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
# from viztracer import VizTracer

def drift_loss_func(
    model: nn.Module,
    inputs: Dict[str, torch.Tensor],
    futures: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    norm: StateNormalizer,
    loss: Dict[str, Any],
    epoch = 0,
    scorer = None,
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
    # del neighbors_future, neighbor_future_mask  # reserved for future extensions
    ego_future_norm = build_normalized_ego_future(ego_future, norm)  # [B, T, 4]
    
    gt_traj = ego_future_norm
    joint_actor_valid_mask = None

    merged_inputs = {
        **inputs,
        "sampled_trajectories": gt_traj,
        "joint_actor_valid_mask": joint_actor_valid_mask,
        "epoch": epoch,
        "ego_future_gt": ego_future.detach(),
        "neighbors_future_gt": neighbors_future.detach(),
        "neighbors_future_mask": neighbor_future_mask.detach(),
    }

    if scorer is not None:
        with torch.no_grad():
            _, decoder_output = model(merged_inputs)

        raw_inputs_for_pdm = inputs.get("raw_inputs_for_pdm", None)

        scorer_output = scorer(decoder_output, gt_traj, raw_inputs_for_pdm)

        loss.update(scorer_output)
        zero = torch.tensor(0.0, device=gt_traj.device)
        loss["loss"] = scorer_output["loss"]
        loss["ego_planning_scorer_loss"] = scorer_output["loss"]
        return loss, decoder_output
    
    
    _, decoder_output = model(merged_inputs)
    device = decoder_output["loss"].device
    def zero():
        return torch.tensor(0.0, device=device)

    def get_metric(*names: str):
        for name in names:
            if name in decoder_output:
                return decoder_output[name]
        return zero()

    pred_ego_norm = decoder_output["prediction"]      # [B, T, 4] during training
    # gt_norm = decoder_output["target"]            # [B, T, 4]
    # ------------------------------------------------------------
    # core losses from decoder
    # ------------------------------------------------------------
    loss["ego_planning_loss"] = decoder_output["loss"]
    loss["ego_planning_rec_loss"] = get_metric("loss_ego_rec")
    loss["neighbor_prediction_loss"] = get_metric("loss_nbr_rec")
    loss["ego_planning_drift_loss"] = get_metric("loss_drift")
    loss["ego_planning_consistency_loss"] = get_metric("loss_consistency")
    loss["ego_planning_resreg_loss"] = get_metric("loss_res_reg")
    loss["ego_planning_feas_loss"] = get_metric("loss_feas")
    loss["ego_planning_cls_loss"] = get_metric("loss_mode_cls")
    loss["pred_neighbor_loss"] = get_metric("pred_neighbor_loss")
    loss["loss_neighbor_future"] = get_metric("loss_neighbor_future")
    loss["loss_neighbor_future_traj"] = get_metric("loss_neighbor_future_traj")
    loss["loss_neighbor_future_risk"] = get_metric("loss_neighbor_future_risk")
    loss["loss_neighbor_future_min_dist"] = get_metric("loss_neighbor_future_min_dist")
    loss["neighbor_future_valid_num"] = get_metric("neighbor_future_valid_num")

    # ------------------------------------------------------------
    # refinement quality supervision / monitoring
    # ------------------------------------------------------------
    loss["mode_rec_mean"] = get_metric("mode_rec_mean")
    loss["pred_rec_mean"] = get_metric("pred_rec_mean") # 所有候选轨迹 pred_all 与 GT 轨迹之间 reconstruction error 的平均值。
    loss["best_mode_rec_mean"] = get_metric("best_mode_rec_mean")
    loss["best_pred_rec_mean"] = get_metric("best_pred_rec_mean")
    loss["mean_refine_improve"] = get_metric("mean_refine_improve")
    loss["best_refine_improve"] = get_metric("best_refine_improve")
    loss["drift_weight"] = get_metric("drift_weight")

    # ------------------------------------------------------------
    # mode classification quality
    # ------------------------------------------------------------
    loss["mode_top1_acc"] = get_metric("mode_top1_acc")
    loss["mode_gt_dist_mean"] = get_metric("mode_gt_dist_mean")
    loss["mode_cls_loss_raw"] = get_metric("mode_cls_loss_raw")
    loss["candidate_residual_raw"] = get_metric("candidate_residual_raw")
    loss["candidate_residual_gen_norm"] = get_metric("candidate_residual_gen_norm")
    loss["candidate_residual_gap"] = get_metric("candidate_residual_gap")
    loss["candidate_residual_loss_std"] = get_metric("candidate_residual_loss_std")

    for key, value in decoder_output.items():
        if key.startswith("drift_"):
            loss[key] = value if torch.is_tensor(value) else torch.tensor(float(value), device=device)
    

    if "mode_logits" in decoder_output:
        mode_logits = decoder_output["mode_logits"]                   # [B, M]
        mode_prob = F.softmax(mode_logits, dim=1)
        mode_log_prob = torch.log(mode_prob.clamp_min(1e-8))

        loss["mode_prob_entropy"] = -(mode_prob * mode_log_prob).sum(dim=1).mean()
        loss["mode_prob_max"] = mode_prob.max(dim=1).values.mean()

        if mode_prob.shape[1] > 1:
            top2 = mode_prob.topk(k=2, dim=1).values
            loss["mode_prob_margin"] = (top2[:, 0] - top2[:, 1]).mean()
        else:
            loss["mode_prob_margin"] = zero()
    else:
        loss["mode_prob_entropy"] = zero()
        loss["mode_prob_max"] = zero()
        loss["mode_prob_margin"] = zero()

    # ------------------------------------------------------------
    # multimodality / diversity monitoring
    # ------------------------------------------------------------
    if "prediction_all" in decoder_output:
        pred_all = decoder_output["prediction_all"]                   # [B, M, T, 4] during training
        B, M, T, D = pred_all.shape
        pred_flat = pred_all.reshape(B, M, T * D)

        traj_pair_dist = torch.cdist(pred_flat, pred_flat, p=2)       # [B, M, M]
        eye = torch.eye(M, device=device, dtype=torch.bool).unsqueeze(0)

        valid_pair_dist = traj_pair_dist.masked_select(~eye)
        if valid_pair_dist.numel() > 0: # 所有不同候选轨迹之间的平均距离。
            loss["mode_traj_pairwise_dist_mean"] = valid_pair_dist.mean()
            loss["mode_traj_pairwise_dist_min"] = traj_pair_dist.masked_fill(eye, float("inf")).min(dim=-1).values.mean()
        else:
            loss["mode_traj_pairwise_dist_mean"] = zero()
            loss["mode_traj_pairwise_dist_min"] = zero()
    else:
        loss["mode_traj_pairwise_dist_mean"] = zero()
        loss["mode_traj_pairwise_dist_min"] = zero()

    if "mode_feat" in decoder_output:
        mode_feat = decoder_output["mode_feat"]                        # [B, M, D]
        mode_feat = F.normalize(mode_feat, dim=-1)
        feat_sim = torch.matmul(mode_feat, mode_feat.transpose(1, 2)) # [B, M, M]
        eye = torch.eye(feat_sim.shape[-1], device=device, dtype=torch.bool).unsqueeze(0)

        valid_feat_sim = feat_sim.masked_select(~eye)
        if valid_feat_sim.numel() > 0:
            loss["mode_feat_cos_sim_mean"] = valid_feat_sim.mean()
            loss["mode_feat_cos_sim_max"] = feat_sim.masked_fill(eye, -1.0).max(dim=-1).values.mean()
        else:
            loss["mode_feat_cos_sim_mean"] = zero()
            loss["mode_feat_cos_sim_max"] = zero()
    else:
        loss["mode_feat_cos_sim_mean"] = zero()
        loss["mode_feat_cos_sim_max"] = zero()

    # optional hybrid position-space loss for logging / compatibility
    pred_v = norm.inverse(pred_ego_norm)
    pred_x = detached_integral(pred_v[..., :2], detach_window_size=10)

    loss["ego_planning_hybrid_loss"] = torch.sum(
        (pred_x - ego_future[..., :2]) ** 2,
        dim=-1
    ).mean()

    assert not torch.isnan(loss["ego_planning_loss"]).any(), "loss cannot be nan"

    return loss, decoder_output
