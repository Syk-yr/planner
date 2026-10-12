"""Checkpoint-compatible score heads for the four-switch SegModeDecoder25.

All original trainable layers/names/shapes are retained. No extra source file
or new scorer option is required. Existing train_scorer/scorer_type stay valid.
Only seg25_use_multimode is read here (default True); M=1 bypasses the head in
eval, and single-candidate scorer training is rejected because it has no task.
Metric labels, explicit scene padding and model-vs-teacher indices are fixed
without changing the checkpoint schema. PDM/safety labels remain the supplied
approximate proxy definitions, not official simulator metrics.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import torch
import torch.nn.functional as F


def _safe_std_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Per-scene normalization for candidate scores.
    x: [B, M]
    """
    return (x - x.mean(dim=1, keepdim=True)) / x.std(dim=1, keepdim=True, unbiased=False).clamp_min(eps)


def _flatten_valid_points(poly: torch.Tensor):
    """
    poly: [B, N, P, D]
    return:
        pts:   [B, N*P, 2]
        valid: [B, N*P]
    """
    pts = poly[..., :2].reshape(poly.shape[0], -1, 2)
    valid = torch.any(pts.abs() > 1e-6, dim=-1)
    return pts, valid


def _masked_min_cdist_chunked(
    query: torch.Tensor,
    points: torch.Tensor,
    valid: torch.Tensor,
    chunk_b: int = 64,
):
    """
    Fast memory-safe batched min distance.

    query:  [B, Q, 2]
    points: [B, N, 2]
    valid:  [B, N], True means valid

    return:
        min_dist: [B, Q]
    """
    B, Q, _ = query.shape
    outs = []

    for s in range(0, B, chunk_b):
        e = min(s + chunk_b, B)

        q = query[s:e]       # [b, Q, 2]
        p = points[s:e]      # [b, N, 2]
        v = valid[s:e]       # [b, N]

        d = torch.cdist(q, p, p=2)  # [b, Q, N]
        d = d.masked_fill(~v[:, None, :], 1e4)
        outs.append(d.min(dim=-1).values)

    return torch.cat(outs, dim=0)


def _fast_comfort_score(pred: torch.Tensor, dt: float = 0.1):
    """
    pred: [B, M, T, 4] = x, y, cos, sin
    return:
        comfort: [B, M], smooth score in [0, 1]
    """
    xy = pred[..., :2]
    yaw = torch.atan2(pred[..., 3], pred[..., 2])

    vel = (xy[..., 1:, :] - xy[..., :-1, :]) / dt                 # [B, M, T-1, 2]
    speed = vel.norm(dim=-1).clamp_min(1e-3)

    acc = (vel[..., 1:, :] - vel[..., :-1, :]) / dt               # [B, M, T-2, 2]
    jerk = (acc[..., 1:, :] - acc[..., :-1, :]) / dt              # [B, M, T-3, 2]

    yaw_diff = torch.atan2(
        torch.sin(yaw[..., 1:] - yaw[..., :-1]),
        torch.cos(yaw[..., 1:] - yaw[..., :-1]),
    )
    yaw_rate = yaw_diff / dt                                      # [B, M, T-1]
    yaw_acc = (yaw_rate[..., 1:] - yaw_rate[..., :-1]) / dt       # [B, M, T-2]

    max_acc = acc.norm(dim=-1).amax(dim=-1) if acc.shape[-2] > 0 else torch.zeros_like(speed[..., 0])
    max_jerk = jerk.norm(dim=-1).amax(dim=-1) if jerk.shape[-2] > 0 else torch.zeros_like(speed[..., 0])
    max_yaw_rate = yaw_rate.abs().amax(dim=-1)
    max_yaw_acc = yaw_acc.abs().amax(dim=-1) if yaw_acc.shape[-1] > 0 else torch.zeros_like(speed[..., 0])

    # Smooth comfort proxy. Larger is better.
    acc_score = torch.sigmoid((5.0 - max_acc) / 1.0)
    jerk_score = torch.sigmoid((10.0 - max_jerk) / 2.0)
    yaw_rate_score = torch.sigmoid((1.0 - max_yaw_rate) / 0.2)
    yaw_acc_score = torch.sigmoid((2.0 - max_yaw_acc) / 0.5)

    comfort = acc_score * jerk_score * yaw_rate_score * yaw_acc_score
    return comfort.clamp(0.0, 1.0)


def build_fast_pdm_soft_label(
    pred_world_all: torch.Tensor,
    raw_inputs: Dict[str, torch.Tensor],
    label_tau: float = 0.1,
    query_stride: int = 5,
    chunk_b: int = 64,
    route_sigma: float = 3.0,
    lane_sigma: float = 4.0,
    collision_dist: float = 2.5,
    ttc_dist: float = 4.0,
    dt: float = 0.1,
):
    """
    Fast PDM-proxy label for mode scorer.

    pred_world_all:
        [B, M, T, 4], local metric xycs, from decoder_output["prediction_all"].

    raw_inputs:
        raw, unnormalized tensors saved before ObservationNormalizer.

    return:
        q:              [B, M], soft label
        best_idx:       [B]
        teacher_score:  [B, M], larger is better
        logs:           dict
    """
    device = pred_world_all.device
    dtype = pred_world_all.dtype

    B, M, T, _ = pred_world_all.shape

    # -----------------------------------------------------
    # 1. Subsample trajectory points for fast label
    # -----------------------------------------------------
    idcs = torch.arange(0, T, int(max(query_stride, 1)), device=device)
    if idcs[-1] != T - 1:
        idcs = torch.cat([idcs, torch.tensor([T - 1], device=device)])

    pred_q = pred_world_all[:, :, idcs, :2]          # [B, M, Q, 2]
    Q = pred_q.shape[2]
    pred_q_flat = pred_q.reshape(B, M * Q, 2)        # [B, M*Q, 2]

    # -----------------------------------------------------
    # 2. Route distance score
    # -----------------------------------------------------
    route_lanes = raw_inputs["route_lanes"].to(device=device, dtype=dtype)
    route_pts, route_valid = _flatten_valid_points(route_lanes)

    route_dist = _masked_min_cdist_chunked(
        query=pred_q_flat,
        points=route_pts,
        valid=route_valid,
        chunk_b=chunk_b,
    ).view(B, M, Q)

    route_mean = route_dist.mean(dim=-1)             # [B, M]
    route_final = route_dist[..., -1]                # [B, M]
    route_score = torch.exp(-route_mean / max(route_sigma, 1e-6))

    # -----------------------------------------------------
    # 3. Lane/drivable proxy
    # -----------------------------------------------------
    if "lanes" in raw_inputs and raw_inputs["lanes"] is not None:
        lanes = raw_inputs["lanes"].to(device=device, dtype=dtype)
        lane_pts, lane_valid = _flatten_valid_points(lanes)

        lane_dist = _masked_min_cdist_chunked(
            query=pred_q_flat,
            points=lane_pts,
            valid=lane_valid,
            chunk_b=chunk_b,
        ).view(B, M, Q)

        lane_mean = lane_dist.mean(dim=-1)
        lane_max = lane_dist.max(dim=-1).values
        drivable_score = torch.exp(-lane_mean / max(lane_sigma, 1e-6))
    else:
        lane_mean = route_mean
        lane_max = route_dist.max(dim=-1).values
        drivable_score = route_score

    # -----------------------------------------------------
    # 4. Progress proxy
    # Local frame: x usually points forward.
    # This is deliberately fast. For turning cases, route_score keeps it bounded.
    # -----------------------------------------------------
    progress_raw = pred_world_all[:, :, -1, 0] - pred_world_all[:, :, 0, 0]
    progress_raw = progress_raw.clamp_min(0.0)

    max_progress = progress_raw.max(dim=1, keepdim=True).values
    progress_score = torch.where(
        max_progress > 0.1,
        progress_raw / max_progress.clamp_min(1e-6),
        torch.ones_like(progress_raw),
    )

    # -----------------------------------------------------
    # 5. Dynamic neighbor TTC / collision proxy
    # Use future neighbors if available. This is a privileged teacher label,
    # not scorer input.
    # -----------------------------------------------------
    neighbors_future = None
    for k in ["neighbors_future", "neighbors_future_gt", "neighbor_agents_future"]:
        if k in raw_inputs:
            neighbors_future = raw_inputs[k]
            break

    if neighbors_future is not None:
        nf = neighbors_future.to(device=device, dtype=dtype)

        # nf: [B, N, Tn, 4]
        Tn = min(T, nf.shape[2])
        idcs_dyn = idcs[idcs < Tn]

        if idcs_dyn.numel() == 0:
            collision_score = torch.ones(B, M, device=device, dtype=dtype)
            ttc_score = torch.ones(B, M, device=device, dtype=dtype)
            min_neighbor_dist = torch.full((B, M), 1e4, device=device, dtype=dtype)
        else:
            pred_dyn = pred_world_all[:, :, idcs_dyn, :2]         # [B, M, Qd, 2]
            nei_dyn = nf[:, :, idcs_dyn, :2]                     # [B, N, Qd, 2]

            nei_valid = torch.any(nei_dyn.abs() > 1e-6, dim=-1)  # [B, N, Qd]

            # Above permute shape check is easy to get wrong, so use safer construction:
            # pred_dyn: [B, M, Qd, 1, 2]
            # nei_dyn_t: [B, 1, Qd, N, 2]
            nei_dyn_t = nei_dyn.permute(0, 2, 1, 3)              # [B, Qd, N, 2]
            d_dyn = torch.norm(
                pred_dyn[:, :, :, None, :] - nei_dyn_t[:, None, :, :, :],
                dim=-1,
            )                                                   # [B, M, Qd, N]

            valid_dyn = nei_valid.permute(0, 2, 1)               # [B, Qd, N]
            d_dyn = d_dyn.masked_fill(~valid_dyn[:, None, :, :], 1e4)

            min_neighbor_dist = d_dyn.amin(dim=(-1, -2))          # [B, M]

            collision_score = torch.sigmoid((min_neighbor_dist - collision_dist) / 0.5).clamp(0.0, 1.0)
            ttc_score = torch.sigmoid((min_neighbor_dist - ttc_dist) / 0.8).clamp(0.0, 1.0)
    else:
        min_neighbor_dist = torch.full((B, M), 1e4, device=device, dtype=dtype)
        collision_score = torch.ones(B, M, device=device, dtype=dtype)
        ttc_score = torch.ones(B, M, device=device, dtype=dtype)

    # -----------------------------------------------------
    # 6. Comfort proxy
    # -----------------------------------------------------
    comfort_score = _fast_comfort_score(pred_world_all, dt=dt)

    # -----------------------------------------------------
    # 7. Final PDM-proxy score
    # -----------------------------------------------------
    # Multiplicative feasibility.
    # Keep it soft; do not kill all labels too easily.
    feasible = collision_score * route_score * drivable_score

    weighted = (
        5.0 * progress_score
        + 5.0 * ttc_score
        + 2.0 * comfort_score
    ) / 12.0

    teacher_score = (feasible * weighted).clamp(0.0, 1.0)         # [B, M]

    # -----------------------------------------------------
    # 8. Convert to soft label
    # -----------------------------------------------------
    best_idx = teacher_score.argmax(dim=1)

    score_norm = _safe_std_norm(teacher_score)
    q = torch.softmax(score_norm / max(float(label_tau), 1e-6), dim=1)

    logs = {
        "pdm_label_score_mean": teacher_score.mean().detach(),
        "pdm_label_score_max": teacher_score.max(dim=1).values.mean().detach(),
        "pdm_label_score_min": teacher_score.min(dim=1).values.mean().detach(),
        "pdm_label_entropy": (-(q * q.clamp_min(1e-8).log()).sum(dim=1)).mean().detach(),
        "pdm_label_best_idx_mean": best_idx.float().mean().detach(),

        "pdm_label_route_mean": route_mean.mean().detach(),
        "pdm_label_route_final": route_final.mean().detach(),
        "pdm_label_lane_mean": lane_mean.mean().detach(),
        "pdm_label_lane_max": lane_max.mean().detach(),
        "pdm_label_progress": progress_score.mean().detach(),
        "pdm_label_ttc": ttc_score.mean().detach(),
        "pdm_label_no_collision": collision_score.mean().detach(),
        "pdm_label_min_neighbor_dist": min_neighbor_dist.clamp(max=50.0).mean().detach(),
        "pdm_label_comfort": comfort_score.mean().detach(),
    }

    return q.detach(), best_idx.detach(), teacher_score.detach(), logs

def pdm_soft_scorer_loss(logits, q, best_idx):
    """
    logits: [B, M], larger is better
    q:      [B, M], soft label from fast PDM-proxy
    """
    log_p = F.log_softmax(logits, dim=-1)

    loss_kl = F.kl_div(log_p, q, reduction="batchmean")
    loss_ce = F.cross_entropy(logits, best_idx)

    loss = loss_kl + loss_ce

    pred_idx = logits.argmax(dim=1)
    acc = (pred_idx == best_idx).float().mean()

    logs = {
        "loss_pdm_scorer_kl": loss_kl.detach(),
        "loss_pdm_scorer_ce": loss_ce.detach(),
        "pdm_scorer_top1_acc": acc.detach(),
        "pdm_scorer_logit_mean": logits.mean().detach(),
        "pdm_scorer_logit_std": logits.std(unbiased=False).detach(),
    }

    return loss, logs


def build_gt_soft_label(
    pred_all: torch.Tensor,
    gt: torch.Tensor,
    eval_len: int,
    label_temp: float,
):
    """
    pred_all: [B, M, T, 4] = x, y, cos, sin
    gt:       [B, T, 4] = x, y, cos, sin
    """
    B, M, T, D = pred_all.shape
    L = min(int(eval_len), T, gt.shape[1])

    pred = pred_all[:, :, :L]
    gt_l = gt[:, :L]

    pred_xy = pred[..., :2]
    gt_xy = gt_l[:, None, :, :2]

    ade = torch.norm(pred_xy - gt_xy, dim=-1).mean(dim=-1)
    fde = torch.norm(pred_xy[:, :, -1] - gt_xy[:, :, -1], dim=-1)

    pred_yaw = torch.atan2(pred[..., 3], pred[..., 2])
    gt_yaw = torch.atan2(gt_l[..., 3], gt_l[..., 2])

    yaw_err = 1.0 - torch.cos(pred_yaw - gt_yaw[:, None])
    yaw_err = yaw_err.mean(dim=-1)

    dist = ade + fde + yaw_err

    q = torch.softmax(-dist / max(float(label_temp), 1e-6), dim=-1)
    best_idx = dist.argmin(dim=-1)

    logs = {
        "scorer_label_ade_min": ade.min(dim=1).values.mean().detach(),
        "scorer_label_fde_min": fde.min(dim=1).values.mean().detach(),
        "scorer_label_yaw_min": yaw_err.min(dim=1).values.mean().detach(),
        "scorer_label_dist_min": dist.min(dim=1).values.mean().detach(),
        "scorer_label_entropy": (-(q * q.clamp_min(1e-8).log()).sum(dim=1)).mean().detach(),
    }

    return q.detach(), best_idx.detach(), dist.detach(), logs


def gt_soft_scorer_loss(logits, q, best_idx):
    log_p = F.log_softmax(logits, dim=-1)

    loss_kl = F.kl_div(log_p, q, reduction="batchmean")
    loss_ce = F.cross_entropy(logits, best_idx)

    loss = loss_kl + loss_ce

    pred_idx = logits.argmax(dim=1)
    acc = (pred_idx == best_idx).float().mean()

    logs = {
        "loss_scorer_kl": loss_kl.detach(),
        "loss_scorer_ce": loss_ce.detach(),
        "scorer_top1_acc": acc.detach(),
        "scorer_logit_mean": logits.mean().detach(),
        "scorer_logit_std": logits.std(unbiased=False).detach(),
    }

    return loss, logs


EGO_WIDTH = 2.297
EGO_LENGTH = 5.176
COG_TO_REAR = 1.67


def _normalize_xy(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _xycs_to_yaw(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(x[..., 3], x[..., 2])


def _box_clearance_in_ego_frame(
    ego_center: torch.Tensor,
    ego_cs: torch.Tensor,
    obj_center: torch.Tensor,
    obj_lw: torch.Tensor,
):
    """
    Approximate signed clearance between ego box and object boxes.

    The object is conservatively projected into ego's frame. Negative values
    mean overlap; positive values are approximate meters of clearance.
    """
    ego_cs = _normalize_xy(ego_cs)
    x_axis = ego_cs
    y_axis = torch.stack([-ego_cs[..., 1], ego_cs[..., 0]], dim=-1)

    rel = obj_center - ego_center
    rel_lon = (rel * x_axis).sum(dim=-1).abs()
    rel_lat = (rel * y_axis).sum(dim=-1).abs()

    obj_len = obj_lw[..., 0].clamp_min(0.1)
    obj_width = obj_lw[..., 1].clamp_min(0.1)

    gap_lon = rel_lon - 0.5 * (EGO_LENGTH + obj_len)
    gap_lat = rel_lat - 0.5 * (EGO_WIDTH + obj_width)

    outside = torch.sqrt(gap_lon.clamp_min(0.0).square() + gap_lat.clamp_min(0.0).square())
    inside = torch.minimum(torch.maximum(gap_lon, gap_lat), torch.zeros_like(gap_lon))
    return outside + inside


def _candidate_dynamic_clearance(
    pred_world_all: torch.Tensor,
    raw_inputs: Dict[str, torch.Tensor],
):
    device = pred_world_all.device
    dtype = pred_world_all.dtype
    B, M, T, _ = pred_world_all.shape

    neighbors_future = None
    for key in ["neighbors_future", "neighbors_future_gt", "neighbor_agents_future"]:
        if key in raw_inputs:
            neighbors_future = raw_inputs[key]
            break

    if neighbors_future is None or "neighbor_agents_past" not in raw_inputs:
        return torch.full((B, M), 1e4, device=device, dtype=dtype)

    nf = neighbors_future.to(device=device, dtype=dtype)
    past = raw_inputs["neighbor_agents_past"].to(device=device, dtype=dtype)
    if nf.ndim != 4 or past.ndim != 4:
        return torch.full((B, M), 1e4, device=device, dtype=dtype)

    N = min(nf.shape[1], past.shape[1])
    L = min(T, nf.shape[2])
    if N == 0 or L == 0:
        return torch.full((B, M), 1e4, device=device, dtype=dtype)

    pred = pred_world_all[:, :, :L]
    ego_cs = _normalize_xy(pred[..., 2:4])
    ego_center = pred[..., :2] + ego_cs * COG_TO_REAR

    nf = nf[:, :N, :L]
    obj_center = nf[..., :2]
    obj_cs_valid = nf[..., 2:4].norm(dim=-1, keepdim=True) > 1e-3
    past_current = past[:, :N, -1]
    past_cs = past_current[:, :, None, 2:4].expand(-1, -1, L, -1)
    obj_cs = torch.where(obj_cs_valid, nf[..., 2:4], past_cs)
    del obj_cs  # heading is not used by the ego-frame approximation.

    obj_lw = past_current[..., [7, 6]].clamp_min(0.1)[:, :, None, :].expand(-1, -1, L, -1)

    valid_future = torch.any(nf[..., :2].abs() > 1e-6, dim=-1)
    valid_past = torch.any(past_current[..., :8].abs() > 1e-6, dim=-1)
    valid = valid_future & valid_past[:, :, None]

    clearance = _box_clearance_in_ego_frame(
        ego_center=ego_center[:, :, None, :, :],
        ego_cs=ego_cs[:, :, None, :, :],
        obj_center=obj_center[:, None, :, :, :],
        obj_lw=obj_lw[:, None, :, :, :],
    )
    clearance = clearance.masked_fill(~valid[:, None, :, :], 1e4)
    return clearance.amin(dim=(-1, -2))


def _candidate_static_clearance(
    pred_world_all: torch.Tensor,
    raw_inputs: Dict[str, torch.Tensor],
):
    device = pred_world_all.device
    dtype = pred_world_all.dtype
    B, M, T, _ = pred_world_all.shape

    if "static_objects" not in raw_inputs:
        return torch.full((B, M), 1e4, device=device, dtype=dtype)

    static = raw_inputs["static_objects"].to(device=device, dtype=dtype)
    if static.ndim != 3 or static.shape[1] == 0:
        return torch.full((B, M), 1e4, device=device, dtype=dtype)

    pred = pred_world_all
    ego_cs = _normalize_xy(pred[..., 2:4])
    ego_center = pred[..., :2] + ego_cs * COG_TO_REAR

    obj_center = static[..., :2][:, :, None, :].expand(-1, -1, T, -1)
    obj_lw = static[..., [5, 4]].clamp_min(0.1)[:, :, None, :].expand(-1, -1, T, -1)
    valid = torch.any(static[..., :6].abs() > 1e-6, dim=-1)

    clearance = _box_clearance_in_ego_frame(
        ego_center=ego_center[:, :, None, :, :],
        ego_cs=ego_cs[:, :, None, :, :],
        obj_center=obj_center[:, None, :, :, :],
        obj_lw=obj_lw[:, None, :, :, :],
    )
    clearance = clearance.masked_fill(~valid[:, None, :, None], 1e4)
    return clearance.amin(dim=(-1, -2))


def _candidate_map_distances(
    pred_world_all: torch.Tensor,
    raw_inputs: Dict[str, torch.Tensor],
    chunk_b: int = 64,
):
    device = pred_world_all.device
    dtype = pred_world_all.dtype
    B, M, T, _ = pred_world_all.shape
    query = pred_world_all[..., :2].reshape(B, M * T, 2)

    def dist_to(key: str):
        if key not in raw_inputs or raw_inputs[key] is None:
            dist = torch.full((B, M, T), 1e4, device=device, dtype=dtype)
            return dist.mean(dim=-1), dist.max(dim=-1).values

        poly = raw_inputs[key].to(device=device, dtype=dtype)
        pts, valid = _flatten_valid_points(poly)
        dist = _masked_min_cdist_chunked(query, pts, valid, chunk_b=chunk_b).view(B, M, T)
        return dist.mean(dim=-1), dist.max(dim=-1).values

    route_mean, route_max = dist_to("route_lanes")
    lane_mean, lane_max = dist_to("lanes")
    return route_mean, route_max, lane_mean, lane_max


def _candidate_comfort_violation(pred_world_all: torch.Tensor, dt: float = 0.1):
    B, M, T, _ = pred_world_all.shape
    if T < 4:
        return pred_world_all.new_zeros(B, M), {}

    xy = pred_world_all[..., :2]
    yaw = _xycs_to_yaw(pred_world_all)

    vel = (xy[..., 1:, :] - xy[..., :-1, :]) / dt
    acc = (vel[..., 1:, :] - vel[..., :-1, :]) / dt
    jerk = (acc[..., 1:, :] - acc[..., :-1, :]) / dt

    yaw_diff = torch.atan2(
        torch.sin(yaw[..., 1:] - yaw[..., :-1]),
        torch.cos(yaw[..., 1:] - yaw[..., :-1]),
    )
    yaw_rate = yaw_diff / dt
    yaw_acc = (yaw_rate[..., 1:] - yaw_rate[..., :-1]) / dt

    max_acc = acc.norm(dim=-1).amax(dim=-1)
    max_jerk = jerk.norm(dim=-1).amax(dim=-1)
    max_yaw_rate = yaw_rate.abs().amax(dim=-1)
    max_yaw_acc = yaw_acc.abs().amax(dim=-1)

    violation = (
        F.relu(max_acc - 5.0) / 5.0
        + F.relu(max_jerk - 10.0) / 10.0
        + F.relu(max_yaw_rate - 1.0) / 1.0
        + F.relu(max_yaw_acc - 2.0) / 2.0
    )

    logs = {
        "safety_label_max_acc": max_acc.mean().detach(),
        "safety_label_max_jerk": max_jerk.mean().detach(),
        "safety_label_max_yaw_rate": max_yaw_rate.mean().detach(),
        "safety_label_max_yaw_acc": max_yaw_acc.mean().detach(),
    }
    return violation, logs


def build_safety_gated_soft_label(
    pred_world_all: torch.Tensor,
    gt_world: torch.Tensor,
    raw_inputs: Dict[str, torch.Tensor],
    label_temp: float = 0.8,
    chunk_b: int = 64,
    dt: float = 0.1,
    dynamic_collision_margin: float = 0.2,
    static_collision_margin: float = 0.2,
    dynamic_soft_margin: float = 2.0,
    static_soft_margin: float = 1.0,
    lane_hard_max: float = 6.0,
    route_hard_mean: float = 8.0,
    route_soft_mean: float = 3.0,
    lane_soft_max: float = 4.5,
    safety_cost_weight: float = 20.0,
    route_cost_weight: float = 1.0,
    comfort_cost_weight: float = 1.0,
    unsafe_cost: float = 100.0,
):
    """
    GT-anchored label with safety and reasonableness gating.

    Selection rule:
      1. Prefer candidates that pass collision/map gates.
      2. Among safe candidates, choose the closest-to-GT trajectory.
      3. If no candidate is safe, fall back to the lowest total penalty.
    """
    B, M, T, _ = pred_world_all.shape
    L = min(T, gt_world.shape[1])
    pred = pred_world_all[:, :, :L]
    gt = gt_world[:, :L]

    pred_xy = pred[..., :2]
    gt_xy = gt[:, None, :, :2]
    ade = torch.norm(pred_xy - gt_xy, dim=-1).mean(dim=-1)
    fde = torch.norm(pred_xy[:, :, -1] - gt_xy[:, :, -1], dim=-1)

    yaw_err = 1.0 - torch.cos(_xycs_to_yaw(pred) - _xycs_to_yaw(gt)[:, None])
    yaw_err = yaw_err.mean(dim=-1)
    gt_cost = ade + fde + 0.5 * yaw_err

    dyn_clearance = _candidate_dynamic_clearance(pred_world_all, raw_inputs)
    static_clearance = _candidate_static_clearance(pred_world_all, raw_inputs)
    route_mean, route_max, lane_mean, lane_max = _candidate_map_distances(
        pred_world_all, raw_inputs, chunk_b=chunk_b
    )
    comfort_violation, comfort_logs = _candidate_comfort_violation(pred_world_all, dt=dt)

    dyn_penalty = F.relu(dynamic_soft_margin - dyn_clearance) / max(dynamic_soft_margin, 1e-6)
    static_penalty = F.relu(static_soft_margin - static_clearance) / max(static_soft_margin, 1e-6)
    route_penalty = (
        F.relu(route_mean - route_soft_mean) / max(route_soft_mean, 1e-6)
        + F.relu(lane_max - lane_soft_max) / max(lane_soft_max, 1e-6)
    )

    total_cost = (
        gt_cost
        + safety_cost_weight * (dyn_penalty + static_penalty)
        + route_cost_weight * route_penalty
        + comfort_cost_weight * comfort_violation
    )

    safe_mask = (
        (dyn_clearance > dynamic_collision_margin)
        & (static_clearance > static_collision_margin)
        & (lane_max < lane_hard_max)
        & (route_mean < route_hard_mean)
    )
    safe_any = safe_mask.any(dim=1, keepdim=True)
    gated_cost = torch.where(
        safe_any & (~safe_mask),
        total_cost + float(unsafe_cost),
        total_cost,
    )

    best_idx = gated_cost.argmin(dim=1)
    q = torch.softmax(-gated_cost / max(float(label_temp), 1e-6), dim=1)

    logs = {
        "safety_label_cost_min": gated_cost.min(dim=1).values.mean().detach(),
        "safety_label_gt_cost_min": gt_cost.min(dim=1).values.mean().detach(),
        "safety_label_entropy": (-(q * q.clamp_min(1e-8).log()).sum(dim=1)).mean().detach(),
        "safety_label_safe_ratio": safe_mask.float().mean().detach(),
        "safety_label_safe_any": safe_any.float().mean().detach(),
        "safety_label_best_idx_mean": best_idx.float().mean().detach(),
        "safety_label_dyn_clearance_min": dyn_clearance.min(dim=1).values.mean().detach(),
        "safety_label_static_clearance_min": static_clearance.min(dim=1).values.mean().detach(),
        "safety_label_route_mean": route_mean.mean().detach(),
        "safety_label_route_max": route_max.mean().detach(),
        "safety_label_lane_mean": lane_mean.mean().detach(),
        "safety_label_lane_max": lane_max.mean().detach(),
        "safety_label_comfort_violation": comfort_violation.mean().detach(),
        **comfort_logs,
    }

    return q.detach(), best_idx.detach(), gated_cost.detach(), logs


def _setup_scorer25(owner, config):
    # Plain attributes only: no additional checkpoint keys or parameters.
    value = getattr(config, "seg25_use_multimode", True)
    if not isinstance(value, bool):
        raise TypeError("seg25_use_multimode must be a bool")
    owner.seg25_use_multimode = value
    object.__setattr__(owner, "_normalizer25", getattr(config, "state_normalizer", None))
    if bool(getattr(config, "train_scorer", False)) and (
            not value or int(getattr(config, "num_modes", 2)) == 1):
        raise ValueError("A single candidate has no ranking task. Use the existing --train_scorer False.")


@torch.no_grad()
def _metric25(trajectory, normalizer):
    shape = trajectory.shape
    with torch.autocast(device_type=trajectory.device.type, enabled=False):
        state = normalizer.inverse(trajectory.detach().float().reshape(-1, shape[-2], 4))
        return torch.cat((state[..., :2].cumsum(-2), state[..., 2:4]), -1).reshape(shape)


@torch.no_grad()
def _world25(owner, inputs, normalized):
    world = inputs.get("prediction_all_world")
    if world is None and owner._normalizer25 is not None:
        world = _metric25(normalized, owner._normalizer25)
    if world is None:
        # Existing inference interface. Updated decoder always provides the
        # unambiguous prediction_all_world field, including during training.
        world = inputs.get("prediction_all")
    if world is not None:
        if world.shape != normalized.shape:
            raise ValueError("Metric and normalized candidate shapes must agree")
        world = world.detach()
    return world


@torch.no_grad()
def _gt_label25(owner, inputs, pred, world, gt_norm, temperature):
    target_world = inputs.get("target_world")
    if target_world is not None:
        if world is None:
            raise ValueError("Metric GT requires metric candidates")
        candidate, target = world, target_world.detach()
    elif owner._normalizer25 is not None and gt_norm is not None:
        candidate, target = world, _metric25(gt_norm, owner._normalizer25)
    elif gt_norm is not None:
        # Legacy callers without a normalizer retain their original units.
        candidate, target = pred, gt_norm.detach()
    else:
        raise ValueError("GT labels require gt_norm or target_world")
    if target.shape[0] != pred.shape[0] or target.shape[1] < pred.shape[2]:
        raise ValueError("GT must cover the complete candidate horizon")
    return build_gt_soft_label(candidate, target, pred.shape[2], temperature)


def _selected25(pred, world, logits):
    choice = logits.argmax(dim=1)
    batch = torch.arange(pred.shape[0], device=pred.device)
    selected = (world if world is not None else pred)[batch, choice]
    return {
        "candidate_scores": logits,
        "candidate_probs": torch.softmax(logits, dim=1),
        "scorer_best_idx": choice, "best_idx": choice,
        "prediction": selected, "prediction_scorer_best": selected,
        "prediction_rerank": selected,
        "prediction_scorer_best_norm": pred[batch, choice],
        "scorer_logit_mean": logits.detach().mean(),
        "scorer_logit_std": logits.detach().std(unbiased=False),
        "scorer_best_idx_mean": choice.float().mean().detach(),
    }


def _forward_scorer25(owner, inputs, kind, gt_norm=None, raw_inputs_for_pdm=None):
    pred = inputs["pred_all"].detach()
    if pred.ndim != 4 or pred.shape[-1] != 4 or pred.shape[1] < 1:
        raise ValueError("pred_all must be [B,M,T,4], M>=1")
    if not owner.seg25_use_multimode and pred.shape[1] != 1:
        raise ValueError("multimode=False requires the updated SegModeDecoder25 to output M=1")
    world = _world25(owner, inputs, pred)
    if pred.shape[1] == 1:
        # Bypass ALL scorer layers and labels. No fake zero-loss training:
        # AdamW weight decay / DDP make that an unsafe way to 'skip' optimization.
        if owner.training:
            raise ValueError("Single-candidate scoring is inference-only; use --train_scorer False and scorer.eval().")
        if world is None:
            raise ValueError("Single-candidate inference needs metric trajectories")
        outputs = _selected25(pred, world, pred.new_zeros(pred.shape[0], 1))
        outputs["scorer_bypassed"] = pred.new_tensor(1.)
        return outputs

    scene = inputs["scorer_scene_tokens"].detach()
    route = inputs.get("scorer_route_ctx")
    route = route.detach() if route is not None else None
    padding = inputs.get("scorer_scene_padding_mask")
    valid = None if padding is None else ~padding.to(device=scene.device, dtype=torch.bool)
    logits, aux = owner.mode_scorer(anchor_traj=pred, fused_tokens=scene,
                                   route_ctx=route, scene_valid=valid)
    outputs = _selected25(pred, world, logits)
    if isinstance(aux, dict):
        outputs.update(aux)
    # GT passed to eval is always ignored.
    if not owner.training:
        if world is None:
            raise ValueError("Scorer inference needs metric trajectories")
        return outputs

    label_logs = {}
    if kind == "safety":
        if world is None or raw_inputs_for_pdm is None:
            raise ValueError("Safety scorer training needs metric candidates and raw scene inputs")
        target = raw_inputs_for_pdm.get("ego_future_gt")
        if target is None:
            target = inputs.get("target_world")
        if target is None and gt_norm is not None and owner._normalizer25 is not None:
            target = _metric25(gt_norm, owner._normalizer25)
        if target is None or target.shape[1] < pred.shape[2]:
            raise ValueError("Safety GT must cover the complete candidate horizon")
        with torch.no_grad():
            q, teacher, cost, label_logs = build_safety_gated_soft_label(
                pred_world_all=world, gt_world=target.detach().to(world),
                raw_inputs=raw_inputs_for_pdm, label_temp=owner.label_temp,
                chunk_b=owner.chunk_b,
                dynamic_collision_margin=owner.dynamic_collision_margin,
                static_collision_margin=owner.static_collision_margin,
                dynamic_soft_margin=owner.dynamic_soft_margin,
                static_soft_margin=owner.static_soft_margin,
                lane_hard_max=owner.lane_hard_max, route_hard_mean=owner.route_hard_mean,
                route_soft_mean=owner.route_soft_mean, lane_soft_max=owner.lane_soft_max,
                safety_cost_weight=owner.safety_cost_weight,
                route_cost_weight=owner.route_cost_weight,
                comfort_cost_weight=owner.comfort_cost_weight, unsafe_cost=owner.unsafe_cost)
        label_logs["safety_label_cost_best"] = cost.gather(1, teacher[:, None]).mean().detach()
    elif kind == "pdm" and raw_inputs_for_pdm is not None:
        if world is None:
            raise ValueError("PDM scorer training needs metric candidates")
        with torch.no_grad():
            q, teacher, _, label_logs = build_fast_pdm_soft_label(
                pred_world_all=world, raw_inputs=raw_inputs_for_pdm,
                label_tau=owner.pdm_label_tau, query_stride=owner.pdm_query_stride,
                chunk_b=owner.pdm_chunk_b)
        if gt_norm is not None and owner.hybrid_gt_weight > 0:
            q_gt, gt_teacher, _, gt_logs = _gt_label25(owner, inputs, pred, world, gt_norm, owner.gt_label_temp)
            weight = owner.hybrid_gt_weight
            q = (1 - weight) * q + weight * q_gt
            q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
            teacher = q.argmax(dim=1)
            label_logs.update({"hybrid_gt_weight": pred.new_tensor(weight),
                               "gt_label_best_idx_mean": gt_teacher.float().mean(),
                               **{"gt_" + key: value for key, value in gt_logs.items()}})
    else:
        if gt_norm is None and inputs.get("target_world") is None:
            return outputs
        temperature = owner.scorer_label_temp if kind == "gt" else owner.gt_label_temp
        q, teacher, _, label_logs = _gt_label25(owner, inputs, pred, world, gt_norm, temperature)
        if kind == "pdm":
            label_logs["fallback_gt_label"] = pred.new_tensor(1.)

    loss_fn = pdm_soft_scorer_loss if kind == "pdm" else gt_soft_scorer_loss
    loss_raw, scorer_logs = loss_fn(logits.float(), q.float(), teacher)
    if kind == "safety":
        scorer_logs = {key.replace("scorer_", "safety_scorer_"): value for key, value in scorer_logs.items()}
    outputs.update({"loss": owner.scorer_weight * loss_raw,
                    "loss_scorer": owner.scorer_weight * loss_raw,
                    "loss_scorer_raw": loss_raw.detach(),
                    "scorer_eval_len": pred.new_tensor(pred.shape[2]),
                    "scorer_teacher_best_idx": teacher,
                    **label_logs, **scorer_logs})
    return outputs


class Mode_Scorer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.scorer_weight = float(getattr(config, "mode_cls_weight", 0.01))
        self.scorer_label_temp = float(getattr(config, "mode_refine_tau", 0.2))
        self.mode_scorer = AnchorScorerCrossAttn(
                hidden_dim=config.hidden_dim,
                future_len=config.future_len,
                num_heads=max(1, int(config.num_heads // 2)),
                dropout=getattr(config, "decoder_drop_path_rate", 0.0),
            )
        _setup_scorer25(self, config)

    def forward(self, input, gt_norm=None, raw_inputs_for_pdm=None):
        return _forward_scorer25(self, input, 'gt', gt_norm, raw_inputs_for_pdm)


class PDM_Mode_Scorer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.scorer_weight = float(getattr(config, "mode_cls_weight", 0.1))

        self.pdm_label_tau = float(getattr(config, "pdm_label_tau", 0.3))
        self.pdm_query_stride = int(getattr(config, "pdm_query_stride", 5))
        self.pdm_chunk_b = int(getattr(config, "pdm_chunk_b", 64))

        self.hybrid_gt_weight = float(getattr(config, "pdm_hybrid_gt_weight", 0.0))
        self.gt_label_temp = float(getattr(config, "mode_refine_tau", 0.2))

        self.mode_scorer = AnchorScorerCrossAttn(
            hidden_dim=config.hidden_dim,
            future_len=config.future_len,
            num_heads=max(1, int(config.num_heads // 2)),
            dropout=getattr(config, "decoder_drop_path_rate", 0.0),
        )
        _setup_scorer25(self, config)

    def forward(self, input, gt_norm=None, raw_inputs_for_pdm=None):
        return _forward_scorer25(self, input, 'pdm', gt_norm, raw_inputs_for_pdm)


class Safety_Gated_Mode_Scorer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.scorer_weight = float(getattr(config, "mode_cls_weight", 0.1))
        self.state_normalizer = getattr(config, "state_normalizer", None)

        self.label_temp = float(getattr(config, "safety_label_temp", 0.8))
        self.chunk_b = int(getattr(config, "safety_label_chunk_b", 64))
        self.dynamic_collision_margin = float(getattr(config, "safety_dynamic_collision_margin", 0.2))
        self.static_collision_margin = float(getattr(config, "safety_static_collision_margin", 0.2))
        self.dynamic_soft_margin = float(getattr(config, "safety_dynamic_soft_margin", 2.0))
        self.static_soft_margin = float(getattr(config, "safety_static_soft_margin", 1.0))
        self.lane_hard_max = float(getattr(config, "safety_lane_hard_max", 6.0))
        self.route_hard_mean = float(getattr(config, "safety_route_hard_mean", 8.0))
        self.route_soft_mean = float(getattr(config, "safety_route_soft_mean", 3.0))
        self.lane_soft_max = float(getattr(config, "safety_lane_soft_max", 4.5))
        self.safety_cost_weight = float(getattr(config, "safety_cost_weight", 20.0))
        self.route_cost_weight = float(getattr(config, "safety_route_cost_weight", 1.0))
        self.comfort_cost_weight = float(getattr(config, "safety_comfort_cost_weight", 1.0))
        self.unsafe_cost = float(getattr(config, "safety_unsafe_cost", 100.0))

        self.mode_scorer = AnchorScorerCrossAttn(
            hidden_dim=config.hidden_dim,
            future_len=config.future_len,
            num_heads=max(1, int(config.num_heads // 2)),
            dropout=getattr(config, "decoder_drop_path_rate", 0.0),
        )
        _setup_scorer25(self, config)

    def _gt_world_from_norm(self, gt_norm):
        if gt_norm is None or self.state_normalizer is None:
            return None
        return _metric25(gt_norm, self.state_normalizer)

    def forward(self, input, gt_norm=None, raw_inputs_for_pdm=None):
        return _forward_scorer25(self, input, 'safety', gt_norm, raw_inputs_for_pdm)


def masked_mean(x: torch.Tensor, valid: Optional[torch.Tensor], dim: int) -> torch.Tensor:
    """
    x:     [B, N, D]
    valid: [B, N]  (True = valid)
    """
    if valid is None:
        return x.mean(dim=dim)

    w = valid.float().unsqueeze(-1)  # [B, N, 1]
    denom = w.sum(dim=dim).clamp_min(1.0)
    return (x * w).sum(dim=dim) / denom


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class CrossAttnBlock(nn.Module):
    """
    q:  [B, M, D]
    kv: [B, N, D]
    kv_valid: [B, N], True=valid
    """
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: Optional[torch.Tensor],
        kv_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if kv is None or kv.numel() == 0:
            return q

        key_padding_mask = None
        has_valid = None
        if kv_valid is not None:
            kv_valid = kv_valid.to(device=kv.device, dtype=torch.bool)
            has_valid = kv_valid.any(dim=1)
            safe_valid = kv_valid.clone()
            safe_valid[~has_valid, 0] = True
            kv = kv.masked_fill(~kv_valid[..., None], 0.)
            key_padding_mask = ~safe_valid

        qn = self.q_norm(q)
        kvn = self.kv_norm(kv)

        attn_out, _ = self.attn(
            query=qn,
            key=kvn,
            value=kvn,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        if has_valid is not None:
            attn_out = attn_out.masked_fill(~has_valid[:, None, None], 0.)
        q = q + attn_out
        q = q + self.ffn(self.ffn_norm(q))
        return q


class SelfAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm1(x)
        attn_out, _ = self.attn(xn, xn, xn, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class AnchorTrajEncoder(nn.Module):
    def __init__(self, hidden_dim, future_len, dropout=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.future_len = future_len

        self.anchor_in = nn.Linear(4, hidden_dim)
        self.anchor_time_emb = nn.Parameter(
            torch.randn(1, 1, future_len, hidden_dim) * 0.02
        )
        self.anchor_token_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.anchor_pool_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, anchor_traj):
        # anchor_traj: [B, M, T, 4]
        B, M, T, _ = anchor_traj.shape
        x = self.anchor_in(anchor_traj) + self.anchor_time_emb[:, :, :T, :]
        x = self.anchor_token_mlp(x)
        x_mean = x.mean(dim=2)
        x_last = x[:, :, -1, :]
        return self.anchor_pool_proj(torch.cat([x_mean, x_last], dim=-1))

class AnchorScorerCrossAttn(nn.Module):
    def __init__(self, hidden_dim, future_len, num_heads=4, dropout=0.0):
        super().__init__()
        self.anchor_encoder = AnchorTrajEncoder(hidden_dim, future_len, dropout)
        self.scene_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.route_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.anchor_self_block = SelfAttnBlock(hidden_dim, num_heads, dropout)
        self.route_cross_block = CrossAttnBlock(hidden_dim, num_heads, dropout)
        self.scene_cross_block = CrossAttnBlock(hidden_dim, num_heads, dropout)

        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _build_route_tokens(self, route_ctx):
        if route_ctx is None:
            return None, None
        if route_ctx.dim() == 2:
            route_ctx = route_ctx.unsqueeze(1)
        route_tokens = self.route_proj(route_ctx)
        valid = torch.ones(
            route_tokens.shape[:2], dtype=torch.bool, device=route_tokens.device
        )
        return route_tokens, valid

    def forward(self, anchor_traj, fused_tokens, route_ctx=None, scene_valid=None):
        # fused_tokens: [B, N, H]
        x = self.anchor_encoder(anchor_traj)
        x = self.anchor_self_block(x)

        scene_tokens = self.scene_proj(fused_tokens)
        if scene_valid is None:
            scene_valid = torch.ones(scene_tokens.shape[:2], dtype=torch.bool, device=scene_tokens.device)
        elif scene_valid.shape != scene_tokens.shape[:2]:
            raise ValueError("Scorer scene padding mask shape mismatch")
        route_tokens, route_valid = self._build_route_tokens(route_ctx)

        x = self.route_cross_block(x, route_tokens, route_valid)
        x = self.scene_cross_block(x, scene_tokens, scene_valid)

        logits = self.score_head(x).squeeze(-1)
        return logits, {"mode_feat_full": x.detach()}


class AnchorScorerJACrossAttn(nn.Module):
    def __init__(self, hidden_dim, future_len, num_heads=4, dropout=0.0):
        super().__init__()
        self.anchor_encoder = AnchorTrajEncoder(hidden_dim, future_len, dropout)

        self.agent_static_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.lane_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.route_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.anchor_self_block = SelfAttnBlock(hidden_dim, num_heads, dropout)
        self.route_cross_block = CrossAttnBlock(hidden_dim, num_heads, dropout)
        self.scene_cross_block = CrossAttnBlock(hidden_dim, num_heads, dropout)

        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _build_scene_tokens(self, encoder_ctx):
        agent_static_tokens, lane_tokens = encoder_ctx["encodings"]
        agent_static_valid, lane_valid = encoder_ctx["masks"]

        agent_static_tokens = self.agent_static_proj(agent_static_tokens)
        lane_tokens = self.lane_proj(lane_tokens)

        scene_tokens = torch.cat([agent_static_tokens, lane_tokens], dim=1)
        scene_valid = torch.cat([agent_static_valid, lane_valid], dim=1)
        return scene_tokens, scene_valid


    def _build_route_tokens(self, route_ctx):
        if route_ctx is None:
            return None, None
        if route_ctx.dim() == 2:
            route_ctx = route_ctx.unsqueeze(1)
        route_tokens = self.route_proj(route_ctx)
        valid = torch.ones(
            route_tokens.shape[:2], dtype=torch.bool, device=route_tokens.device
        )
        return route_tokens, valid

    def forward(self, anchor_traj, encoder_ctx, route_ctx=None):
        x = self.anchor_encoder(anchor_traj)
        x = self.anchor_self_block(x)

        scene_tokens, scene_valid = self._build_scene_tokens(encoder_ctx)
        route_tokens, route_valid = self._build_route_tokens(route_ctx)

        x = self.route_cross_block(x, route_tokens, route_valid)
        x = self.scene_cross_block(x, scene_tokens, scene_valid)

        logits = self.score_head(x).squeeze(-1)
        return logits, {"mode_feat_full": x.detach()}


class ModeARMReconstructionHead(nn.Module):
    """
    ARM reconstruction head.
    Input:
        pred_candidates: [B, M, T, 4]
        scene_tokens:    [B, N, H]
        scene_mask:      [B, N], True means invalid
    Output:
        final_pred:      [B, T, 4]
        aux:             diagnostic dict
    """

    def __init__(
        self,
        future_len: int,
        state_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_proposals: int,
        dropout: float = 0.0,
        num_layers: int = 3,
    ):
        super().__init__()

        self.future_len = int(future_len)
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_proposals = int(num_proposals)

        in_dim = self.future_len * self.state_dim

        self.traj_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim * 2, hidden_dim, bias=False),
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=max(1, int(num_heads)),
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
        )

        # MeanFuser uses 3 TransformerDecoder layers in ARM.
        self.cross_attn = nn.TransformerDecoder(
            decoder_layer,
            num_layers=int(num_layers),
        )

        self.norm = nn.LayerNorm(hidden_dim)

        # MeanFuser-style: flatten all proposal tokens and reconstruct trajectory.
        self.trajectory_recon = nn.Sequential(
            nn.Linear(self.num_proposals * hidden_dim, hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_dim, bias=False),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.MultiheadAttention):
                for name in ["in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight"]:
                    weight = getattr(m, name, None)
                    if weight is not None:
                        nn.init.normal_(weight, mean=0.0, std=0.02)

                for name in ["in_proj_bias", "bias_k", "bias_v"]:
                    bias = getattr(m, name, None)
                    if bias is not None:
                        nn.init.zeros_(bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.zeros_(m.bias)
                nn.init.ones_(m.weight)

    @staticmethod
    def _sanitize_scene_mask(scene_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if scene_mask is None:
            return None

        scene_mask = scene_mask.bool()

        if scene_mask.dim() != 2:
            raise ValueError(f"scene_mask should be [B, N], got {tuple(scene_mask.shape)}")

        all_invalid = scene_mask.all(dim=1)
        if all_invalid.any():
            scene_mask = scene_mask.clone()
            scene_mask[all_invalid] = False

        return scene_mask

    def forward(
        self,
        pred_cand: torch.Tensor,
        scene_tokens: torch.Tensor,
        scene_mask: Optional[torch.Tensor] = None,
    ):
        B, M, T, D = pred_cand.shape

        if M != self.num_proposals:
            raise ValueError(
                f"ARM num_proposals mismatch: got M={M}, "
                f"expected {self.num_proposals}. "
                f"If you change num_modes/gen_per_label, rebuild ARM head accordingly."
            )

        if T != self.future_len or D != self.state_dim:
            raise ValueError(
                f"pred_candidates shape mismatch: got {tuple(pred_cand.shape)}, "
                f"expected [B, M={self.num_proposals}, T={self.future_len}, D={self.state_dim}]"
            )

        if scene_tokens.dim() != 3:
            raise ValueError(f"scene_tokens should be [B, N, H], got {tuple(scene_tokens.shape)}")

        if scene_tokens.shape[0] != B:
            raise ValueError(
                f"scene_tokens batch mismatch: pred B={B}, scene B={scene_tokens.shape[0]}"
            )

        if scene_tokens.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"scene_tokens hidden mismatch: got H={scene_tokens.shape[-1]}, "
                f"expected H={self.hidden_dim}"
            )

        scene_mask = self._sanitize_scene_mask(scene_mask)

        # [B, M, T*D] -> [B, M, H]
        embedded_vocab = self.traj_encoder(
            pred_cand.reshape(B, M, T * D)
        )

        # MeanFuser-style cross-attention:
        # tgt = trajectory proposal tokens
        # memory = scene/context tokens
        cross_attn_output = self.cross_attn(
            tgt=embedded_vocab,
            memory=scene_tokens,
            memory_key_padding_mask=scene_mask,
        ).contiguous()

        cross_attn_output = self.norm(cross_attn_output)

        # MeanFuser uses embedded_vocab + cross_attn_output.
        fused_vocab = embedded_vocab + cross_attn_output

        final_pred = self.trajectory_recon(
            fused_vocab.reshape(B, M * self.hidden_dim)
        ).view(B, T, D)

        aux = {
            "arm_token_abs": fused_vocab.abs().mean(),
            "arm_output_abs": final_pred.abs().mean(),
        }

        return final_pred, aux

# Both existing main-function names and the versioned import are supported.
Mode_Scorer25 = Mode_Scorer
