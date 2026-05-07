from typing import Dict, Optional

import torch
import torch.nn.functional as F
import math

# =========================================================
# Vehicle constants
# =========================================================
EGO_WIDTH = 2.297
EGO_FRONT_LENGTH = 4.049
EGO_REAR_LENGTH = 1.127
EGO_LENGTH = 5.176
COG_TO_REAR = 1.67


# =========================================================
# PDM weights / thresholds
# =========================================================
PDM_WEIGHT = {
    "progress": 5.0,
    "ttc": 5.0,
    "comfortable": 2.0,
}

PDM_THRESHOLD = {
    "driving_direction_compliance": 2.0,
    "driving_direction_violation": 6.0,
    "stopped_speed": 5e-3,
    "progress_distance": 0.1,
}

# from pdm_comfort_metrics.py
PDM_COMFORT = {
    "max_abs_mag_jerk": 8.37,
    "max_abs_lat_accel": 4.89,
    "max_lon_accel": 2.40,
    "min_lon_accel": -4.05,
    "max_abs_yaw_accel": 1.93,
    "max_abs_lon_jerk": 4.13,
    "max_abs_yaw_rate": 0.95,
}

# tensor-only approximation config
PDM_TENSOR_CFG = {
    "dt": 0.1,
    "collision_inflation": 0.2,
    "collision_margin": 0.5,
    "route_near_threshold": 2.5,
    "drivable_center_threshold": 4.5,
    "ttc_future_idcs": (0, 3, 6, 9),
    "predicted_neighbor_num": 10,
}


# =========================================================
# Basic utils
# =========================================================
def _normalize(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def _angle_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = a - b
    return torch.atan2(torch.sin(d), torch.cos(d))


def _cross_2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _safe_last_frame(x: torch.Tensor) -> torch.Tensor:
    return x[:, :, -1] if x.ndim == 4 else x


def _valid_mask(x: torch.Tensor, dims: int = 4) -> torch.Tensor:
    return torch.any(x[..., :dims] != 0, dim=-1)


# =========================================================
# Route / lane reference
# =========================================================
def _flatten_polyline(poly: torch.Tensor):
    """
    poly: [P, V, D] or similar
    returns:
        pts: [M, 2]
        h:   [M, 2]
        s:   [M]
    """
    valid = torch.any(poly[..., :2] != 0, dim=-1)
    pts = poly[..., :2][valid]

    if pts.shape[0] < 2:
        return None, None, None

    keep = torch.ones(pts.shape[0], dtype=torch.bool, device=pts.device)
    keep[1:] = (pts[1:] - pts[:-1]).norm(dim=-1) > 1e-3
    pts = pts[keep]

    if pts.shape[0] < 2:
        return None, None, None

    h = None
    if poly.shape[-1] >= 4:
        h_raw = poly[..., 2:4][valid][keep]
        if (h_raw.norm(dim=-1) > 1e-3).float().mean() > 0.5:
            h = _normalize(h_raw)

    if h is None:
        tangent = torch.zeros_like(pts)
        tangent[:-1] = pts[1:] - pts[:-1]
        tangent[-1] = tangent[-2]
        bad = tangent.norm(dim=-1) < 1e-6
        if bad.any():
            tangent[bad] = torch.tensor([1.0, 0.0], device=pts.device, dtype=pts.dtype)
        h = _normalize(tangent)

    seg = pts[1:] - pts[:-1]
    s = torch.zeros(pts.shape[0], device=pts.device, dtype=pts.dtype)
    s[1:] = torch.cumsum(seg.norm(dim=-1), dim=0)

    return pts, h, s


def _ordered_route_match(pred_world: torch.Tensor, route_lanes: torch.Tensor):
    """
    pred_world: [B, K, T, 4]  (x, y, cos, sin)
    route_lanes: [B, P, V, D]
    """
    B, K, T, _ = pred_world.shape
    device, dtype = pred_world.device, pred_world.dtype

    pred_xy = pred_world[..., :2]
    pred_h = _normalize(pred_world[..., 2:4])

    route_mean = torch.full((B, K), 1e3, device=device, dtype=dtype)
    route_final = torch.full((B, K), 1e3, device=device, dtype=dtype)
    route_heading = torch.full((B, K), 1e3, device=device, dtype=dtype)
    route_progress = torch.zeros((B, K), device=device, dtype=dtype)

    matched_route_h = torch.zeros((B, K, T, 2), device=device, dtype=dtype)
    matched_route_d = torch.full((B, K, T), 1e3, device=device, dtype=dtype)

    for b in range(B):
        pts_b, h_b, s_b = _flatten_polyline(route_lanes[b])
        if pts_b is None:
            continue

        dist_all = torch.cdist(pred_xy[b].reshape(K * T, 2), pts_b).view(K, T, -1)
        time_idx = torch.arange(T, device=device)

        for k in range(K):
            prev = 0
            M = pts_b.shape[0]
            matched = torch.empty(T, dtype=torch.long, device=device)

            for t in range(T):
                idx = M - 1 if prev >= M - 1 else prev + int(torch.argmin(dist_all[k, t, prev:]).item())
                matched[t] = idx
                prev = idx

            d = dist_all[k, time_idx, matched]
            route_vec = h_b[matched]

            route_mean[b, k] = d.mean()
            route_final[b, k] = d[-1]
            route_heading[b, k] = (1.0 - (pred_h[b, k] * route_vec).sum(dim=-1).clamp(-1.0, 1.0)).mean()
            route_progress[b, k] = (s_b[matched[-1]] - s_b[matched[0]]).clamp_min(0.0)

            matched_route_h[b, k] = route_vec
            matched_route_d[b, k] = d

    return {
        "route_mean": route_mean,
        "route_final": route_final,
        "route_heading": route_heading,
        "route_progress": route_progress,
        "matched_route_h": matched_route_h,
        "matched_route_dist": matched_route_d,
    }


def _all_lane_distance(pred_xy: torch.Tensor, lanes: torch.Tensor) -> torch.Tensor:
    """
    pred_xy: [B, K, T, 2]
    lanes:   [B, L, P, D]
    """
    B, K, T, _ = pred_xy.shape
    out = torch.full((B, K, T), 1e3, device=pred_xy.device, dtype=pred_xy.dtype)

    for b in range(B):
        valid = torch.any(lanes[b][..., :2] != 0, dim=-1)
        pts = lanes[b][..., :2][valid]
        if pts.numel() == 0:
            continue
        out[b] = torch.cdist(pred_xy[b].reshape(K * T, 2), pts).min(dim=-1).values.view(K, T)

    return out


# =========================================================
# Rectangle geometry
# =========================================================
def _build_ego_rect(pred_world: torch.Tensor, inflation: float = 0.2) -> torch.Tensor:
    """
    pred_world: [B, K, T, 4]
    returns:    [B, K, T, 6] = x, y, cos, sin, l, w
    """
    B, K, T, _ = pred_world.shape
    out = pred_world.clone()
    h = _normalize(out[..., 2:4])
    out[..., 2:4] = h

    out[..., 0] = out[..., 0] + h[..., 0] * COG_TO_REAR
    out[..., 1] = out[..., 1] + h[..., 1] * COG_TO_REAR

    lw = torch.tensor(
        [EGO_LENGTH, EGO_WIDTH],
        device=pred_world.device,
        dtype=pred_world.dtype,
    ).view(1, 1, 1, 2)

    return torch.cat([out, lw.expand(B, K, T, 2) + inflation], dim=-1)


def _center_rect_to_points(rect: torch.Tensor) -> torch.Tensor:
    """
    rect: [N, 6] = (x, y, cos_h, sin_h, l, w)
    return: [N, 4, 2]
    """
    xy, cos_h, sin_h, lw = rect[:, :2], rect[:, 2], rect[:, 3], rect[:, 4:]
    rot = torch.stack([cos_h, -sin_h, sin_h, cos_h], dim=1).reshape(-1, 2, 2)
    corners = rect.new_tensor([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]]) / 2.0
    lw_corner = torch.einsum("bj,ij->bij", lw, corners)
    lw_corner = torch.einsum("bij,bkj->bik", lw_corner, rot)
    return xy[:, None, :] + lw_corner


def _batch_signed_distance_rect(rect1: torch.Tensor, rect2: torch.Tensor) -> torch.Tensor:
    """
    rect1: [N, 4, 2]
    rect2: [N, 4, 2]
    return: [N]
    """
    norm_vec = torch.stack(
        [
            rect1[:, 0] - rect1[:, 1],
            rect1[:, 1] - rect1[:, 2],
            rect2[:, 0] - rect2[:, 1],
            rect2[:, 1] - rect2[:, 2],
        ],
        dim=1,
    )
    norm_vec = norm_vec / norm_vec.norm(dim=2, keepdim=True).clamp_min(1e-6)

    proj1 = torch.einsum("bij,bkj->bik", norm_vec, rect1)
    proj2 = torch.einsum("bij,bkj->bik", norm_vec, rect2)

    proj1_min, proj1_max = proj1.min(dim=2).values, proj1.max(dim=2).values
    proj2_min, proj2_max = proj2.min(dim=2).values, proj2.max(dim=2).values

    overlap = torch.cat([proj1_min - proj2_max, proj2_min - proj1_max], dim=1)
    pos_dist = torch.where(overlap < 0, rect1.new_tensor(1e5), overlap)

    return torch.where(
        (overlap < 0).all(dim=1),
        overlap.max(dim=1).values,
        pos_dist.min(dim=1).values,
    )


def _pairwise_signed_distance(
    ego_rect: torch.Tensor,    # [B, K, T, 6]
    obj_rect: torch.Tensor,    # [B, O, T, 6]
    obj_valid: torch.Tensor,   # [B, O]
):
    B, K, T, _ = ego_rect.shape
    _, O, T2, _ = obj_rect.shape
    assert T == T2

    ego_expand = ego_rect[:, :, None, :, :].expand(B, K, O, T, 6)
    obj_expand = obj_rect[:, None, :, :, :].expand(B, K, O, T, 6)
    valid = obj_valid[:, None, :, None].expand(B, K, O, T)

    dist = ego_rect.new_full((B, K, O, T), 1e3)
    if valid.any():
        ego_valid_rect = ego_expand[valid].reshape(-1, 6)
        obj_valid_rect = obj_expand[valid].reshape(-1, 6)
        dist[valid] = _batch_signed_distance_rect(
            _center_rect_to_points(ego_valid_rect),
            _center_rect_to_points(obj_valid_rect),
        )

    return dist


# =========================================================
# Dynamic / static object extraction
# =========================================================
def _extract_dynamic_agents(inputs: Dict[str, torch.Tensor], T: int, dt: float, max_neighbors: int):
    """
    neighbor_agents_past last frame format is assumed compatible with your current code:
    [x, y, cos, sin, vx, vy, width, length, ...]
    """
    neighbors = _safe_last_frame(inputs["neighbor_agents_past"])[:, :max_neighbors]
    if neighbors.numel() == 0:
        return None

    B, N, _ = neighbors.shape
    valid = _valid_mask(neighbors)

    xy = neighbors[..., :2]
    cs = _normalize(neighbors[..., 2:4])
    vel = neighbors[..., 4:6]
    lw = neighbors[..., [7, 6]].clamp_min(0.1)

    t = torch.arange(1, T + 1, device=neighbors.device, dtype=neighbors.dtype) * dt
    fut_xy = xy[:, :, None, :] + vel[:, :, None, :] * t[None, None, :, None]
    fut_cs = cs[:, :, None, :].expand(B, N, T, 2)
    fut_lw = lw[:, :, None, :].expand(B, N, T, 2)

    return {
        "rect": torch.cat([fut_xy, fut_cs, fut_lw], dim=-1),
        "valid": valid,
        "is_static": vel.norm(dim=-1) < PDM_THRESHOLD["stopped_speed"],
    }


def _extract_static_objects(inputs: Dict[str, torch.Tensor], T: int):
    """
    static_objects is assumed to follow a similar compact box format:
    [x, y, cos, sin, ..., width, length]
    """
    if "static_objects" not in inputs:
        return None

    objs = inputs["static_objects"]
    if objs.numel() == 0 or objs.ndim != 3 or objs.shape[-1] < 8:
        return None

    B, S, _ = objs.shape
    valid = _valid_mask(objs)

    xy = objs[..., :2]
    cs = _normalize(objs[..., 2:4])
    lw = objs[..., [7, 6]].clamp_min(0.1)

    rect = torch.cat([xy, cs, lw], dim=-1)[:, :, None, :].expand(B, S, T, 6).contiguous()

    return {
        "rect": rect,
        "valid": valid,
        "is_static": torch.ones(B, S, dtype=torch.bool, device=objs.device),
    }


# =========================================================
# PDM-style multiplicative metrics
# =========================================================
def _ego_speed(pred_world: torch.Tensor, dt: float) -> torch.Tensor:
    dxy = pred_world[:, :, 1:, :2] - pred_world[:, :, :-1, :2]
    speed = dxy.norm(dim=-1) / dt
    return torch.cat([speed[..., :1], speed], dim=-1) if speed.shape[-1] > 0 else pred_world.new_zeros(pred_world.shape[:3])


def _drivable_and_direction_scores(
    pred_world: torch.Tensor,
    inputs: Dict[str, torch.Tensor],
    route_pack: Dict,
    cfg: Dict,
):
    """
    Tensor approximation of:
      - drivable area compliance
      - driving direction compliance
    """
    B, K, T, _ = pred_world.shape
    pred_xy = pred_world[..., :2]
    pred_h = _normalize(pred_world[..., 2:4])

    lane_dist = _all_lane_distance(pred_xy, inputs["lanes"])
    drivable = (lane_dist.max(dim=-1).values <= cfg["drivable_center_threshold"]).to(pred_world.dtype)

    route_dist = route_pack["matched_route_dist"]
    route_h = route_pack["matched_route_h"]
    dot = (pred_h * route_h).sum(dim=-1)

    oncoming_mask = (route_dist <= cfg["route_near_threshold"]) & (dot < 0.0)

    step = torch.zeros((B, K, T), device=pred_world.device, dtype=pred_world.dtype)
    if T > 1:
        step[..., 1:] = (pred_xy[..., 1:, :] - pred_xy[..., :-1, :]).norm(dim=-1)
    step = step * oncoming_mask.to(step.dtype)

    direction = pred_world.new_ones(B, K)

    for b in range(B):
        for k in range(K):
            mask = oncoming_mask[b, k]
            prog = step[b, k]
            if not mask.any():
                continue

            changes = torch.where(mask[1:] != mask[:-1])[0] + 1
            max_sum = 0.0
            start = 0

            for end in list(changes.cpu().numpy()) + [T]:
                if bool(mask[start]):
                    max_sum = max(max_sum, float(prog[start:end].sum().item()))
                start = int(end)

            if max_sum < PDM_THRESHOLD["driving_direction_compliance"]:
                direction[b, k] = 1.0
            elif max_sum < PDM_THRESHOLD["driving_direction_violation"]:
                direction[b, k] = 0.5
            else:
                direction[b, k] = 0.0

    area_bad = ((drivable < 1.0)[:, :, None].expand(B, K, T)) | oncoming_mask
    return drivable, direction, area_bad, lane_dist


def _collision_and_ttc_scores(
    pred_world: torch.Tensor,
    inputs: Dict[str, torch.Tensor],
    area_bad: torch.Tensor,
    cfg: Dict,
):
    """
    Tensor approximation of:
      - no-at-fault collision
      - TTC
    """
    B, K, T, _ = pred_world.shape

    ego_rect = _build_ego_rect(pred_world, inflation=cfg["collision_inflation"])
    ego_h = _normalize(pred_world[..., 2:4])
    ego_center = ego_rect[..., :2]
    ego_speed = _ego_speed(pred_world, cfg["dt"])

    groups = []
    dyn = _extract_dynamic_agents(inputs, T, cfg["dt"], cfg["predicted_neighbor_num"])
    sta = _extract_static_objects(inputs, T)
    if dyn is not None:
        groups.append(dyn)
    if sta is not None:
        groups.append(sta)

    no_collision = pred_world.new_ones(B, K)
    collision_time = pred_world.new_full((B, K), float("inf"))
    ttc_score = pred_world.new_ones(B, K)
    ttc_time = pred_world.new_full((B, K), float("inf"))

    if not groups:
        return no_collision, collision_time, ttc_score, ttc_time

    future_idcs = [i for i in cfg["ttc_future_idcs"] if i < T]

    for group in groups:
        dist = _pairwise_signed_distance(ego_rect, group["rect"], group["valid"])
        coll = dist < 0.0

        rel = group["rect"][:, None, :, :, :2] - ego_center[:, :, None, :, :]
        rel_long = (rel * ego_h[:, :, None, :, :]).sum(dim=-1)
        rel_lat = _cross_2d(rel, ego_h[:, :, None, :, :]).abs()

        front = rel_long > 0.25 * EGO_LENGTH
        lateral = (~front) & (rel_lat > 0.5 * EGO_WIDTH)
        stopped_obj = group["is_static"][:, None, :, None].expand_as(coll)

        fault_collision = coll & (front | stopped_obj | (area_bad[:, :, None, :] & lateral))

        dynamic_any = (fault_collision & (~stopped_obj)).any(dim=3).any(dim=2)
        static_any = (fault_collision & stopped_obj).any(dim=3).any(dim=2)

        no_collision = torch.where(dynamic_any, torch.zeros_like(no_collision), no_collision)
        no_collision = torch.where(
            (~dynamic_any) & static_any,
            torch.minimum(no_collision, no_collision.new_full(no_collision.shape, 0.5)),
            no_collision,
        )

        any_fault_t = fault_collision.any(dim=2)
        time_grid = torch.arange(T, device=pred_world.device)[None, None, :].expand(B, K, T)
        first_t = torch.where(any_fault_t, time_grid, time_grid.new_full(time_grid.shape, T)).min(dim=-1).values
        collision_time = torch.minimum(collision_time, first_t.float())

        ttc_fault = torch.zeros((B, K), dtype=torch.bool, device=pred_world.device)
        ttc_first = torch.full((B, K), T, dtype=torch.long, device=pred_world.device)

        for t in range(T):
            for dt_idx in future_idcs:
                t2 = min(t + dt_idx, T - 1)

                coll_t = coll[:, :, :, t2]
                rel_long_t = rel_long[:, :, :, t]
                ahead = rel_long_t > 0.0
                not_behind = rel_long_t > -EGO_REAR_LENGTH

                gate = ahead | (area_bad[:, :, t][:, :, None] & not_behind)
                bad = coll_t & gate & (ego_speed[:, :, t][:, :, None] > PDM_THRESHOLD["stopped_speed"])

                hit = bad.any(dim=2)
                update = hit & (~ttc_fault)

                ttc_fault |= hit
                ttc_first = torch.where(update, torch.full_like(ttc_first, t), ttc_first)

        ttc_score = torch.where(ttc_fault, torch.zeros_like(ttc_score), ttc_score)
        ttc_time = torch.minimum(ttc_time, ttc_first.float())

    return no_collision, collision_time, ttc_score, ttc_time


# =========================================================
# PDM-style weighted metrics
# =========================================================
def _progress_metric(route_pack: Dict):
    return route_pack["route_progress"].clamp_min(0.0)


def _comfort_metric(pred_world: torch.Tensor, dt: float):
    """
    Tensor approximation of PDM comfort metric using the same thresholds.
    """
    B, K, T, _ = pred_world.shape

    if T < 4:
        comfortable = torch.ones((B, K), device=pred_world.device, dtype=pred_world.dtype)
        return comfortable, {}

    xy = pred_world[..., :2]
    h = _normalize(pred_world[..., 2:4])
    yaw = torch.atan2(h[..., 1], h[..., 0])

    vel = torch.zeros((B, K, T, 2), device=pred_world.device, dtype=pred_world.dtype)
    vel[..., 1:, :] = (xy[..., 1:, :] - xy[..., :-1, :]) / dt
    vel[..., 0, :] = vel[..., 1, :]

    acc = torch.zeros_like(vel)
    acc[..., 1:, :] = (vel[..., 1:, :] - vel[..., :-1, :]) / dt
    acc[..., 0, :] = acc[..., 1, :]

    jerk = torch.zeros_like(acc)
    jerk[..., 1:, :] = (acc[..., 1:, :] - acc[..., :-1, :]) / dt
    jerk[..., 0, :] = jerk[..., 1, :]

    h_x, h_y = h[..., 0], h[..., 1]
    acc_lon = acc[..., 0] * h_x + acc[..., 1] * h_y
    acc_lat = -acc[..., 0] * h_y + acc[..., 1] * h_x
    jerk_mag = jerk.norm(dim=-1)
    jerk_lon = jerk[..., 0] * h_x + jerk[..., 1] * h_y

    yaw_rate = torch.zeros((B, K, T), device=pred_world.device, dtype=pred_world.dtype)
    yaw_rate[..., 1:] = _angle_diff(yaw[..., 1:], yaw[..., :-1]) / dt
    yaw_rate[..., 0] = yaw_rate[..., 1]

    yaw_acc = torch.zeros_like(yaw_rate)
    yaw_acc[..., 1:] = (yaw_rate[..., 1:] - yaw_rate[..., :-1]) / dt
    yaw_acc[..., 0] = yaw_acc[..., 1]

    ok = (
        (acc_lon > PDM_COMFORT["min_lon_accel"])
        & (acc_lon < PDM_COMFORT["max_lon_accel"])
        & (acc_lat.abs() < PDM_COMFORT["max_abs_lat_accel"])
        & (jerk_mag.abs() < PDM_COMFORT["max_abs_mag_jerk"])
        & (jerk_lon.abs() < PDM_COMFORT["max_abs_lon_jerk"])
        & (yaw_acc.abs() < PDM_COMFORT["max_abs_yaw_accel"])
        & (yaw_rate.abs() < PDM_COMFORT["max_abs_yaw_rate"])
    )

    aux = {
        "max_abs_lon_acc": acc_lon.abs().max(dim=-1).values,
        "max_abs_lat_acc": acc_lat.abs().max(dim=-1).values,
        "max_abs_jerk": jerk_mag.abs().max(dim=-1).values,
        "max_abs_lon_jerk": jerk_lon.abs().max(dim=-1).values,
        "max_abs_yaw_acc": yaw_acc.abs().max(dim=-1).values,
        "max_abs_yaw_rate": yaw_rate.abs().max(dim=-1).values,
    }
    return ok.all(dim=-1).to(pred_world.dtype), aux


# =========================================================
# Final tensorized PDM scorer
# =========================================================
def rerank_candidates_pdm(
    pred_world_all: torch.Tensor,   # [B, K, T, 4]
    inputs: Dict[str, torch.Tensor],
    return_pdm_score: bool = False,
):
    """
    Returns:
        planner_cost: [B, K], lower is better
        aux: dict
    """
    cfg = PDM_TENSOR_CFG

    route_pack = _ordered_route_match(pred_world_all, inputs["route_lanes"])
    drivable, direction, area_bad, lane_dist = _drivable_and_direction_scores(
        pred_world_all, inputs, route_pack, cfg
    )
    no_collision, collision_time, ttc_score, ttc_time = _collision_and_ttc_scores(
        pred_world_all, inputs, area_bad, cfg
    )
    progress_raw = _progress_metric(route_pack)
    comfortable, comfort_aux = _comfort_metric(pred_world_all, cfg["dt"])

    # multiplicative metrics
    multi = torch.stack(
        [no_collision, direction, drivable],
        dim=0,
    )
    multi_prod = multi.prod(dim=0)

    # progress normalization exactly in PDM style
    raw_progress = progress_raw * multi_prod
    max_raw = raw_progress.max(dim=1, keepdim=True).values

    progress_norm = torch.where(
        max_raw > PDM_THRESHOLD["progress_distance"],
        raw_progress / max_raw.clamp_min(1e-6),
        torch.ones_like(raw_progress),
    )
    progress_norm = torch.where(
        (max_raw <= PDM_THRESHOLD["progress_distance"]) & (multi_prod == 0.0),
        torch.zeros_like(progress_norm),
        progress_norm,
    )

    # weighted metrics
    weighted = (
        PDM_WEIGHT["progress"] * progress_norm
        + PDM_WEIGHT["ttc"] * ttc_score
        + PDM_WEIGHT["comfortable"] * comfortable
    ) / float(sum(PDM_WEIGHT.values()))

    pdm_score = multi_prod * weighted
    planner_cost = 1.0 - pdm_score

    aux = {
        "pdm_score": pdm_score,
        "planner_cost": planner_cost,
        "no_at_fault_collision": no_collision,
        "driving_direction_compliance": direction,
        "drivable_area_compliance": drivable,
        "progress_raw": progress_raw,
        "progress_normalized": progress_norm,
        "ttc": ttc_score,
        "comfortable": comfortable,
        "route_mean": route_pack["route_mean"],
        "route_final": route_pack["route_final"],
        "route_heading": route_pack["route_heading"],
        "lane_dist_max": lane_dist.max(dim=-1).values,
        "collision_time_idx": collision_time,
        "ttc_time_idx": ttc_time,
        **comfort_aux,
    }

    if return_pdm_score:
        return pdm_score, aux
    return planner_cost, aux


def select_best_trajectory_pdm(
    pred_world_all: torch.Tensor,
    inputs: Dict[str, torch.Tensor],
    active_logits: Optional[torch.Tensor] = None,
    cls_weight: float = 0.0,
):
    planner_cost, aux = rerank_candidates_pdm(
        pred_world_all,
        inputs,
        return_pdm_score=False,
    )

    total_cost = planner_cost
    if active_logits is not None and cls_weight > 0.0:
        cls_cost = -F.log_softmax(active_logits, dim=1)
        total_cost = total_cost + cls_weight * cls_cost
        aux["cls_cost"] = cls_cost

    best_idx = total_cost.argmin(dim=1)
    batch_idx = torch.arange(pred_world_all.shape[0], device=pred_world_all.device)
    best_traj = pred_world_all[batch_idx, best_idx]

    aux["best_idx"] = best_idx
    aux["total_cost"] = total_cost
    return best_traj, best_idx, aux

def masked_mean(x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    w = valid_mask.to(x.dtype).unsqueeze(-1)
    denom = w.sum(dim=1).clamp_min(1.0)
    return (x * w).sum(dim=1) / denom

def build_scene_context(
        encoder_ctx,
        route_ctx: torch.Tensor,
    ) -> torch.Tensor:
    """
    return: [B, D]
    """
    if "encodings" in encoder_ctx:
        agent_tokens, lane_tokens = encoder_ctx["encodings"]
        agent_mask, lane_mask = encoder_ctx["masks"]   # valid=True

        agent_ctx = masked_mean(agent_tokens, agent_mask)
        lane_ctx = masked_mean(lane_tokens, lane_mask)

        return agent_ctx + 0.5 * lane_ctx + route_ctx

    # plain Encoder path
    scene_ctx = encoder_ctx["encoding"].mean(dim=1)
    return scene_ctx + route_ctx

def extract_common_inputs(encoder_outputs, inputs):
    """
    Unified protocol:
    encoder_ctx can be:
        - JAEncoder dict: {"encodings", "masks", "token_dist"}
        - Encoder dict:  {"encoding"}
    """
    if "encodings" in encoder_outputs or "encoding" in encoder_outputs:
        encoder_ctx = encoder_outputs
    else:
        raise KeyError(
            f"Unsupported encoder_outputs keys: {list(encoder_outputs.keys())}"
        )

    route_lanes = inputs["route_lanes"]                 # [B, P, V, D]
    ego_v = inputs["ego_current_state"][:, 4:6]         # [B, 2]
    cfg_flags = inputs.get("cfg_flags", None)           # [B] or None
    return encoder_ctx, route_lanes, ego_v, cfg_flags

def repeat_encoder_ctx(encoder_ctx, repeat_n: int):
    """
    repeat encoder context on batch dimension.
    Works for:
    - tensor
    - {"encoding": tensor}
    - {"encodings": (tensor, tensor), "masks": (...), "token_dist": tensor}
    """
    if torch.is_tensor(encoder_ctx):
        return encoder_ctx.repeat_interleave(repeat_n, dim=0)

    out = {}
    for k, v in encoder_ctx.items():
        if torch.is_tensor(v):
            out[k] = v.repeat_interleave(repeat_n, dim=0)
        elif isinstance(v, tuple):
            out[k] = tuple(
                t.repeat_interleave(repeat_n, dim=0) if torch.is_tensor(t) else t
                for t in v
            )
        else:
            out[k] = v
    return out


def repeat_condition(x: torch.Tensor, repeat_n: int) -> torch.Tensor:
    return x.repeat_interleave(repeat_n, dim=0)
    
def batched_gather_traj_bank(
    traj_bank: torch.Tensor,
    idx: torch.Tensor,
) -> torch.Tensor:
    B, M, T, D = traj_bank.shape
    K = idx.shape[1] # [B, K]

    batch_idx = torch.arange(B, device=traj_bank.device)[:, None].expand(B, K)
    gathered = traj_bank[batch_idx, idx]  # [B, K, T, D]
    return gathered

import torch
from typing import List, Tuple

def build_segment_starts(
    future_len: int,
    action_len: int,
    action_overlap: int,
) -> List[int]:
    """
    生成重叠式轨迹段的起始索引列表。
    
    参数
    ----------
    future_len : int
        完整轨迹的总步数（例如 T）。
    action_len : int
        每个 segment 的长度（步数）。
    action_overlap : int
        相邻 segment 之间的重叠步数。
        
    返回
    -------
    List[int]
        每个段的起始索引，长度即为 segments 数量 P。
    """
    step = action_len - action_overlap
    if step <= 0:
        raise ValueError("action_overlap must be less than action_len")
    
    starts = list(range(0, future_len - action_overlap, step))
    # 确保最后一个段能覆盖到轨迹末尾
    if starts[-1] + action_len < future_len:
        # 如果最后一个起始索引不够覆盖，则添加一个以末尾对齐的段
        starts.append(future_len - action_len)
    # 修剪超过范围的可能重复或超出索引
    starts = [s for s in starts if s + action_len <= future_len]
    return starts


def segmentize_trajectory(
    traj: torch.Tensor,
    action_len: int,
    action_overlap: int,
) -> Tuple[torch.Tensor, List[int]]:
    """
    将完整的轨迹切分成多个重叠段。
    
    参数
    ----------
    traj : torch.Tensor
        形状为 [B, T, D] 或 [B, M, T, D] 的轨迹张量。
        输入必须至少有 3 维（若为 4 维，则第二维视为 batch 大小的扩展）。
    action_len : int
        每个段的长度（步数）。
    action_overlap : int
        相邻段之间的重叠步数。
        
    返回
    -------
    segments : torch.Tensor
        形状为 [B, P, action_len, D] 或 [B, M, P, action_len, D] 的段张量。
    starts : List[int]
        每个段的起始索引，长度为 P。
    """
    # 处理可能的 4 维输入（如 [B, M, T, D]）
    if traj.dim() == 3:
        B, T, D = traj.shape
        is_4d = False
    elif traj.dim() == 4:
        B, M, T, D = traj.shape
        is_4d = True
        # 将 M 折叠到 B 维度以便统一处理
        traj = traj.reshape(B * M, T, D)
    else:
        raise ValueError(f"Expected traj to have 3 or 4 dimensions, got {traj.dim()}")

    starts = build_segment_starts(T, action_len, action_overlap)
    P = len(starts)

    segments = []
    for s in starts:
        segments.append(traj[:, s:s + action_len])
    segments = torch.stack(segments, dim=1)  # [B', P, L, D]

    if is_4d:
        # 恢复 M 维度
        segments = segments.reshape(B, M, P, action_len, D)

    return segments, starts

def build_segment_center_sincos_pe(
    num_segments: int,
    hidden_dim: int,
    action_len: int = None,        # 保持接口兼容，实际不使用
    action_overlap: int = None,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    为每个轨迹段中心生成正弦/余弦位置编码。
    输出形状: [1, num_segments, hidden_dim]
    """
    positions = torch.arange(num_segments, device=device).float()  # [P]
    pe = torch.zeros(num_segments, hidden_dim, device=device)
    div_term = torch.exp(
        torch.arange(0, hidden_dim, 2, device=device).float() * 
        (-math.log(10000.0) / hidden_dim)
    )
    pe[:, 0::2] = torch.sin(positions[:, None] * div_term)
    pe[:, 1::2] = torch.cos(positions[:, None] * div_term)
    return pe.unsqueeze(0)  # [1, P, H]


def assemble_segments(pred_segments: torch.Tensor, future_len: int, starts: list) -> torch.Tensor:
    """
    输入: [B, P, L, D]   batch 维已包含所有样本（例如 B*M）。
    输出: [B, future_len, D]
    """
    B, P, L, D = pred_segments.shape
    full_traj = torch.zeros(B, future_len, D, device=pred_segments.device, dtype=pred_segments.dtype)
    weight = torch.zeros(B, future_len, device=pred_segments.device, dtype=pred_segments.dtype)

    for i, s in enumerate(starts):
        end = s + L
        full_traj[:, s:end] += pred_segments[:, i]
        weight[:, s:end] += 1.0

    weight = weight.clamp_min(1e-8)
    full_traj = full_traj / weight.unsqueeze(-1)
    return full_traj


def assemble_segments_linear(pred_segments: torch.Tensor, future_len: int, starts: list, action_overlap: int) -> torch.Tensor:
    """
    输入: [B, P, L, D]   batch 维已包含所有样本。
    输出: [B, future_len, D]
    """
    B, P, L, D = pred_segments.shape
    full_traj = torch.zeros(B, future_len, D, device=pred_segments.device, dtype=pred_segments.dtype)
    weight = torch.zeros(B, future_len, device=pred_segments.device, dtype=pred_segments.dtype)

    for i, s in enumerate(starts):
        end = s + L
        # 生成本段权重：1，但两端 overlap 部分线性淡入淡出
        seg_weight = torch.ones(1, L, 1, device=pred_segments.device, dtype=pred_segments.dtype)
        if i > 0:
            seg_weight[:, :action_overlap] *= torch.linspace(0, 1, action_overlap, device=pred_segments.device).view(1, -1, 1)
        if i < P - 1:
            seg_weight[:, -action_overlap:] *= torch.linspace(1, 0, action_overlap, device=pred_segments.device).view(1, -1, 1)

        full_traj[:, s:end] += pred_segments[:, i] * seg_weight
        weight[:, s:end] += seg_weight.squeeze(-1)

    weight = weight.clamp_min(1e-8)
    full_traj = full_traj / weight.unsqueeze(-1)
    return full_traj


# ------------------------------------------------------------------
# segment utils
# ------------------------------------------------------------------
def segment_starts(future_len, action_len: int, action_overlap:int):
    stride = action_len - action_overlap
    num_segments = (future_len - action_len) // stride + 1
    return [i * stride for i in range(num_segments)]

def segmentize_full_modes(traj: torch.Tensor, starts, action_len) -> torch.Tensor:
    segs = [traj[..., s:s + action_len, :] for s in starts]
    return torch.stack(segs, dim=-3)


def average_assemble_segments(
    seg: torch.Tensor,
    future_len: int,
    action_len,
    action_overlap
) -> torch.Tensor:
    B, M, P, L, D = seg.shape
    starts = segment_starts(future_len, action_len, action_overlap)

    out = seg.new_zeros(B, M, future_len, D)
    cnt = seg.new_zeros(B, M, future_len, 1)

    for p, s in enumerate(starts):
        out[:, :, s:s + L, :] += seg[:, :, p]
        cnt[:, :, s:s + L, :] += 1.0

    return out / cnt.clamp_min(1.0)


def linear_assemble_segments(
    seg: torch.Tensor, # [B, M, P, L, 4]
    future_len: int,
    action_len,
    action_overlap
) -> torch.Tensor:
    B, M, P, L, D = seg.shape
    stride = action_len - action_overlap

    if action_overlap == 0:
        out = seg.new_zeros(B, M, future_len, D)
        for p in range(P):
            s = p * stride
            out[:, :, s:s + action_len, :] = seg[:, :, p]
        return out

    out = seg.new_zeros(B, M, future_len, D)

    weights_up = torch.linspace(
        0.0, 1.0, action_overlap,
        device=seg.device,
        dtype=seg.dtype,
    )
    weights_down = torch.linspace(
        1.0, 0.0, action_overlap,
        device=seg.device,
        dtype=seg.dtype,
    )

    weights = seg.new_ones(P, action_len)

    if P > 1:
        weights[0, -action_overlap:] = weights_down
        weights[-1, :action_overlap] = weights_up

        if P > 2:
            weights[1:-1, :action_overlap] = weights_up
            weights[1:-1, -action_overlap:] = weights_down

    for p in range(P):
        s = p * stride
        w = weights[p].view(1, 1, action_len, 1)
        out[:, :, s:s + action_len, :] += seg[:, :, p] * w

    return out # [B, M, T, 4]

def assemble_segments(
    seg: torch.Tensor,
    future_len: int,
    action_len,
    action_overlap,
    method="linear",
) -> torch.Tensor:
    if method == "linear":
        return linear_assemble_segments(seg, future_len,action_len, action_overlap)
    else:
        return average_assemble_segments(seg, future_len, action_len, action_overlap)

