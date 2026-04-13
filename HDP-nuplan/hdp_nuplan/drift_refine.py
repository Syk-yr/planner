# drift_refine.py
# -*- coding: utf-8 -*-
"""
A simplified GameFormer-style refinement backend for a single-trajectory drift planner.

Core idea kept from GameFormer refine:
    1) project raw plan to reference path -> get s / ds
    2) build 1D time-space occupancy along ref_path
    3) optimize longitudinal ds only
    4) reconstruct refined Cartesian plan from ref_path

Difference from original GameFormer:
    - NO future prediction occupancy
    - use:
        * static obstacle occupancy
        * red-light occupancy
        * off-road occupancy
        * neighboring vehicle current/history occupancy
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, List

import numpy as np
import torch
import torch.nn.functional as F

try:
    import theseus as th
    HAS_THESEUS = True
except Exception:
    HAS_THESEUS = False

try:
    from scipy.spatial.distance import cdist
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


# =========================
# Config
# =========================
@dataclass
class RefineConfig:
    # Time / horizon
    dt: float = 0.1
    horizon_s: float = 8.0
    occupancy_horizon_s: float = 3.0  # use first 3s in occupancy refine as in GameFormer

    # Path discretization
    ref_interval_m: float = 0.1
    max_len_m: int = 120  # occupancy grid length in meters

    # Ego vehicle geometry
    ego_length_m: float = 4.8
    ego_width_m: float = 2.0

    # Dynamic constraints
    min_accel: float = -4.0
    max_accel: float = 2.4

    # Speed annotation for turning
    turning_curvature_threshold: float = 0.1
    turning_speed_limit_mps: float = 3.0
    default_target_speed_mps: float = 13.0
    min_target_speed_mps: float = 3.0
    max_target_speed_mps: float = 15.0

    # Historical occupancy heuristic
    use_history_points: int = 6
    current_occ_future_steps: int = 30
    recent_occ_future_steps: Tuple[int, ...] = (20, 12, 8, 6, 4, 3)

    # Torch fallback optimizer
    fallback_opt_iters: int = 80
    fallback_lr: float = 0.08

    # Theseus solver
    gn_max_iterations: int = 20
    gn_step_size: float = 0.3
    gn_rel_err_tolerance: float = 1e-3

    # Weights (close to GameFormer refinement.py)
    w_speed: float = 0.3
    w_accel: float = 0.1
    w_jerk: float = 1.0
    w_end: float = 3.0
    w_soft_constraint: float = 10.0
    w_hard_constraint: float = 100.0


# =========================
# Utility
# =========================
def wrap_to_pi(theta: np.ndarray) -> np.ndarray:
    return (theta + np.pi) % (2 * np.pi) - np.pi


def _cdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if HAS_SCIPY:
        return cdist(a, b)
    aa = np.sum(a ** 2, axis=1, keepdims=True)
    bb = np.sum(b ** 2, axis=1, keepdims=True).T
    ab = a @ b.T
    d2 = np.maximum(aa + bb - 2 * ab, 0.0)
    return np.sqrt(d2)


def ensure_numpy(x) -> np.ndarray:
    if x is None:
        return x
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def num_steps(cfg: RefineConfig) -> int:
    return int(round(cfg.horizon_s / cfg.dt))


def occ_steps(cfg: RefineConfig) -> int:
    return int(round(cfg.occupancy_horizon_s / cfg.dt))


def max_ref_points(cfg: RefineConfig) -> int:
    return int(round(cfg.max_len_m / cfg.ref_interval_m))


def extract_speed_acc_from_ego_state(ego_state: np.ndarray) -> Tuple[float, float]:
    """
    Flexible parser.

    Preferred convention:
        ego_state = [x, y, yaw, vx, vy, yaw_rate, ax]
    Fallback conventions:
        ego_state[3] = current_speed
        ego_state[5] = current_acc
    """
    ego_state = ensure_numpy(ego_state).astype(np.float32).reshape(-1)

    if ego_state.shape[0] >= 7:
        vx, vy = ego_state[3], ego_state[4]
        speed = float(np.hypot(vx, vy))
        acc = float(ego_state[6])
        return speed, acc

    if ego_state.shape[0] >= 6:
        speed = float(max(ego_state[3], 0.0))
        acc = float(ego_state[5])
        return speed, acc

    if ego_state.shape[0] >= 4:
        return float(max(ego_state[3], 0.0)), 0.0

    return 0.0, 0.0


# =========================
# Reference path helpers
# =========================
def annotate_speed(ref_path_xyyawkappa: np.ndarray,
                   target_speed_mps: float,
                   cfg: RefineConfig) -> np.ndarray:
    """
    Same spirit as GameFormer planner_utils.annotate_speed():
    use a lower speed after a turning point.
    """
    ref_path_xyyawkappa = ensure_numpy(ref_path_xyyawkappa).astype(np.float32)
    speed = np.ones((len(ref_path_xyyawkappa),), dtype=np.float32) * target_speed_mps

    if ref_path_xyyawkappa.shape[1] >= 4:
        turning_idx = np.argmax(np.abs(ref_path_xyyawkappa[:, 3]) > cfg.turning_curvature_threshold)
        if turning_idx > 0:
            speed[turning_idx:] = min(cfg.turning_speed_limit_mps, target_speed_mps)

    return speed[:, None]


def transform_polyline_to_ego_frame(polyline_xy: np.ndarray, ego_pose_xyyaw: np.ndarray) -> np.ndarray:
    """
    ego_pose_xyyaw: [x, y, yaw]
    """
    ego_x, ego_y, ego_h = ego_pose_xyyaw.tolist()
    path_x, path_y = polyline_xy[:, 0], polyline_xy[:, 1]
    ego_path_x = np.cos(ego_h) * (path_x - ego_x) + np.sin(ego_h) * (path_y - ego_y)
    ego_path_y = -np.sin(ego_h) * (path_x - ego_x) + np.cos(ego_h) * (path_y - ego_y)
    return np.stack([ego_path_x, ego_path_y], axis=-1).astype(np.float32)


def annotate_red_light_occupancy(
    ref_path_xyyawkappa: np.ndarray,
    red_light_polylines_ego: Optional[Sequence[np.ndarray]],
) -> np.ndarray:
    """
    Mark ref_path points that are close to red-light lane polylines.
    """
    ref_path_xyyawkappa = ensure_numpy(ref_path_xyyawkappa).astype(np.float32)
    occupancy = np.zeros((len(ref_path_xyyawkappa), 1), dtype=np.float32)

    if red_light_polylines_ego is None:
        return occupancy

    ego_path = ref_path_xyyawkappa[:, :2]
    for poly in red_light_polylines_ego:
        poly = ensure_numpy(poly).astype(np.float32)
        if len(poly) < 2:
            continue
        d = _cdist(ego_path, poly)
        occupancy[np.any(d < 0.5, axis=-1)] = 1.0

    return occupancy


def annotate_static_obstacle_occupancy(
    ref_path_xyyawkappa: np.ndarray,
    static_obstacles_ego: Optional[Sequence[np.ndarray]],
    obstacle_radius_m: float = 1.0,
) -> np.ndarray:
    """
    Conservative static occupancy on ref_path.
    static_obstacles_ego can be a list of point clouds / polygons / sampled boundaries, all in ego frame.
    """
    ref_path_xyyawkappa = ensure_numpy(ref_path_xyyawkappa).astype(np.float32)
    occupancy = np.zeros((len(ref_path_xyyawkappa), 1), dtype=np.float32)

    if static_obstacles_ego is None:
        return occupancy

    ego_path = ref_path_xyyawkappa[:, :2]
    for obs in static_obstacles_ego:
        obs = ensure_numpy(obs).astype(np.float32)
        if obs.ndim != 2 or obs.shape[1] < 2 or len(obs) == 0:
            continue
        d = _cdist(ego_path, obs[:, :2])
        occupancy[np.any(d < obstacle_radius_m, axis=-1)] = 1.0

    return occupancy


def finalize_ref_path(
    ref_path_xyyawkappa: np.ndarray,
    cfg: RefineConfig,
    target_speed_mps: Optional[float] = None,
    red_light_polylines_ego: Optional[Sequence[np.ndarray]] = None,
    static_obstacles_ego: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """
    Final ref_path convention:
        [x, y, yaw, kappa, v_max, occupancy]
    """
    ref_path_xyyawkappa = ensure_numpy(ref_path_xyyawkappa).astype(np.float32)
    assert ref_path_xyyawkappa.ndim == 2 and ref_path_xyyawkappa.shape[1] >= 4, \
        "ref_path_xyyawkappa should be [L, 4+] = [x, y, yaw, kappa, ...]"

    if target_speed_mps is None:
        target_speed_mps = cfg.default_target_speed_mps

    target_speed_mps = float(np.clip(target_speed_mps,
                                     cfg.min_target_speed_mps,
                                     cfg.max_target_speed_mps))

    vmax = annotate_speed(ref_path_xyyawkappa[:, :4], target_speed_mps, cfg)
    red_occ = annotate_red_light_occupancy(ref_path_xyyawkappa[:, :4], red_light_polylines_ego)
    static_occ = annotate_static_obstacle_occupancy(ref_path_xyyawkappa[:, :4], static_obstacles_ego)

    occ = np.maximum(red_occ, static_occ)
    ref_path = np.concatenate([ref_path_xyyawkappa[:, :4], vmax, occ], axis=-1)

    need = max_ref_points(cfg)
    if len(ref_path) < need:
        ref_path = np.concatenate([ref_path, np.repeat(ref_path[-1:], need - len(ref_path), axis=0)], axis=0)
    else:
        ref_path = ref_path[:need]

    return ref_path.astype(np.float32)


# =========================
# Frenet transform
# =========================
def transform_to_frenet(traj: np.ndarray, ref_path: np.ndarray, cfg: RefineConfig) -> np.ndarray:
    """
    traj: [T, 2] or [T, 3]
    ref_path: [L, >=3]
    returns:
        [T, 2] or [T, 3] = [s, l] or [s, l, heading_error]
    """
    traj = ensure_numpy(traj).astype(np.float32)
    ref_path = ensure_numpy(ref_path).astype(np.float32)

    d = _cdist(traj[:, :2], ref_path[:, :2])
    frenet_idx = np.argmin(d, axis=-1)
    ref_points = ref_path[frenet_idx]

    frenet_s = cfg.ref_interval_m * frenet_idx
    sign = np.sign(
        (traj[:, 1] - ref_points[:, 1]) * np.cos(ref_points[:, 2]) -
        (traj[:, 0] - ref_points[:, 0]) * np.sin(ref_points[:, 2])
    )
    frenet_l = np.linalg.norm(traj[:, :2] - ref_points[:, :2], axis=-1) * sign

    if traj.shape[-1] >= 3:
        frenet_h = wrap_to_pi(ref_points[:, 2] - traj[:, 2])
        return np.column_stack([frenet_s, frenet_l, frenet_h]).astype(np.float32)

    return np.column_stack([frenet_s, frenet_l]).astype(np.float32)


# =========================
# Occupancy (Version B: no future prediction)
# =========================
def build_history_based_occupancy(
    neighbor_histories: Optional[np.ndarray],
    ref_path: np.ndarray,
    cfg: RefineConfig,
    neighbor_sizes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Build conservative occupancy from current/history states only.

    Inputs:
        neighbor_histories: [N, H, D], D>=2 and first two dims are x,y in ego frame.
                            newest timestamp is assumed to be the last valid one.
        neighbor_sizes:     [N, 2] -> [length, width], optional.
                            if None, use default passenger-car size.

    Strategy:
        - current position blocks all future occupancy steps
        - recent history positions block a decaying prefix of future steps
        - only occupy if lateral distance to ref_path is small enough
    """
    S = occ_steps(cfg)
    Lm = cfg.max_len_m
    occ = np.zeros((S, Lm), dtype=np.float32)

    if neighbor_histories is None:
        return occ

    neighbor_histories = ensure_numpy(neighbor_histories).astype(np.float32)
    assert neighbor_histories.ndim == 3 and neighbor_histories.shape[-1] >= 2, \
        "neighbor_histories should be [N, H, D>=2] in ego frame."

    N, H, _ = neighbor_histories.shape
    if neighbor_sizes is None:
        neighbor_sizes = np.tile(np.array([[4.5, 2.0]], dtype=np.float32), (N, 1))
    else:
        neighbor_sizes = ensure_numpy(neighbor_sizes).astype(np.float32)

    use_H = min(H, cfg.use_history_points)
    hist = neighbor_histories[:, -use_H:, :]

    for n in range(N):
        traj = hist[n]  # [use_H, D]
        valid = ~np.all(np.isclose(traj[:, :2], 0.0), axis=-1)
        if not np.any(valid):
            continue

        traj = traj[valid]
        length_n = float(neighbor_sizes[n, 0]) if neighbor_sizes.shape[1] >= 1 else 4.5
        width_n = float(neighbor_sizes[n, 1]) if neighbor_sizes.shape[1] >= 2 else 2.0
        threshold = 0.5 * width_n + 0.5 * cfg.ego_width_m + 0.3

        traj_f = transform_to_frenet(traj[:, :2], ref_path, cfg)  # [K,2], oldest->newest
        K = len(traj_f)

        for k in range(K):
            s_k, l_k = traj_f[k, 0], traj_f[k, 1]
            if s_k <= 0:
                continue
            if np.abs(l_k) >= threshold:
                continue

            # recency: newest point occupies longer future horizon
            recency = K - 1 - k
            if recency == 0:
                horizon = min(S, cfg.current_occ_future_steps)
            else:
                idx = min(recency - 1, len(cfg.recent_occ_future_steps) - 1)
                horizon = min(S, cfg.recent_occ_future_steps[idx])

            backward = 0.5 * length_n + 3.0
            forward = 0.5 * length_n

            s0 = int(np.clip(np.floor(s_k - backward), 0, Lm - 1))
            s1 = int(np.clip(np.ceil(s_k + forward), 0, Lm))
            occ[:horizon, s0:s1] = 1.0

    return occ


def build_total_occupancy(
    ref_path: np.ndarray,
    cfg: RefineConfig,
    neighbor_histories: Optional[np.ndarray] = None,
    neighbor_sizes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Final occupancy = static path occupancy + off-road/path-end occupancy + history-based dynamic occupancy
    Output shape: [occ_steps, max_len_m]
    """
    ref_path = ensure_numpy(ref_path).astype(np.float32)
    S = occ_steps(cfg)
    need = max_ref_points(cfg)

    if len(ref_path) < need:
        ref_pad = np.concatenate([ref_path, np.repeat(ref_path[-1:], need - len(ref_path), axis=0)], axis=0)
        real_len = len(ref_path)
    else:
        ref_pad = ref_path[:need]
        real_len = need

    # start from per-point static occupancy on ref_path
    if ref_pad.shape[1] >= 6:
        static_point_occ = ref_pad[:, -1].copy()
    else:
        static_point_occ = np.zeros((need,), dtype=np.float32)

    # anything beyond real path length is off-road / invalid and should be blocked
    if real_len < need:
        static_point_occ[real_len:] = 1.0

    # collapse 0.1m path occupancy -> 1m occupancy bins
    static_occ = static_point_occ.reshape(cfg.max_len_m, int(round(1.0 / cfg.ref_interval_m))).max(axis=-1)
    total_occ = np.repeat(static_occ[None, :], S, axis=0)

    # dynamic conservative occupancy from current/history observations
    hist_occ = build_history_based_occupancy(
        neighbor_histories=neighbor_histories,
        ref_path=ref_pad,
        cfg=cfg,
        neighbor_sizes=neighbor_sizes,
    )
    total_occ = np.maximum(total_occ, hist_occ)

    return total_occ.astype(np.float32)


# =========================
# Plan projection / reconstruction
# =========================
def project_plan_to_ref_path(raw_plan: np.ndarray, ref_path: np.ndarray, cfg: RefineConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project drift planner output onto ref_path.
    Returns:
        snapped_plan_xyyaw: [T,3]
        s: [T]
        ds: [T]
    """
    raw_plan = ensure_numpy(raw_plan).astype(np.float32)
    ref_path = ensure_numpy(ref_path).astype(np.float32)
    Tn = min(len(raw_plan), num_steps(cfg))

    raw_plan = raw_plan[:Tn]
    d = _cdist(raw_plan[:, :2], ref_path[:, :2])
    idx = np.argmin(d, axis=1)

    # keep monotonicity to avoid local backward jumps
    idx = np.maximum.accumulate(idx)

    snapped = ref_path[idx, :3]
    s = idx.astype(np.float32) * cfg.ref_interval_m

    if len(s) >= 2:
        ds = np.diff(s) / cfg.dt
        ds = np.concatenate([ds, [ds[-1]]], axis=0)
    else:
        ds = np.zeros_like(s)

    ds = np.clip(ds, a_min=0.0, a_max=None)
    return snapped.astype(np.float32), s.astype(np.float32), ds.astype(np.float32)


def reconstruct_from_s(s: np.ndarray, ref_path: np.ndarray, cfg: RefineConfig) -> np.ndarray:
    ref_path = ensure_numpy(ref_path).astype(np.float32)
    idx = np.clip((s / cfg.ref_interval_m).astype(np.int32), 0, len(ref_path) - 1)
    return ref_path[idx, :3].astype(np.float32)


# =========================
# Theseus costs (same spirit as GameFormer)
# =========================
def _th_speed_constraint(optim_vars, aux_vars):
    ds = optim_vars[0].tensor
    return ds * (ds < 0)


def _th_acceleration(optim_vars, aux_vars):
    ds = optim_vars[0].tensor
    current_speed = aux_vars[0].tensor[:, 0]
    speed = torch.cat([current_speed[:, None], ds], dim=-1)
    acc = torch.diff(speed) / aux_vars[1].tensor
    return acc


def _th_speed_target(optim_vars, aux_vars):
    ds = optim_vars[0].tensor
    speed_limit = aux_vars[0].tensor
    s = aux_vars[1].tensor
    ref_interval = aux_vars[2].tensor
    idx = (s / ref_interval).long().clip(0, speed_limit.shape[1] - 1)
    target = speed_limit[torch.arange(s.shape[0])[:, None], idx]
    return ds - target


def _th_acceleration_constraint(optim_vars, aux_vars):
    ds = optim_vars[0].tensor
    current_speed = aux_vars[0].tensor[:, 0]
    dt = aux_vars[1].tensor
    min_acc = aux_vars[2].tensor
    max_acc = aux_vars[3].tensor

    speed = torch.cat([current_speed[:, None], ds], dim=-1)
    acc = torch.diff(speed) / dt
    acc = acc * torch.logical_or(acc < min_acc, acc > max_acc)
    return acc


def _th_jerk(optim_vars, aux_vars):
    ds = optim_vars[0].tensor
    current_speed = aux_vars[0].tensor[:, 0]
    current_acc = aux_vars[0].tensor[:, 1]
    dt = aux_vars[1].tensor

    speed = torch.cat([current_speed[:, None], ds], dim=-1)
    acc = torch.diff(speed) / dt
    acc = torch.cat([current_acc[:, None], acc], dim=-1)
    jerk = torch.diff(acc) / dt
    return jerk


def _th_end_condition(optim_vars, aux_vars):
    ds = optim_vars[0].tensor
    dt = aux_vars[1].tensor
    end = aux_vars[0].tensor[:, -1:]
    s = torch.cumsum(ds * dt, dim=-1)
    end_cond = s[:, -1:] - end
    return end_cond * (end_cond.abs() > 3.0)


def _th_safety(optim_vars, aux_vars):
    ds = optim_vars[0].tensor
    dt = aux_vars[0].tensor
    occupancy = aux_vars[1].tensor
    ego_length = aux_vars[2].tensor
    max_len = int(aux_vars[3].tensor.item())

    s = torch.cumsum(ds * dt, dim=-1)
    grid = torch.arange(0, max_len, device=occupancy.device, dtype=torch.float32)
    safety_cost = []
    time_ids = [1, 3, 6, 9, 14, 19, 24, 29]
    time_ids = [t for t in time_ids if t < s.shape[1] and t < occupancy.shape[1]]

    for t in time_ids:
        o = occupancy[:, t]
        err = ((s[:, t, None] + ego_length) - grid) * o
        err = err * ((s[:, t, None] + ego_length) > grid)
        safety_cost.append(torch.sum(err, dim=-1))

    if len(safety_cost) == 0:
        return torch.zeros((ds.shape[0], 1), device=ds.device)

    return torch.stack(safety_cost, dim=1)


# =========================
# Torch fallback objective
# =========================
def torch_objective(
    ds: torch.Tensor,
    current_speed: torch.Tensor,
    current_acc: torch.Tensor,
    pred_s: torch.Tensor,
    occupancy: torch.Tensor,
    speed_limit: torch.Tensor,
    cfg: RefineConfig,
) -> torch.Tensor:
    dt = cfg.dt
    s = torch.cumsum(ds * dt, dim=-1)

    # positive speed
    speed_hard = F.relu(-ds).mean()

    # acceleration
    speed_seq = torch.cat([current_speed[None], ds], dim=0)
    acc = torch.diff(speed_seq) / dt
    accel_cost = (acc ** 2).mean()

    # speed target
    idx = (s / cfg.ref_interval_m).long().clip(0, speed_limit.shape[0] - 1)
    target = speed_limit[idx]
    speed_cost = ((ds - target) ** 2).mean()

    # accel constraint
    accel_hard = (F.relu(cfg.min_accel - acc) ** 2 + F.relu(acc - cfg.max_accel) ** 2).mean()

    # jerk
    acc_seq = torch.cat([current_acc[None], acc], dim=0)
    jerk = torch.diff(acc_seq) / dt
    jerk_cost = (jerk ** 2).mean()

    # safety
    safety_cost = 0.0
    time_ids = [1, 3, 6, 9, 14, 19, 24, 29]
    grid = torch.arange(0, cfg.max_len_m, device=ds.device, dtype=torch.float32)
    valid_ids = [t for t in time_ids if t < len(s) and t < occupancy.shape[0]]
    if len(valid_ids) > 0:
        tmp = []
        for t in valid_ids:
            o = occupancy[t]
            err = ((s[t] + cfg.ego_length_m) - grid) * o
            err = err * ((s[t] + cfg.ego_length_m) > grid)
            tmp.append(err.sum())
        safety_cost = torch.stack(tmp).mean()
    else:
        safety_cost = torch.tensor(0.0, device=ds.device)

    # end condition
    end_cond = s[-1] - pred_s[-1]
    end_cost = (end_cond ** 2) * (torch.abs(end_cond) > 3.0)

    loss = (
        cfg.w_hard_constraint * speed_hard
        + cfg.w_accel * accel_cost
        + cfg.w_speed * speed_cost
        + cfg.w_soft_constraint * accel_hard
        + cfg.w_jerk * jerk_cost
        + cfg.w_hard_constraint * safety_cost
        + cfg.w_end * end_cost
    )
    return loss


# =========================
# Main Refiner
# =========================
class DriftRefiner:
    """
    Version B:
        - no future neighbor prediction
        - uses static + red-light + off-road + current/history occupancy
    """

    def __init__(self, cfg: Optional[RefineConfig] = None, device: str = "cpu"):
        self.cfg = cfg or RefineConfig()
        self.device = torch.device(device)
        self.use_theseus = HAS_THESEUS
        if self.use_theseus:
            self._build_theseus_optimizer()

    def _build_theseus_optimizer(self):
        cfg = self.cfg
        N = num_steps(cfg)

        control_variables = th.Vector(dof=N, name="ds")
        weights = {
            "speed": th.ScaleCostWeight(th.Variable(torch.tensor(cfg.w_speed), name="gain_speed")),
            "accel": th.ScaleCostWeight(th.Variable(torch.tensor(cfg.w_accel), name="gain_accel")),
            "jerk": th.ScaleCostWeight(th.Variable(torch.tensor(cfg.w_jerk), name="gain_jerk")),
            "end": th.ScaleCostWeight(th.Variable(torch.tensor(cfg.w_end), name="gain_end")),
            "soft_constraint": th.ScaleCostWeight(th.Variable(torch.tensor(cfg.w_soft_constraint), name="gain_soft")),
            "hard_constraint": th.ScaleCostWeight(th.Variable(torch.tensor(cfg.w_hard_constraint), name="gain_hard")),
        }

        # aux vars
        current_dyn = th.Variable(torch.empty(1, 2), name="current_dyn")    # [speed, acc]
        occupancy = th.Variable(torch.empty(1, occ_steps(cfg), cfg.max_len_m), name="occupancy")
        speed_limit = th.Variable(torch.empty(1, max_ref_points(cfg)), name="speed_limit")
        ego_pred_plan = th.Variable(torch.empty(1, N), name="s")
        dt_var = th.Variable(torch.tensor(cfg.dt).reshape(1), name="dt")
        ref_interval = th.Variable(torch.tensor(cfg.ref_interval_m).reshape(1), name="ref_interval")
        min_acc = th.Variable(torch.tensor(cfg.min_accel).reshape(1), name="min_acc")
        max_acc = th.Variable(torch.tensor(cfg.max_accel).reshape(1), name="max_acc")
        ego_len = th.Variable(torch.tensor(cfg.ego_length_m).reshape(1), name="ego_len")
        max_len_var = th.Variable(torch.tensor(float(cfg.max_len_m)).reshape(1), name="max_len")

        objective = th.Objective()

        # speed positive
        objective.add(th.AutoDiffCostFunction(
            [control_variables], _th_speed_constraint, N, weights["hard_constraint"],
            autograd_vectorize=True, name="speed_constraint"
        ))

        # accel
        objective.add(th.AutoDiffCostFunction(
            [control_variables], _th_acceleration, N, weights["accel"],
            aux_vars=[current_dyn, dt_var], autograd_vectorize=True, name="acceleration"
        ))

        # speed target
        objective.add(th.AutoDiffCostFunction(
            [control_variables], _th_speed_target, N, weights["speed"],
            aux_vars=[speed_limit, ego_pred_plan, ref_interval], autograd_vectorize=True, name="speed_target"
        ))

        # accel hard
        objective.add(th.AutoDiffCostFunction(
            [control_variables], _th_acceleration_constraint, N, weights["soft_constraint"],
            aux_vars=[current_dyn, dt_var, min_acc, max_acc], autograd_vectorize=True,
            name="acceleration_constraint"
        ))

        # jerk
        objective.add(th.AutoDiffCostFunction(
            [control_variables], _th_jerk, N, weights["jerk"],
            aux_vars=[current_dyn, dt_var], autograd_vectorize=True, name="jerk"
        ))

        # safety
        objective.add(th.AutoDiffCostFunction(
            [control_variables], _th_safety, 8, weights["hard_constraint"],
            aux_vars=[dt_var, occupancy, ego_len, max_len_var], autograd_vectorize=True,
            name="safety"
        ))

        # end condition
        objective.add(th.AutoDiffCostFunction(
            [control_variables], _th_end_condition, 1, weights["end"],
            aux_vars=[ego_pred_plan, dt_var], autograd_vectorize=True, name="end_condition"
        ))

        optimizer = th.GaussNewton(
            objective,
            th.CholeskyDenseSolver,
            max_iterations=cfg.gn_max_iterations,
            step_size=cfg.gn_step_size,
            rel_err_tolerance=cfg.gn_rel_err_tolerance,
        )
        self.layer = th.TheseusLayer(optimizer, vectorize=False).to(self.device)

    def refine(
        self,
        ego_state: np.ndarray,
        raw_plan: np.ndarray,
        ref_path: np.ndarray,
        neighbor_histories: Optional[np.ndarray] = None,
        neighbor_sizes: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Inputs:
            ego_state: [7] preferred -> [x, y, yaw, vx, vy, yaw_rate, ax]
            raw_plan: [T, 3] = [x, y, yaw]
            ref_path: [L, 6] = [x, y, yaw, kappa, v_max, occupancy]
            neighbor_histories: [N, H, D>=2], ego-frame x,y in first two dims
            neighbor_sizes: [N, 2] = [length, width]

        Returns:
            dict with:
                refined_plan: [T, 3]
                snapped_plan: [T, 3]
                s_refined: [T]
                ds_refined: [T]
                occupancy: [S, max_len_m]
        """
        cfg = self.cfg
        ref_path = ensure_numpy(ref_path).astype(np.float32)

        # 1) project raw plan to ref path
        snapped_plan, pred_s, init_ds = project_plan_to_ref_path(raw_plan, ref_path, cfg)

        # 2) build occupancy
        occupancy = build_total_occupancy(
            ref_path=ref_path,
            cfg=cfg,
            neighbor_histories=neighbor_histories,
            neighbor_sizes=neighbor_sizes,
        )

        # mask occupancy behind initial predicted s, same spirit as GameFormer
        if len(pred_s) > 1:
            grid = np.arange(0, cfg.max_len_m, dtype=np.float32)[None, None, :]
            s_for_mask = pred_s[1:min(1 + occ_steps(cfg), len(pred_s))]
            s_for_mask = s_for_mask[None, :, None]
            occ_local = occupancy[:len(s_for_mask[0])]
            mask = grid > s_for_mask
            occupancy[:len(occ_local)] = occ_local * mask[0]
        else:
            occupancy[:] = 0.0

        # 3) optimize ds
        speed0, acc0 = extract_speed_acc_from_ego_state(ego_state)

        if self.use_theseus:
            s_opt, ds_opt = self._solve_theseus(
                current_speed=speed0,
                current_acc=acc0,
                init_ds=init_ds,
                pred_s=pred_s,
                occupancy=occupancy,
                speed_limit=ref_path[:, 4],
            )
        else:
            s_opt, ds_opt = self._solve_torch(
                current_speed=speed0,
                current_acc=acc0,
                init_ds=init_ds,
                pred_s=pred_s,
                occupancy=occupancy,
                speed_limit=ref_path[:, 4],
            )

        # 4) reconstruct
        refined_plan = reconstruct_from_s(s_opt, ref_path, cfg)

        return {
            "refined_plan": refined_plan.astype(np.float32),
            "snapped_plan": snapped_plan.astype(np.float32),
            "s_refined": s_opt.astype(np.float32),
            "ds_refined": ds_opt.astype(np.float32),
            "occupancy": occupancy.astype(np.float32),
        }

    def _solve_theseus(
        self,
        current_speed: float,
        current_acc: float,
        init_ds: np.ndarray,
        pred_s: np.ndarray,
        occupancy: np.ndarray,
        speed_limit: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        N = num_steps(cfg)

        ds = np.clip(init_ds[:N], 0.0, None)
        if len(ds) < N:
            ds = np.concatenate([ds, np.repeat(ds[-1] if len(ds) else 0.0, N - len(ds))])

        pred_s = pred_s[:N]
        if len(pred_s) < N:
            pred_s = np.concatenate([pred_s, np.repeat(pred_s[-1] if len(pred_s) else 0.0, N - len(pred_s))])

        occ = occupancy[:occ_steps(cfg)]
        if len(occ) < occ_steps(cfg):
            occ = np.concatenate([occ, np.repeat(occ[-1:], occ_steps(cfg) - len(occ), axis=0)], axis=0)

        spd = speed_limit[:max_ref_points(cfg)]
        if len(spd) < max_ref_points(cfg):
            spd = np.concatenate([spd, np.repeat(spd[-1], max_ref_points(cfg) - len(spd))])

        planner_inputs = {
            "ds": torch.from_numpy(ds).float().unsqueeze(0).to(self.device),
            "s": torch.from_numpy(pred_s).float().unsqueeze(0).to(self.device),
            "occupancy": torch.from_numpy(occ).float().unsqueeze(0).to(self.device),
            "current_dyn": torch.tensor([[current_speed, current_acc]], dtype=torch.float32, device=self.device),
            "speed_limit": torch.from_numpy(spd).float().unsqueeze(0).to(self.device),
            "dt": torch.tensor([cfg.dt], dtype=torch.float32, device=self.device),
            "ref_interval": torch.tensor([cfg.ref_interval_m], dtype=torch.float32, device=self.device),
            "min_acc": torch.tensor([cfg.min_accel], dtype=torch.float32, device=self.device),
            "max_acc": torch.tensor([cfg.max_accel], dtype=torch.float32, device=self.device),
            "ego_len": torch.tensor([cfg.ego_length_m], dtype=torch.float32, device=self.device),
            "max_len": torch.tensor([float(cfg.max_len_m)], dtype=torch.float32, device=self.device),
        }

        _, info = self.layer.forward(planner_inputs, optimizer_kwargs={"track_best_solution": True})
        ds_opt = info.best_solution["ds"].clamp(min=0).squeeze(0).detach().cpu().numpy()
        s_opt = np.cumsum(ds_opt * cfg.dt)
        return s_opt, ds_opt

    def _solve_torch(
        self,
        current_speed: float,
        current_acc: float,
        init_ds: np.ndarray,
        pred_s: np.ndarray,
        occupancy: np.ndarray,
        speed_limit: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        N = num_steps(cfg)

        ds0 = np.clip(init_ds[:N], 0.0, None)
        if len(ds0) < N:
            fill = ds0[-1] if len(ds0) else 0.0
            ds0 = np.concatenate([ds0, np.repeat(fill, N - len(ds0))])

        pred_s = pred_s[:N]
        if len(pred_s) < N:
            fill = pred_s[-1] if len(pred_s) else 0.0
            pred_s = np.concatenate([pred_s, np.repeat(fill, N - len(pred_s))])

        ds = torch.tensor(ds0, dtype=torch.float32, device=self.device, requires_grad=True)
        pred_s_t = torch.tensor(pred_s, dtype=torch.float32, device=self.device)
        occupancy_t = torch.tensor(occupancy[:occ_steps(cfg)], dtype=torch.float32, device=self.device)
        speed_limit_t = torch.tensor(speed_limit[:max_ref_points(cfg)], dtype=torch.float32, device=self.device)
        current_speed_t = torch.tensor(float(current_speed), dtype=torch.float32, device=self.device)
        current_acc_t = torch.tensor(float(current_acc), dtype=torch.float32, device=self.device)

        optimizer = torch.optim.Adam([ds], lr=cfg.fallback_lr)

        best_loss = float("inf")
        best_ds = None

        for _ in range(cfg.fallback_opt_iters):
            optimizer.zero_grad()
            loss = torch_objective(
                ds=ds,
                current_speed=current_speed_t,
                current_acc=current_acc_t,
                pred_s=pred_s_t,
                occupancy=occupancy_t,
                speed_limit=speed_limit_t,
                cfg=cfg,
            )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                ds.clamp_(min=0.0)

            lv = float(loss.detach().cpu().item())
            if lv < best_loss:
                best_loss = lv
                best_ds = ds.detach().clone()

        ds_opt = best_ds.cpu().numpy() if best_ds is not None else ds.detach().cpu().numpy()
        s_opt = np.cumsum(ds_opt * cfg.dt)
        return s_opt, ds_opt


# =========================
# Example
# =========================
if __name__ == "__main__":
    cfg = RefineConfig()
    refiner = DriftRefiner(cfg=cfg, device="cpu")

    # Dummy ref path [x, y, yaw, kappa]
    L = max_ref_points(cfg)
    x = np.linspace(0, cfg.max_len_m, L, dtype=np.float32)
    y = np.zeros_like(x)
    yaw = np.zeros_like(x)
    kappa = np.zeros_like(x)
    ref_path_raw = np.stack([x, y, yaw, kappa], axis=-1)

    # Add metadata: speed limit + static occupancy
    ref_path = finalize_ref_path(
        ref_path_xyyawkappa=ref_path_raw,
        cfg=cfg,
        target_speed_mps=10.0,
        red_light_polylines_ego=None,
        static_obstacles_ego=None,
    )

    # Raw drift plan
    Tn = num_steps(cfg)
    raw_plan = np.stack([
        np.linspace(0, 18, Tn, dtype=np.float32),
        0.2 * np.sin(np.linspace(0, 2.0, Tn)).astype(np.float32),
        np.zeros(Tn, dtype=np.float32),
    ], axis=-1)

    # Ego state [x, y, yaw, vx, vy, yaw_rate, ax]
    ego_state = np.array([0, 0, 0, 5.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # Neighbor histories [N, H, D>=2], ego frame
    H = 6
    neighbor_histories = np.zeros((2, H, 2), dtype=np.float32)
    # one car near centerline, currently around s=9m
    neighbor_histories[0, :, 0] = np.linspace(8.2, 9.0, H)
    neighbor_histories[0, :, 1] = 0.1
    # one car away from centerline
    neighbor_histories[1, :, 0] = np.linspace(12.0, 12.5, H)
    neighbor_histories[1, :, 1] = 3.5

    neighbor_sizes = np.array([
        [4.5, 2.0],
        [4.5, 2.0],
    ], dtype=np.float32)

    out = refiner.refine(
        ego_state=ego_state,
        raw_plan=raw_plan,
        ref_path=ref_path,
        neighbor_histories=neighbor_histories,
        neighbor_sizes=neighbor_sizes,
    )

    print("refined_plan shape:", out["refined_plan"].shape)
    print("s_refined[:5] =", out["s_refined"][:5])
    print("ds_refined[:5] =", out["ds_refined"][:5])
    print("occupancy shape:", out["occupancy"].shape)