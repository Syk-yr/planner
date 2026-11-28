"""Candidate-set diagnostics at a single planning instant, before mode selection."""

import math

import numpy as np
import torch


# Rear-axle kinematic bicycle screen. The steering bound is the default of
# BatchKinematicBicycleModel. Lateral speed tolerance is an evaluation choice.
MAX_STEER_RAD = math.pi / 3
MAX_LATERAL_SPEED_MPS = 0.5
CHECKS = ("valid_pose", "on_road", "collision_free", "comfortable", "bicycle_consistent")


def pairwise_displacements(xy):
    """Unordered distinct pairs of a [B, M, T, 2] tensor, in metres."""
    i, j = torch.triu_indices(xy.shape[1], xy.shape[1], offset=1, device=xy.device)
    distance = torch.linalg.vector_norm(xy[:, i] - xy[:, j], dim=-1)
    return i, j, distance.mean(dim=-1), distance[..., -1]


def _motion_checks(states, dt, ego):
    from hdp_nuplan.planner.pdm_score.scoring.pdm_comfort_metrics import ego_is_comfortable
    from hdp_nuplan.planner.pdm_score.utils.pdm_enums import StateIndex as S

    xy = states[..., S.POINT]
    yaw = np.unwrap(states[..., S.HEADING], axis=1)
    direction = np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)
    normal = np.stack((-np.sin(yaw), np.cos(yaw)), axis=-1)
    v0 = ego.dynamic_car_state.rear_axle_velocity_2d
    a0 = ego.dynamic_car_state.rear_axle_acceleration_2d
    # Derive accelerations in the map frame, then project them onto each
    # pose's own axes. nuPlan's measured initial velocity is in vehicle axes.
    velocity = np.gradient(xy, dt, axis=1, edge_order=2)
    velocity[:, 0] = v0.x * direction[:, 0] + v0.y * normal[:, 0]
    accel = np.gradient(velocity, dt, axis=1, edge_order=2)
    states[..., S.ACCELERATION_X] = (accel * direction).sum(axis=-1)
    states[..., S.ACCELERATION_Y] = (accel * normal).sum(axis=-1)
    states[:, 0, S.ACCELERATION_2D] = [a0.x, a0.y]
    comfortable = ego_is_comfortable(states, np.arange(states.shape[1]) * dt).all(axis=1)

    delta = np.diff(xy, axis=1)
    mid_yaw = (yaw[:, :-1] + yaw[:, 1:]) / 2
    lateral_speed = (-delta[..., 0] * np.sin(mid_yaw) + delta[..., 1] * np.cos(mid_yaw)) / dt
    # Circular-arc chord identity avoids dividing by speed at a stop.
    wheelbase = ego.car_footprint.vehicle_parameters.wheel_base
    turn = 2 * np.abs(np.sin(np.diff(yaw, axis=1) / 2))
    max_turn = np.linalg.norm(delta, axis=-1) * math.tan(MAX_STEER_RAD) / wheelbase
    bicycle = (np.abs(lateral_speed) <= MAX_LATERAL_SPEED_MPS) & (turn <= max_turn + 1e-6)
    return comfortable, bicycle.all(axis=1)


def candidate_checks(pred_local, planner_input, map_api, dt):
    """Check every predicted future pose with current scene information only."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from hdp_nuplan.planner.pdm_score.observation.pdm_observation import PDMObservation
    from hdp_nuplan.planner.pdm_score.observation.pdm_observation_utils import get_drivable_area_map
    from hdp_nuplan.planner.pdm_score.utils.pdm_array_representation import (
        coords_array_to_polygon_array, local_xycs_to_global_xycs,
        state_array_to_coords_array, xycs_to_states,
    )

    if pred_local.ndim != 3 or pred_local.shape[-1] != 4:
        raise ValueError("Expected [M,T,4] local rear-axle x/y/cos/sin")
    m, steps, _ = pred_local.shape
    if not m or steps < 3 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Require at least one candidate, three future poses and a positive finite dt")
    pred = pred_local.detach().to(device="cpu", dtype=torch.float64)
    valid = (torch.isfinite(pred).all(dim=-1) & (pred[..., 2:].norm(dim=-1) > 1e-6)).all(dim=1)
    masks = {key: np.zeros(m, dtype=bool) for key in CHECKS}
    masks["valid_pose"] = valid.numpy()
    if not valid.any():
        return masks

    ego, tracks = planner_input.history.current_state
    sampling = TrajectorySampling(num_poses=steps, interval_length=dt)
    # Promote before adding the map origin; float32 global metres can quantize accelerations.
    world = local_xycs_to_global_xycs(pred[valid][None], ego, pred_is_rear_axle=True)[0].numpy()
    states = xycs_to_states(world, ego, sampling, pred_is_rear_axle=True, input_includes_current=False)
    comfortable, bicycle = _motion_checks(states, dt, ego)
    vehicle = ego.car_footprint.vehicle_parameters
    corners = state_array_to_coords_array(states[:, 1:], vehicle)
    radius = float(np.linalg.norm(corners - ego.center.array, axis=-1).max()) + 1.0
    road = get_drivable_area_map(map_api, ego, map_radius=max(50.0, radius))
    if not len(road):
        raise ValueError("Map query returned no drivable polygons")
    points = corners[..., :4, :]
    on_road = road.points_in_polygons(points.reshape(-1, 2)).any(axis=0)
    on_road = on_road.reshape(points.shape[:-1]).all(axis=(1, 2))

    # Use physical tracked objects only, with PDM's constant-velocity forecast
    # and nearest-object caps. The observation is sampled at each candidate time.
    observation = PDMObservation(sampling, sampling, map_radius=0, observation_sample_res=1)
    observation.update(ego, tracks, [], {})
    footprints = coords_array_to_polygon_array(corners)
    collision_free = np.ones(len(world), dtype=bool)
    for t in range(steps):
        candidate_indices, _ = observation[t + 1].query(footprints[:, t], predicate="intersects")
        collision_free[candidate_indices] = False

    for key, values in (("on_road", on_road), ("collision_free", collision_free),
                        ("comfortable", comfortable), ("bicycle_consistent", bicycle)):
        masks[key][valid.numpy()] = values
    return masks


def scene_metrics(pred_local, masks):
    """One row per decision. An undefined pair mean is represented by null."""
    valid = np.asarray(masks["valid_pose"])
    if any(mask.shape != (len(pred_local),) or mask.dtype != np.bool_ for mask in masks.values()):
        raise ValueError("Constraint masks must be boolean vectors with one entry per candidate")
    feasible = np.logical_and.reduce([masks[key] for key in CHECKS])
    row = {"num_candidates": len(pred_local), "num_feasible": int(feasible.sum())}
    row.update({f"num_{key}": int(masks[key].sum()) for key in CHECKS})
    for name, mask in (("feasible", feasible), ("all", valid)):
        ade = fde = None
        if mask.sum() >= 2:
            xy = pred_local.detach().cpu()[torch.from_numpy(mask), :, :2].float()
            _, _, pair_ade, pair_fde = pairwise_displacements(xy[None])
            ade, fde = pair_ade.mean().item(), pair_fde.mean().item()
        row[f"{name}_pair_ade_m"] = ade
        row[f"{name}_pair_fde_m"] = fde
    return row


def summarize_scenes(rows):
    if not rows:
        raise ValueError("No evaluated scenarios")
    total = sum(r["num_candidates"] for r in rows)
    feasible = sum(r["num_feasible"] for r in rows)
    any_ok = sum(r["num_feasible"] > 0 for r in rows)
    paired = [r for r in rows if r["num_feasible"] >= 2]
    result = {
        "num_scenarios": len(rows), "num_candidates": total, "num_feasible": feasible,
        "feasible_candidate_fraction": feasible / total,
        "num_scenarios_with_feasible": any_ok, "scene_has_feasible_fraction": any_ok / len(rows),
        "num_scenarios_with_feasible_pair": len(paired),
        "num_feasible_pairs": sum(r["num_feasible"] * (r["num_feasible"] - 1) // 2 for r in paired),
    }
    for key in CHECKS:
        result[f"num_{key}"] = sum(r[f"num_{key}"] for r in rows)
    for metric in ("ade", "fde"):
        key = f"feasible_pair_{metric}_m"
        result[key] = sum(r[key] for r in paired) / len(paired) if paired else None
        key = f"all_pair_{metric}_m"
        available = [r[key] for r in rows if r[key] is not None and np.isfinite(r[key])]
        result[key] = sum(available) / len(available) if available else None
        result[f"{key}_on_feasible_pair_scenes"] = sum(r[key] for r in paired) / len(paired) if paired else None
    return result
