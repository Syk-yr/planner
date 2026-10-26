"""Navigation route extraction for route-conditioned planners.

The Drift ``RouteEncoder`` consumes the same route representation as HDP: up to
``route_num`` lane centrelines, each resampled to ``lane_len`` points in the ego
frame, with ``(x, y, dx, dy)`` per point.  Only those four channels are used by
the encoder, so no lane boundaries / traffic-light channels are extracted here.

Route road-block ids are part of the planner interface (not privileged future
information), hence they can be used to build the navigation condition.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

import numpy as np
import numpy.typing as npt
from pyquaternion import Quaternion
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.maps.abstract_map import AbstractMap, SemanticMapLayer
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.database.maps_db.gpkg_mapsdb import MAP_LOCATIONS

NUPLAN_MAPS_ROOT = os.environ.get("NUPLAN_MAPS_ROOT")

ROUTE_NUM = 25
LANE_LEN = 20
ROUTE_RADIUS = 100.0


@lru_cache(maxsize=16)
def get_map_api(map_name: str) -> AbstractMap:
    """Load and cache the nuPlan map of a location."""
    if map_name not in MAP_LOCATIONS:
        raise ValueError(f"Unknown nuPlan map location {map_name!r}")
    return get_maps_api(NUPLAN_MAPS_ROOT, "nuplan-maps-v1.0", map_name)


def _interpolate_points(points: npt.NDArray[np.float64], num_points: int) -> npt.NDArray[np.float64]:
    """Resample a polyline to ``num_points`` equally spaced points."""
    if points.shape[0] == 1:
        return np.repeat(points, num_points, axis=0)

    segment = np.linalg.norm(np.diff(points, axis=0), axis=-1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment)])
    if cumulative[-1] < 1e-6:
        return np.repeat(points[:1], num_points, axis=0)

    distance = np.linspace(0.0, cumulative[-1], num_points)
    return np.stack(
        [
            np.interp(distance, cumulative, points[:, 0]),
            np.interp(distance, cumulative, points[:, 1]),
        ],
        axis=-1,
    )


def _to_ego_frame(
    points: npt.NDArray[np.float64],
    ego_pose: StateSE2,
) -> npt.NDArray[np.float64]:
    """Rotate / translate global ``(x, y)`` points into the ego frame."""
    delta = points - np.array([ego_pose.x, ego_pose.y], dtype=np.float64)
    cos_h, sin_h = np.cos(ego_pose.heading), np.sin(ego_pose.heading)
    return np.stack(
        [
            cos_h * delta[:, 0] + sin_h * delta[:, 1],
            -sin_h * delta[:, 0] + cos_h * delta[:, 1],
        ],
        axis=-1,
    )


def _polyline(map_object) -> Optional[npt.NDArray[np.float64]]:
    baseline = getattr(map_object, "baseline_path", None)
    if baseline is None:
        return None
    discrete = baseline.discrete_path
    if len(discrete) < 2:
        return None
    return np.array([[node.x, node.y] for node in discrete], dtype=np.float64)


def extract_route_lanes(
    map_api: AbstractMap,
    ego_pose: StateSE2,
    roadblock_ids: Sequence[str],
    route_num: int = ROUTE_NUM,
    lane_len: int = LANE_LEN,
    radius: float = ROUTE_RADIUS,
) -> npt.NDArray[np.float32]:
    """Extract the route centreline, ``[route_num, lane_len, 4]`` in ego frame."""
    route_lanes = np.zeros((route_num, lane_len, 4), dtype=np.float32)

    route_blocks = {str(roadblock_id) for roadblock_id in roadblock_ids if roadblock_id is not None}
    if not route_blocks:
        return route_lanes

    layers = [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]
    map_objects = map_api.get_proximal_map_objects(point=ego_pose.point, radius=radius, layers=layers)

    ego_xy = np.array([ego_pose.x, ego_pose.y], dtype=np.float64)
    candidates: List[tuple] = []
    for layer in layers:
        for map_object in map_objects.get(layer, []):
            block_id = str(map_object.get_roadblock_id())
            if block_id not in route_blocks:
                continue
            points = _polyline(map_object)
            if points is None:
                continue
            distance = np.linalg.norm(points - ego_xy, axis=-1).min()
            candidates.append((distance, str(map_object.id), points))

    candidates.sort(key=lambda item: (item[0], item[1]))
    for idx, (_, _, points) in enumerate(candidates[:route_num]):
        local = _to_ego_frame(_interpolate_points(points, lane_len), ego_pose)
        direction = np.zeros_like(local)
        direction[:-1] = local[1:] - local[:-1]
        route_lanes[idx] = np.concatenate([local, direction], axis=-1).astype(np.float32)

    return route_lanes


def route_lanes_from_scene_dict(
    scene_dict_list: List[Dict],
    num_history_frames: int,
) -> npt.NDArray[np.float32]:
    """Build route lanes from a NAVSIM scene frame dictionary."""
    frame = scene_dict_list[num_history_frames - 1]
    roadblock_ids = frame.get("roadblock_ids")
    if roadblock_ids is None or len(roadblock_ids) == 0:
        return np.zeros((ROUTE_NUM, LANE_LEN, 4), dtype=np.float32)

    translation = frame["ego2global_translation"]
    rotation = Quaternion(*frame["ego2global_rotation"])
    ego_pose = StateSE2(float(translation[0]), float(translation[1]), float(rotation.yaw_pitch_roll[0]))
    return extract_route_lanes(get_map_api(frame["map_location"]), ego_pose, roadblock_ids)
