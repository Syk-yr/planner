import numpy as np
from typing import Dict, Optional

from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.abstract_map_objects import LaneGraphEdgeMapObject
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from hdp_nuplan.planner.pdm_score.pdm_scorer import (
    PDMScorer,
    extract_pdm_score_details,
)
from hdp_nuplan.planner.pdm_score.observation.pdm_observation import PDMObservation
from hdp_nuplan.planner.pdm_score.observation.pdm_occupancy_map import PDMOccupancyMap
from hdp_nuplan.planner.pdm_score.utils.pdm_path import PDMPath

from hdp_nuplan.planner.pdm_score.utils.pdm_array_representation import ego_to_state_array

def build_gt_pdm_states_from_scenario(
    scenario,
    proposal_sampling,
):
    """
    return:
        states: [1, num_poses + 1, StateIndex.size()]
        xycs:   [num_poses + 1, 4] global rear-axle x,y,cos,sin
    """
    current_ego_state = scenario.initial_ego_state

    future_states = list(
        scenario.get_ego_future_trajectory(
            iteration=0,
            num_samples=proposal_sampling.num_poses,
            time_horizon=proposal_sampling.num_poses * proposal_sampling.interval_length,
        )
    )

    ego_states = [current_ego_state] + future_states

    if len(ego_states) < proposal_sampling.num_poses + 1:
        raise RuntimeError(
            f"Not enough GT states: got {len(ego_states)}, "
            f"need {proposal_sampling.num_poses + 1}"
        )

    ego_states = ego_states[: proposal_sampling.num_poses + 1]

    states = np.stack(
        [ego_to_state_array(s) for s in ego_states],
        axis=0,
    )[None].astype(np.float64)

    xycs = np.asarray(
        [
            [
                s.rear_axle.x,
                s.rear_axle.y,
                np.cos(s.rear_axle.heading),
                np.sin(s.rear_axle.heading),
            ]
            for s in ego_states
        ],
        dtype=np.float32,
    )

    return states, xycs

def compute_gt_kinematic_summary(gt_states: np.ndarray, dt: float = 0.1):
    """
    gt_states: [T, 11]
    """
    x = gt_states[:, 0]
    y = gt_states[:, 1]
    yaw = np.unwrap(gt_states[:, 2])
    vx = gt_states[:, 3]
    vy = gt_states[:, 4]
    ax = gt_states[:, 5]
    ay = gt_states[:, 6]
    yaw_rate = gt_states[:, 9]
    yaw_acc = gt_states[:, 10]

    speed = np.hypot(vx, vy)
    acc = np.hypot(ax, ay)
    path_len = np.linalg.norm(
        np.stack([np.diff(x), np.diff(y)], axis=-1),
        axis=-1,
    ).sum()

    jerk = np.zeros_like(acc)
    jerk[1:] = np.diff(acc) / dt

    return {
        "gt_path_length": np.asarray([path_len], dtype=np.float32),
        "gt_displacement": np.asarray(
            [np.hypot(x[-1] - x[0], y[-1] - y[0])],
            dtype=np.float32,
        ),
        "gt_mean_speed": np.asarray([speed.mean()], dtype=np.float32),
        "gt_max_speed": np.asarray([speed.max()], dtype=np.float32),
        "gt_max_acc": np.asarray([acc.max()], dtype=np.float32),
        "gt_max_jerk": np.asarray([np.abs(jerk).max()], dtype=np.float32),
        "gt_max_abs_yaw_rate": np.asarray([np.abs(yaw_rate).max()], dtype=np.float32),
        "gt_max_abs_yaw_acc": np.asarray([np.abs(yaw_acc).max()], dtype=np.float32),
        "gt_total_yaw_change": np.asarray([np.abs(yaw[-1] - yaw[0])], dtype=np.float32),
    }

class PDMLabelBuilder:
    def __init__(
        self,
        proposal_num_poses: int = 40,
        proposal_interval: float = 0.1,
        trajectory_num_poses: int = 80,
        map_radius: float = 50.0,
    ):
        self.proposal_sampling = TrajectorySampling(
            num_poses=proposal_num_poses,
            interval_length=proposal_interval,
        )
        self.trajectory_sampling = TrajectorySampling(
            num_poses=trajectory_num_poses,
            interval_length=proposal_interval,
        )
        self.map_radius = map_radius
        self.scorer = PDMScorer(self.proposal_sampling)
        self.proposal_num_poses = proposal_num_poses

    def build_gt_label(
        self,
        scenario,
        route_roadblock_ids,
        traffic_light_data,
    ) -> Dict[str, np.ndarray]:
        ego_state = scenario.initial_ego_state
        map_api = scenario.map_api
        observation = scenario.initial_tracked_objects

        route_lane_dict = self._build_route_lane_dict(
            map_api,
            route_roadblock_ids,
        )

        drivable_area_map = self._build_drivable_area_map(
            map_api,
            ego_state,
        )

        centerline = self._build_centerline(
            ego_state,
            route_lane_dict,
        )

        pdm_observation = PDMObservation(
            self.trajectory_sampling,
            self.proposal_sampling,
            self.map_radius,
        )
        pdm_observation.update(
            ego_state,
            observation,
            traffic_light_data,
            route_lane_dict,
        )

        gt_states, gt_xycs = build_gt_pdm_states_from_scenario(
            scenario,
            self.proposal_sampling,
        )

        scores = self.scorer.score_proposals(
            states=gt_states,
            initial_ego_state=ego_state,
            observation=pdm_observation,
            centerline=centerline,
            route_lane_dict=route_lane_dict,
            drivable_area_map=drivable_area_map,
            map_api=map_api,
        )

        label = extract_pdm_score_details(self.scorer, scores)

        # 加 gt_ 前缀，避免和后续 candidate_pdm_score 混淆
        label = {f"gt_{k}": v for k, v in label.items()}

        label["gt_pdm_states_global"] = gt_states[0].astype(np.float32)
        label["gt_pdm_xycs_global"] = gt_xycs.astype(np.float32)
        label["gt_pdm_valid"] = np.asarray([1], dtype=np.bool_)
        label["gt_pdm_error_code"] = np.asarray([""], dtype="<U128")
        label.update(
            compute_gt_kinematic_summary(
                gt_states[0],
                dt=self.proposal_sampling.interval_length,
            )
        )

        return label

    def _build_route_lane_dict(
        self,
        map_api: AbstractMap,
        route_roadblock_ids,
    ) -> Dict[str, LaneGraphEdgeMapObject]:
        route_lane_dict = {}

        for roadblock_id in route_roadblock_ids:
            roadblock = map_api.get_map_object(
                roadblock_id,
                SemanticMapLayer.ROADBLOCK,
            )
            if roadblock is None:
                roadblock = map_api.get_map_object(
                    roadblock_id,
                    SemanticMapLayer.ROADBLOCK_CONNECTOR,
                )
            if roadblock is None:
                continue

            for lane in roadblock.interior_edges:
                route_lane_dict[lane.id] = lane

        if len(route_lane_dict) == 0:
            raise RuntimeError("Empty route_lane_dict.")

        return route_lane_dict

    def _build_drivable_area_map(
        self,
        map_api: AbstractMap,
        ego_state: EgoState,
    ) -> PDMOccupancyMap:
        layers = [
            SemanticMapLayer.LANE,
            SemanticMapLayer.LANE_CONNECTOR,
        ]

        objects = map_api.get_proximal_map_objects(
            ego_state.center.point,
            self.map_radius,
            layers,
        )

        tokens = []
        polygons = []

        for layer in layers:
            for obj in objects.get(layer, []):
                tokens.append(obj.id)
                polygons.append(obj.polygon)

        if len(tokens) == 0:
            raise RuntimeError("No drivable polygons found.")

        return PDMOccupancyMap(tokens, polygons)

    def _build_centerline(
        self,
        ego_state: EgoState,
        route_lane_dict: Dict[str, LaneGraphEdgeMapObject],
    ) -> PDMPath:
        current_lane = self._find_current_lane(ego_state, route_lane_dict)

        lanes = [current_lane]
        visited = {current_lane.id}

        for _ in range(30):
            next_lanes = [
                lane
                for lane in lanes[-1].outgoing_edges
                if lane.id in route_lane_dict and lane.id not in visited
            ]

            if len(next_lanes) == 0:
                break

            next_lane = min(
                next_lanes,
                key=lambda lane: self._lane_heading_error(lane, ego_state),
            )

            lanes.append(next_lane)
            visited.add(next_lane.id)

        path = []
        for lane in lanes:
            if len(path) == 0:
                path.extend(lane.baseline_path.discrete_path)
            else:
                path.extend(lane.baseline_path.discrete_path[1:])

        if len(path) < 2:
            path = current_lane.baseline_path.discrete_path

        return PDMPath(path)

    def _find_current_lane(
        self,
        ego_state: EgoState,
        route_lane_dict: Dict[str, LaneGraphEdgeMapObject],
    ) -> LaneGraphEdgeMapObject:
        containing = []

        for lane in route_lane_dict.values():
            try:
                if lane.contains_point(ego_state.rear_axle.point):
                    containing.append(lane)
            except Exception:
                pass

            try:
                if lane.polygon.intersects(ego_state.car_footprint.geometry):
                    containing.append(lane)
            except Exception:
                pass

        if len(containing) > 0:
            return min(
                containing,
                key=lambda lane: self._lane_heading_error(lane, ego_state),
            )

        return min(
            route_lane_dict.values(),
            key=lambda lane: lane.polygon.distance(ego_state.car_footprint.geometry),
        )

    @staticmethod
    def _lane_heading_error(lane, ego_state: EgoState) -> float:
        path = lane.baseline_path.discrete_path
        ego_xy = np.array([ego_state.rear_axle.x, ego_state.rear_axle.y])

        lane_xy = np.asarray([[p.x, p.y] for p in path], dtype=np.float64)
        idx = int(np.linalg.norm(lane_xy - ego_xy[None], axis=-1).argmin())

        diff = path[idx].heading - ego_state.rear_axle.heading
        return abs(float(np.arctan2(np.sin(diff), np.cos(diff))))
    
    def _empty_pdm_gt_label(self, error_msg: str):
        T = getattr(self, "num_future_poses", 80)

        return {
            "gt_pdm_valid": np.asarray([0], dtype=np.bool_),
            "gt_pdm_error_code": np.asarray([str(error_msg)[:128]], dtype="<U128"),

            "gt_pdm_score": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_multiplicative_score": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_weighted_score": np.asarray([-1.0], dtype=np.float32),

            "gt_pdm_no_at_fault_collision": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_drivable_area_compliance": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_driving_direction_compliance": np.asarray([-1.0], dtype=np.float32),

            "gt_pdm_progress_raw": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_progress_normalized": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_ttc": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_comfortable": np.asarray([-1.0], dtype=np.float32),

            "gt_pdm_collision_time_idx": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_ttc_time_idx": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_collision_time_s": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_ttc_time_s": np.asarray([-1.0], dtype=np.float32),

            "gt_pdm_ego_multiple_lanes_ratio": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_ego_non_drivable_ratio": np.asarray([-1.0], dtype=np.float32),
            "gt_pdm_ego_oncoming_ratio": np.asarray([-1.0], dtype=np.float32),

            "gt_pdm_states_global": np.zeros((self.proposal_num_poses + 1, 11), dtype=np.float32),
            "gt_pdm_xycs_global": np.zeros((self.proposal_num_poses + 1, 4), dtype=np.float32),
        }