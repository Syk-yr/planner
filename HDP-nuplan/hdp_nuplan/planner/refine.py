from __future__ import annotations

from math import cos, sin
from typing import Iterable, List, Optional, Sequence

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


def _load_external_symbols():
    from hdp_nuplan.planner.pdm_planner.pdm_str_closed_planner import (
        STRClosedPlanner,
    )
    from hdp_nuplan.planner.pdm_planner.proposal.batch_idm_policy import (
        BatchIDMPolicy,
    )

    return STRClosedPlanner, BatchIDMPolicy


def _none_or_float_list(value, default: Optional[Sequence[float]]) -> Optional[List[float]]:
    if value is None:
        return None if default is None else [float(v) for v in default]
    if isinstance(value, str):
        if value.lower() in {"none", "null", ""}:
            return None
        return [float(v.strip()) for v in value.split(",") if v.strip()]
    if isinstance(value, Iterable):
        return [float(v) for v in value]
    return [float(value)]


def _float_or_list(value, default):
    if value is None:
        value = default
    if isinstance(value, str):
        return [float(v.strip()) for v in value.split(",") if v.strip()]
    if isinstance(value, Iterable):
        return [float(v) for v in value]
    return float(value)


class _ProvidedTrajectoryGenerator:
    def initialize(self, initialization: PlannerInitialization) -> None:
        self.initialization = initialization

    def predict_states(self, planner_input: PlannerInput):
        raise RuntimeError("ExternalSTRPDMRefiner requires scorer-selected states.")


class ExternalSTRPDMRefiner:
    """
    Adapter around the local vendored StateTransformer STRClosedPlanner.

    The vendored planner builds PDM proposals from the route and from the
    provided model trajectory, simulates them with IDM/LQR, scores them with
    PDM closed-loop metrics, and optionally applies emergency braking.
    """

    def __init__(self, config) -> None:
        STRClosedPlanner, BatchIDMPolicy = _load_external_symbols()

        trajectory_sampling = TrajectorySampling(
            num_poses=int(getattr(config, "refine_trajectory_num_poses", 80)),
            interval_length=float(getattr(config, "refine_trajectory_interval", 0.1)),
        )
        proposal_sampling = TrajectorySampling(
            num_poses=int(getattr(config, "refine_proposal_num_poses", 40)),
            interval_length=float(getattr(config, "refine_proposal_interval", 0.1)),
        )

        speed_limit_fraction = _float_or_list(
            getattr(config, "refine_speed_limit_fraction", None),
            [0.2, 0.4, 0.6, 0.8, 1.0],
        )
        idm_policy = BatchIDMPolicy(
            fallback_target_velocity=float(getattr(config, "refine_fallback_target_velocity", 15.0)),
            speed_limit_fraction=speed_limit_fraction,
            min_gap_to_lead_agent=float(getattr(config, "refine_min_gap_to_lead_agent", 1.0)),
            headway_time=float(getattr(config, "refine_headway_time", 1.5)),
            accel_max=float(getattr(config, "refine_accel_max", 1.5)),
            decel_max=float(getattr(config, "refine_decel_max", 3.0)),
        )
        str_idm_policy = BatchIDMPolicy(
            fallback_target_velocity=float(getattr(config, "refine_str_fallback_target_velocity", 15.0)),
            speed_limit_fraction=_float_or_list(
                getattr(config, "refine_str_speed_limit_fraction", None),
                speed_limit_fraction,
            ),
            min_gap_to_lead_agent=float(getattr(config, "refine_str_min_gap_to_lead_agent", 1.0)),
            headway_time=float(getattr(config, "refine_str_headway_time", 1.5)),
            accel_max=float(getattr(config, "refine_str_accel_max", 1.5)),
            decel_max=float(getattr(config, "refine_str_decel_max", 3.0)),
        )

        str_lateral_default = [-1.0, 1.0]
        str_lateral_value = getattr(config, "refine_str_lateral_offsets", None)
        if str_lateral_value is None:
            str_lateral_value = getattr(config, "refine_lateral_offsets", str_lateral_default)

        self._planner = STRClosedPlanner(
            str_generator=_ProvidedTrajectoryGenerator(),
            trajectory_sampling=trajectory_sampling,
            proposal_sampling=proposal_sampling,
            idm_policies=idm_policy,
            str_idm_policies=str_idm_policy,
            lateral_offsets=_none_or_float_list(
                getattr(config, "refine_pdm_lateral_offsets", None),
                None,
            ),
            str_lateral_offsets=_none_or_float_list(str_lateral_value, str_lateral_default),
            map_radius=float(getattr(config, "refine_map_radius", 50.0)),
            debug_candidate_trajectories=bool(getattr(config, "refine_debug_candidate_trajectories", False)),
            always_emergency_brake=bool(getattr(config, "refine_always_emergency_brake", True)),
            conservative_factor=float(getattr(config, "refine_conservative_factor", 0.8)),
            comfort_weight=float(getattr(config, "refine_comfort_weight", 10.0)),
            initstable_time=int(getattr(config, "refine_initstable_time", 8)),
        )
        self._num_poses = trajectory_sampling.num_poses
        self._interval_length = trajectory_sampling.interval_length

    @property
    def last_info(self):
        return getattr(self._planner, "last_refine_info", {})

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._planner.initialize(initialization)

    def refine(
        self,
        current_input: PlannerInput,
        selected_states: List[EgoState],
    ) -> AbstractTrajectory:
        selected_states = self._ensure_current_state(current_input, selected_states)
        return self._planner.compute_planner_trajectory(
            current_input,
            str_pred_states=selected_states,
        )

    def _ensure_current_state(
        self,
        current_input: PlannerInput,
        selected_states: List[EgoState],
    ) -> List[EgoState]:
        if len(selected_states) == self._num_poses + 1:
            return selected_states

        ego_state, _ = current_input.history.current_state
        if len(selected_states) == self._num_poses:
            selected_states = [ego_state] + selected_states

        if not selected_states:
            selected_states = [ego_state]

        expected_len = self._num_poses + 1
        if len(selected_states) > expected_len:
            return selected_states[:expected_len]
        if len(selected_states) < expected_len:
            return self._extend_states(selected_states, expected_len)
        return selected_states

    def _extend_states(self, selected_states: List[EgoState], expected_len: int) -> List[EgoState]:
        """
        Drift/scorer checkpoints may output a shorter horizon, e.g. 40 future poses.
        STR/PDM proposals use the full trajectory sampling horizon and therefore need
        the original model trajectory candidate to have the same length as generated
        PDM proposals.
        """
        if not selected_states:
            return selected_states

        states = list(selected_states)
        while len(states) < expected_len:
            states.append(self._extrapolate_next_state(states))
        return states

    def _extrapolate_next_state(self, states: List[EgoState]) -> EgoState:
        last_state = states[-1]
        dt = self._interval_length

        velocity = last_state.dynamic_car_state.rear_axle_velocity_2d
        acceleration = last_state.dynamic_car_state.rear_axle_acceleration_2d
        yaw_rate = last_state.dynamic_car_state.angular_velocity

        heading = last_state.rear_axle.heading
        vx = velocity.x
        vy = velocity.y

        dx = (vx * cos(heading) - vy * sin(heading)) * dt
        dy = (vx * sin(heading) + vy * cos(heading)) * dt

        if abs(dx) + abs(dy) < 1e-6 and len(states) >= 2:
            previous = states[-2]
            dx = last_state.rear_axle.x - previous.rear_axle.x
            dy = last_state.rear_axle.y - previous.rear_axle.y

        next_heading = heading + yaw_rate * dt
        next_pose = StateSE2(
            last_state.rear_axle.x + dx,
            last_state.rear_axle.y + dy,
            next_heading,
        )
        next_time = last_state.time_point + TimePoint(int(dt * 1e6))

        return EgoState.build_from_rear_axle(
            rear_axle_pose=next_pose,
            rear_axle_velocity_2d=StateVector2D(velocity.x, velocity.y),
            rear_axle_acceleration_2d=StateVector2D(acceleration.x, acceleration.y),
            tire_steering_angle=last_state.tire_steering_angle,
            time_point=next_time,
            vehicle_parameters=last_state.car_footprint.vehicle_parameters,
            is_in_auto_mode=True,
            angular_vel=last_state.dynamic_car_state.angular_velocity,
            angular_accel=last_state.dynamic_car_state.angular_acceleration,
            tire_steering_rate=last_state.dynamic_car_state.tire_steering_rate,
        )
