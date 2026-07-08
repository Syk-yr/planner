from typing import List

import numpy as np
import numpy.typing as npt
import shapely
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import (
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters

from hdp_nuplan.planner.pdm_score.utils.pdm_enums import (
    BBCoordsIndex,
    SE2Index,
    StateIndex,
)
from hdp_nuplan.planner.pdm_score.utils.pdm_geometry_utils import (
    translate_lon_and_lat,
)
import torch



def ego_to_state_array(ego_state: EgoState) -> np.ndarray:
    state = np.zeros(StateIndex.size(), dtype=np.float64)

    state[StateIndex.X] = ego_state.rear_axle.x
    state[StateIndex.Y] = ego_state.rear_axle.y
    state[StateIndex.HEADING] = ego_state.rear_axle.heading

    state[StateIndex.VELOCITY_X] = ego_state.dynamic_car_state.rear_axle_velocity_2d.x
    state[StateIndex.VELOCITY_Y] = ego_state.dynamic_car_state.rear_axle_velocity_2d.y

    state[StateIndex.ACCELERATION_X] = ego_state.dynamic_car_state.rear_axle_acceleration_2d.x
    state[StateIndex.ACCELERATION_Y] = ego_state.dynamic_car_state.rear_axle_acceleration_2d.y

    state[StateIndex.STEERING_ANGLE] = ego_state.tire_steering_angle
    state[StateIndex.STEERING_RATE] = 0.0

    state[StateIndex.ANGULAR_VELOCITY] = ego_state.dynamic_car_state.angular_velocity
    state[StateIndex.ANGULAR_ACCELERATION] = ego_state.dynamic_car_state.angular_acceleration

    return state

def local_xycs_to_global_xycs(
    pred_local: torch.Tensor,
    ego_state: EgoState,
    pred_is_rear_axle: bool = False,
) -> torch.Tensor:
    """
    pred_local:
        [B, K, T, 4] = local_x, local_y, cos(local_heading), sin(local_heading)

    return:
        [B, K, T, 4] = global_x, global_y, cos(global_heading), sin(global_heading)
    """
    if pred_local.dim() != 4 or pred_local.shape[-1] != 4:
        raise ValueError(f"Expected pred_local [B,K,T,4], got {tuple(pred_local.shape)}")

    if pred_is_rear_axle:
        x0 = ego_state.rear_axle.x
        y0 = ego_state.rear_axle.y
        h0 = ego_state.rear_axle.heading
    else:
        x0 = ego_state.center.x
        y0 = ego_state.center.y
        h0 = ego_state.center.heading

    device = pred_local.device
    dtype = pred_local.dtype

    x0 = torch.as_tensor(x0, device=device, dtype=dtype)
    y0 = torch.as_tensor(y0, device=device, dtype=dtype)
    h0 = torch.as_tensor(h0, device=device, dtype=dtype)

    c0 = torch.cos(h0)
    s0 = torch.sin(h0)

    x_local = pred_local[..., 0]
    y_local = pred_local[..., 1]

    x_global = x0 + x_local * c0 - y_local * s0
    y_global = y0 + x_local * s0 + y_local * c0

    local_heading = torch.atan2(pred_local[..., 3], pred_local[..., 2])
    global_heading = local_heading + h0

    pred_global = torch.stack(
        [
            x_global,
            y_global,
            torch.cos(global_heading),
            torch.sin(global_heading),
        ],
        dim=-1,
    )

    return pred_global

def xycs_to_states(
    pred_xycs: np.ndarray,
    ego_state: EgoState,
    proposal_sampling,
    pred_is_rear_axle: bool,
    input_includes_current: bool,
) -> np.ndarray:
    """
    pred_xycs: [K, T, 4] = global x, y, cos, sin
    return:    [K, num_poses + 1, StateIndex.size()]
    """
    pred_xycs = np.asarray(pred_xycs, dtype=np.float64)

    K, T, _ = pred_xycs.shape
    num_poses = proposal_sampling.num_poses
    dt = proposal_sampling.interval_length

    need_T = num_poses + 1 if input_includes_current else num_poses
    if T < need_T:
        raise ValueError(f"prediction_all length too short: need {need_T}, got {T}")

    states = np.zeros((K, num_poses + 1, StateIndex.size()), dtype=np.float64)
    current = ego_to_state_array(ego_state)

    if input_includes_current:
        traj = pred_xycs[:, : num_poses + 1]
        states[..., StateIndex.X] = traj[..., 0]
        states[..., StateIndex.Y] = traj[..., 1]
        states[..., StateIndex.HEADING] = np.arctan2(traj[..., 3], traj[..., 2])
    else:
        traj = pred_xycs[:, :num_poses]
        states[:, 0, :] = current[None]
        states[:, 1:, StateIndex.X] = traj[..., 0]
        states[:, 1:, StateIndex.Y] = traj[..., 1]
        states[:, 1:, StateIndex.HEADING] = np.arctan2(traj[..., 3], traj[..., 2])

    if not pred_is_rear_axle:
        rear_axle_to_center = ego_state.car_footprint.vehicle_parameters.rear_axle_to_center
        h = states[..., StateIndex.HEADING]
        states[..., StateIndex.X] -= rear_axle_to_center * np.cos(h)
        states[..., StateIndex.Y] -= rear_axle_to_center * np.sin(h)

    x = states[..., StateIndex.X]
    y = states[..., StateIndex.Y]
    yaw = np.unwrap(states[..., StateIndex.HEADING], axis=1)

    vx = np.zeros_like(x)
    vy = np.zeros_like(y)
    ax = np.zeros_like(x)
    ay = np.zeros_like(y)
    yaw_rate = np.zeros_like(x)
    yaw_acc = np.zeros_like(x)

    vx[:, 1:] = (x[:, 1:] - x[:, :-1]) / dt
    vy[:, 1:] = (y[:, 1:] - y[:, :-1]) / dt

    vx[:, 0] = current[StateIndex.VELOCITY_X]
    vy[:, 0] = current[StateIndex.VELOCITY_Y]

    ax[:, 1:] = (vx[:, 1:] - vx[:, :-1]) / dt
    ay[:, 1:] = (vy[:, 1:] - vy[:, :-1]) / dt

    ax[:, 0] = current[StateIndex.ACCELERATION_X]
    ay[:, 0] = current[StateIndex.ACCELERATION_Y]

    yaw_rate[:, 1:] = (yaw[:, 1:] - yaw[:, :-1]) / dt
    yaw_rate[:, 0] = current[StateIndex.ANGULAR_VELOCITY]

    yaw_acc[:, 1:] = (yaw_rate[:, 1:] - yaw_rate[:, :-1]) / dt
    yaw_acc[:, 0] = current[StateIndex.ANGULAR_ACCELERATION]

    states[..., StateIndex.VELOCITY_X] = vx
    states[..., StateIndex.VELOCITY_Y] = vy
    states[..., StateIndex.ACCELERATION_X] = ax
    states[..., StateIndex.ACCELERATION_Y] = ay
    states[..., StateIndex.ANGULAR_VELOCITY] = yaw_rate
    states[..., StateIndex.ANGULAR_ACCELERATION] = yaw_acc

    states[:, 0, StateIndex.STEERING_ANGLE] = current[StateIndex.STEERING_ANGLE]
    states[:, 0, StateIndex.STEERING_RATE] = current[StateIndex.STEERING_RATE]

    return states

def array_to_state_se2(array: npt.NDArray[np.float64]) -> StateSE2:
    """
    Converts array representation to single StateSE2.
    :param array: array filled with (x,y,θ)
    :return: StateSE2 class
    """
    return StateSE2(array[0], array[1], array[2])


# use numpy vectorize function to apply on last dim
array_to_state_se2_vectorize = np.vectorize(array_to_state_se2, signature="(n)->()")


def array_to_states_se2(array: npt.NDArray[np.float64]) -> npt.NDArray[np.object_]:
    """
    Converts array representation to StateSE2 over last dim.
    :param array: array filled with (x,y,θ) on last dim
    :return: array of StateSE2 class
    """
    assert array.shape[-1] == len(SE2Index)
    return array_to_state_se2_vectorize(array)


def state_se2_to_array(state_se2: StateSE2) -> npt.NDArray[np.float64]:
    """
    Converts StateSE2 to array representation.
    :param state_se2: class containing (x,y,θ)
    :return: array containing (x,y,θ)
    """
    array = np.zeros(len(SE2Index), dtype=np.float64)
    array[SE2Index.X] = state_se2.x
    array[SE2Index.Y] = state_se2.y
    array[SE2Index.HEADING] = state_se2.heading
    return array


def states_se2_to_array(states_se2: List[StateSE2]) -> npt.NDArray[np.float64]:
    """
    Converts list of StateSE2 object to array representation
    :param states_se2: list of StateSE2 object's
    :return: array representation of states
    """
    state_se2_array = np.zeros((len(states_se2), len(SE2Index)), dtype=np.float64)
    for i, state_se2 in enumerate(states_se2):
        state_se2_array[i] = state_se2_to_array(state_se2)
    return state_se2_array


def ego_state_to_state_array(ego_state: EgoState) -> npt.NDArray[np.float64]:
    """
    Converts an ego state into an array representation (drops time-stamps and vehicle parameters)
    :param ego_state: ego state class
    :return: array containing ego state values
    """
    state_array = np.zeros(StateIndex.size(), dtype=np.float64)

    state_array[StateIndex.STATE_SE2] = ego_state.rear_axle.serialize()
    state_array[
        StateIndex.VELOCITY_2D
    ] = ego_state.dynamic_car_state.rear_axle_velocity_2d.array
    state_array[
        StateIndex.ACCELERATION_2D
    ] = ego_state.dynamic_car_state.rear_axle_acceleration_2d.array

    state_array[StateIndex.STEERING_ANGLE] = ego_state.tire_steering_angle
    state_array[
        StateIndex.STEERING_RATE
    ] = ego_state.dynamic_car_state.tire_steering_rate

    state_array[
        StateIndex.ANGULAR_VELOCITY
    ] = ego_state.dynamic_car_state.angular_velocity
    state_array[
        StateIndex.ANGULAR_ACCELERATION
    ] = ego_state.dynamic_car_state.angular_acceleration

    return state_array


def ego_states_to_state_array(ego_states: List[EgoState]) -> npt.NDArray[np.float64]:
    """
    Converts a list of ego states into an array representation (drops time-stamps and vehicle parameters)
    :param ego_state: ego state class
    :return: array containing ego state values
    """
    state_array = np.array(
        [ego_state_to_state_array(ego_state) for ego_state in ego_states],
        dtype=np.float64,
    )
    return state_array


def state_array_to_ego_state(
    state_array: npt.NDArray[np.float64],
    time_point: TimePoint,
    vehicle_parameters: VehicleParameters,
) -> EgoState:
    """
    Converts array representation of ego state back to ego state class.
    :param state_array: array representation of ego states
    :param time_point: time point of state
    :param vehicle_parameters: vehicle parameter of ego
    :return: nuPlan's EgoState object
    """
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(*state_array[StateIndex.STATE_SE2]),
        rear_axle_velocity_2d=StateVector2D(*state_array[StateIndex.VELOCITY_2D]),
        rear_axle_acceleration_2d=StateVector2D(
            *state_array[StateIndex.ACCELERATION_2D]
        ),
        tire_steering_angle=state_array[StateIndex.STEERING_ANGLE],
        time_point=time_point,
        vehicle_parameters=vehicle_parameters,
        is_in_auto_mode=True,
        angular_vel=state_array[StateIndex.ANGULAR_VELOCITY],
        angular_accel=state_array[StateIndex.ANGULAR_ACCELERATION],
        tire_steering_rate=state_array[StateIndex.STEERING_RATE],
    )


def state_array_to_ego_states(
    state_array: npt.NDArray[np.float64],
    time_points: List[TimePoint],
    vehicle_parameter: VehicleParameters,
) -> List[EgoState]:
    """
    Converts array representation of ego states back to list of ego state class.
    :param state_array: array representation of ego states
    :param time_point: list of time point of state array
    :param vehicle_parameters: vehicle parameter of ego
    :return: list nuPlan's EgoState object
    """
    ego_states_list: List[EgoState] = []
    for i, time_point in enumerate(time_points):
        state = state_array[i] if i < len(state_array) else state_array[-1]
        ego_states_list.append(
            state_array_to_ego_state(state, time_point, vehicle_parameter)
        )
    return ego_states_list


def state_array_to_coords_array(
    states: npt.NDArray[np.float64],
    vehicle_parameters: VehicleParameters,
) -> npt.NDArray[np.float64]:
    """
    Converts multi-dim array representation of ego states to bounding box coordinates
    :param state_array: array representation of ego states
    :param vehicle_parameters: vehicle parameter of ego
    :return: multi-dim array bounding box coordinates
    """
    n_batch, n_time, n_states = states.shape

    half_length, half_width, rear_axle_to_center = (
        vehicle_parameters.half_length,
        vehicle_parameters.half_width,
        vehicle_parameters.rear_axle_to_center,
    )

    headings = states[..., StateIndex.HEADING]
    cos, sin = np.cos(headings), np.sin(headings)

    # calculate ego center from rear axle
    rear_axle_to_center_translate = np.stack(
        [rear_axle_to_center * cos, rear_axle_to_center * sin], axis=-1
    )

    ego_centers: npt.NDArray[np.float64] = (
        states[..., StateIndex.POINT] + rear_axle_to_center_translate
    )

    coords_array: npt.NDArray[np.float64] = np.zeros(
        (n_batch, n_time, len(BBCoordsIndex), 2), dtype=np.float64
    )

    coords_array[:, :, BBCoordsIndex.CENTER] = ego_centers

    coords_array[:, :, BBCoordsIndex.FRONT_LEFT] = translate_lon_and_lat(
        ego_centers, headings, half_length, half_width
    )
    coords_array[:, :, BBCoordsIndex.FRONT_RIGHT] = translate_lon_and_lat(
        ego_centers, headings, half_length, -half_width
    )
    coords_array[:, :, BBCoordsIndex.REAR_LEFT] = translate_lon_and_lat(
        ego_centers, headings, -half_length, half_width
    )
    coords_array[:, :, BBCoordsIndex.REAR_RIGHT] = translate_lon_and_lat(
        ego_centers, headings, -half_length, -half_width
    )

    return coords_array


def coords_array_to_polygon_array(
    coords: npt.NDArray[np.float64],
) -> npt.NDArray[np.object_]:
    """
    Converts multi-dim array of bounding box coords of to polygons
    :param coords: bounding box coords (including corners and center)
    :return: array of shapely's polygons
    """
    # create coords copy and use center point for closed exterior
    coords_exterior: npt.NDArray[np.float64] = coords.copy()
    coords_exterior[..., BBCoordsIndex.CENTER, :] = coords_exterior[
        ..., BBCoordsIndex.FRONT_LEFT, :
    ]

    # load new coordinates into polygon array
    polygons = shapely.creation.polygons(coords_exterior)

    return polygons
