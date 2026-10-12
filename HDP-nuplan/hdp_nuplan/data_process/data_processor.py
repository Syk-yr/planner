import numpy as np
from tqdm import tqdm

from nuplan.common.actor_state.state_representation import Point2D

from hdp_nuplan.data_process.roadblock_utils import route_roadblock_correction
from hdp_nuplan.data_process.agent_process import (
agent_past_process, 
sampled_tracked_objects_to_array_list,
sampled_static_objects_to_array_list,
agent_future_process
)
from hdp_nuplan.data_process.map_process import get_neighbor_vector_set_map, map_process
from hdp_nuplan.data_process.ego_process import get_ego_past_array_from_scenario, get_ego_future_array_from_scenario, calculate_additional_ego_states,sampled_past_ego_states_to_array
from hdp_nuplan.data_process.utils import convert_to_model_inputs
from hdp_nuplan.data_process.pdm_label_builder import PDMLabelBuilder
import os
from typing import Optional, List

def sampled_past_timestamps_to_array(past_time_stamps):
        flat = [t.time_us for t in past_time_stamps]
        return np.array(flat, dtype=np.int64)

class DataProcessor(object):
    def __init__(self, config):

        self._save_dir = getattr(config, "save_path", None) 

        self.past_time_horizon = 2 # [seconds]
        self.num_past_poses = 10 * self.past_time_horizon 
        self.future_time_horizon = 8 # [seconds]
        self.num_future_poses = 10 * self.future_time_horizon

        self.num_agents = config.agent_num
        self.num_static = config.static_objects_num
        self.max_ped_bike = 10 # Limit the number of pedestrians and bicycles in the agent.
        self._radius = 100 # [m] query radius scope relative to the current pose.

        self._map_features = ['LANE', 'LEFT_BOUNDARY', 'RIGHT_BOUNDARY', 'ROUTE_LANES'] # name of map features to be extracted.
        self._max_elements = {'LANE': config.lane_num, 'LEFT_BOUNDARY': config.lane_num, 'RIGHT_BOUNDARY': config.lane_num, 'ROUTE_LANES': config.route_num} # maximum number of elements to extract per feature layer.
        self._max_points = {'LANE': config.lane_len, 'LEFT_BOUNDARY': config.lane_len, 'RIGHT_BOUNDARY': config.lane_len, 'ROUTE_LANES': config.route_len} # maximum number of points per feature to extract per feature layer.

    # Use for inference
    def observation_adapter(self, history_buffer, traffic_light_data, map_api, route_roadblock_ids, device='cpu'):

        '''
        ego
        '''
        ego_state_buffer = history_buffer.ego_state_buffer # inference no need ego_agent_past
        ego_agent_past = sampled_past_ego_states_to_array(ego_state_buffer)
        time_stamps_past = sampled_past_timestamps_to_array([state.time_point for state in ego_state_buffer])
        ego_state = history_buffer.current_state[0]
        ego_coords = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
        anchor_ego_state = np.array([ego_state.rear_axle.x, ego_state.rear_axle.y, ego_state.rear_axle.heading], dtype=np.float64)

        '''
        neighbor
        '''
        observation_buffer = history_buffer.observation_buffer # Past observations including the current
        neighbor_agents_past, neighbor_agents_types = sampled_tracked_objects_to_array_list(observation_buffer)
        static_objects, static_objects_types = sampled_static_objects_to_array_list(observation_buffer[-1])
        ego_agent_past, neighbor_agents_past, _, static_objects = \
            agent_past_process(ego_agent_past, neighbor_agents_past, neighbor_agents_types, self.num_agents, static_objects, static_objects_types, self.num_static, self.max_ped_bike, anchor_ego_state)

        '''
        Map
        '''
        # Simply fixing disconnected routes without pre-searching for reference lines
        route_roadblock_ids = route_roadblock_correction(
            ego_state, map_api, route_roadblock_ids
        )
        coords, traffic_light_data, speed_limit, lane_route = get_neighbor_vector_set_map(
            map_api, self._map_features, ego_coords, self._radius, traffic_light_data
        )
        vector_map = map_process(route_roadblock_ids, anchor_ego_state, coords, traffic_light_data, speed_limit, lane_route, self._map_features, 
                                    self._max_elements, self._max_points)

        ego_agent_past = ego_agent_past[-21:]
        ego_current_state = calculate_additional_ego_states(ego_agent_past, time_stamps_past)

        
        data = {"neighbor_agents_past": neighbor_agents_past[:, -21:],
                # Keep online inference identical to preprocessing/training.  In
                # particular, SegModeDecoder25 conditions on all ten values,
                # including velocity, acceleration, steering and yaw rate.
                "ego_current_state": ego_current_state,
                "static_objects": static_objects}
        data.update(vector_map)
        data = convert_to_model_inputs(data, device)

        return data
    
    # Use for data preprocess
    def work(self, scenarios):

        for scenario in tqdm(scenarios):
            map_name = scenario._map_name
            token = scenario.token
            map_api = scenario.map_api        

            '''
            ego & agents past
            '''
            ego_state = scenario.initial_ego_state
            ego_coords = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
            anchor_ego_state = np.array([ego_state.rear_axle.x, ego_state.rear_axle.y, ego_state.rear_axle.heading], dtype=np.float64)
            ego_agent_past, time_stamps_past = get_ego_past_array_from_scenario(scenario, self.num_past_poses, self.past_time_horizon)

            present_tracked_objects = scenario.initial_tracked_objects.tracked_objects
            past_tracked_objects = [
                tracked_objects.tracked_objects
                for tracked_objects in scenario.get_past_tracked_objects(
                    iteration=0, time_horizon=self.past_time_horizon, num_samples=self.num_past_poses
                )
            ]
            sampled_past_observations = past_tracked_objects + [present_tracked_objects]
            neighbor_agents_past, neighbor_agents_types = \
                sampled_tracked_objects_to_array_list(sampled_past_observations)
            
            static_objects, static_objects_types = sampled_static_objects_to_array_list(present_tracked_objects)

            ego_agent_past, neighbor_agents_past, neighbor_indices, static_objects = \
                agent_past_process(ego_agent_past, neighbor_agents_past, neighbor_agents_types, self.num_agents, static_objects, static_objects_types, self.num_static, self.max_ped_bike, anchor_ego_state)
            
            '''
            Map
            '''
            route_roadblock_ids = scenario.get_route_roadblock_ids()
            traffic_light_data = list(scenario.get_traffic_light_status_at_iteration(0))

            if route_roadblock_ids != ['']:
                route_roadblock_ids = route_roadblock_correction(
                    ego_state, map_api, route_roadblock_ids
                )

            coords, traffic_light_data, speed_limit, lane_route = get_neighbor_vector_set_map(
                map_api, self._map_features, ego_coords, self._radius, traffic_light_data
            )

            vector_map = map_process(route_roadblock_ids, anchor_ego_state, coords, traffic_light_data, speed_limit, lane_route, self._map_features, 
                                    self._max_elements, self._max_points)

            '''
            ego & agents future
            '''
            ego_agent_future = get_ego_future_array_from_scenario(scenario, ego_state, self.num_future_poses, self.future_time_horizon)

            present_tracked_objects = scenario.initial_tracked_objects.tracked_objects
            future_tracked_objects = [
                tracked_objects.tracked_objects
                for tracked_objects in scenario.get_future_tracked_objects(
                    iteration=0, time_horizon=self.future_time_horizon, num_samples=self.num_future_poses
                )
            ]

            sampled_future_observations = [present_tracked_objects] + future_tracked_objects
            future_tracked_objects_array_list, _ = sampled_tracked_objects_to_array_list(sampled_future_observations)
            neighbor_agents_future = agent_future_process(anchor_ego_state, future_tracked_objects_array_list, self.num_agents, neighbor_indices)


            '''
            ego current
            '''
            ego_current_state = calculate_additional_ego_states(ego_agent_past, time_stamps_past)

            # gather data
            data = {"map_name": map_name, "token": token, "ego_current_state": ego_current_state, "ego_agent_future": ego_agent_future,
                    "neighbor_agents_past": neighbor_agents_past, "neighbor_agents_future": neighbor_agents_future, "static_objects": static_objects, 
                    "ego_past": ego_agent_past}
            data.update(vector_map)

            self.save_to_disk(self._save_dir, data)

    def save_to_disk(self, dir, data):
        np.savez(f"{dir}/{data['map_name']}_{data['token']}.npz", **data)



class DataProcessor2(object):
    def __init__(self, config):
        self._save_dir = getattr(config, "save_path", None)

        self.past_time_horizon = 2  # [seconds]
        self.num_past_poses = 10 * self.past_time_horizon
        self.future_time_horizon = 8  # [seconds]
        self.num_future_poses = 10 * self.future_time_horizon

        self.num_agents = config.agent_num
        self.num_static = config.static_objects_num
        self.max_ped_bike = 10
        self._radius = 100  # [m]

        self._map_features = ['LANE', 'LEFT_BOUNDARY', 'RIGHT_BOUNDARY', 'ROUTE_LANES']
        self._max_elements = {
            'LANE': config.lane_num,
            'LEFT_BOUNDARY': config.lane_num,
            'RIGHT_BOUNDARY': config.lane_num,
            'ROUTE_LANES': config.route_num
        }
        self._max_points = {
            'LANE': config.lane_len,
            'LEFT_BOUNDARY': config.lane_len,
            'RIGHT_BOUNDARY': config.lane_len,
            'ROUTE_LANES': config.route_len
        }

        self.enable_pdm_gt_label = getattr(config, "enable_pdm_gt_label", False)
        self.pdm_label_builder = None
        # if self.enable_pdm_gt_label:
        #     self.pdm_label_builder = PDMLabelBuilder(
        #         proposal_num_poses=getattr(config, "pdm_num_poses", 40),
        #         proposal_interval=getattr(config, "pdm_interval", 0.1),
        #         trajectory_num_poses=self.num_future_poses,
        #         map_radius=getattr(config, "pdm_map_radius", 50.0),
        #     )

    # Use for inference
    def observation_adapter(self, history_buffer, traffic_light_data, map_api, route_roadblock_ids, device='cpu'):
        ego_state_buffer = history_buffer.ego_state_buffer
        ego_agent_past = sampled_past_ego_states_to_array(ego_state_buffer)
        time_stamps_past = sampled_past_timestamps_to_array([state.time_point for state in ego_state_buffer])
        ego_state = history_buffer.current_state[0]
        ego_coords = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
        anchor_ego_state = np.array(
            [ego_state.rear_axle.x, ego_state.rear_axle.y, ego_state.rear_axle.heading],
            dtype=np.float64
        )

        observation_buffer = history_buffer.observation_buffer
        neighbor_agents_past, neighbor_agents_types = sampled_tracked_objects_to_array_list(observation_buffer)
        static_objects, static_objects_types = sampled_static_objects_to_array_list(observation_buffer[-1])

        _, neighbor_agents_past, _, static_objects = agent_past_process(
            ego_agent_past,
            neighbor_agents_past,
            neighbor_agents_types,
            self.num_agents,
            static_objects,
            static_objects_types,
            self.num_static,
            self.max_ped_bike,
            anchor_ego_state,
        )

        route_roadblock_ids = route_roadblock_correction(
            ego_state, map_api, route_roadblock_ids
        )
        coords, traffic_light_data, speed_limit, lane_route = get_neighbor_vector_set_map(
            map_api, self._map_features, ego_coords, self._radius, traffic_light_data
        )
        vector_map = map_process(
            route_roadblock_ids,
            anchor_ego_state,
            coords,
            traffic_light_data,
            speed_limit,
            lane_route,
            self._map_features,
            self._max_elements,
            self._max_points,
        )

        ego_agent_past = ego_agent_past[-21:]
        ego_current_state = calculate_additional_ego_states(ego_agent_past, time_stamps_past)

        data = {
            "neighbor_agents_past": neighbor_agents_past[:, -21:],
            "ego_current_state": np.array(
                [0., 0., 1., 0., ego_current_state[4], ego_current_state[5], 0., 0., 0., 0.],
                dtype=np.float32,
            ),
            "static_objects": static_objects,
        }
        data.update(vector_map)
        data = convert_to_model_inputs(data, device)

        return data

    def process_one(self, scenario) -> Optional[str]:
        """
        处理单个 scenario，保存为 npz，并返回文件名。
        失败时返回 None。
        """
        try:
            map_name = scenario._map_name
            token = scenario.token
            map_api = scenario.map_api

            # ego & agents past
            ego_state = scenario.initial_ego_state
            ego_coords = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
            anchor_ego_state = np.array(
                [ego_state.rear_axle.x, ego_state.rear_axle.y, ego_state.rear_axle.heading],
                dtype=np.float64
            )
            ego_agent_past, time_stamps_past = get_ego_past_array_from_scenario(
                scenario, self.num_past_poses, self.past_time_horizon
            )

            present_tracked_objects = scenario.initial_tracked_objects.tracked_objects
            past_tracked_objects = [
                tracked_objects.tracked_objects
                for tracked_objects in scenario.get_past_tracked_objects(
                    iteration=0,
                    time_horizon=self.past_time_horizon,
                    num_samples=self.num_past_poses,
                )
            ]
            sampled_past_observations = past_tracked_objects + [present_tracked_objects]
            neighbor_agents_past, neighbor_agents_types = sampled_tracked_objects_to_array_list(
                sampled_past_observations
            )

            static_objects, static_objects_types = sampled_static_objects_to_array_list(
                present_tracked_objects
            )

            ego_agent_past, neighbor_agents_past, neighbor_indices, static_objects = agent_past_process(
                ego_agent_past,
                neighbor_agents_past,
                neighbor_agents_types,
                self.num_agents,
                static_objects,
                static_objects_types,
                self.num_static,
                self.max_ped_bike,
                anchor_ego_state,
            )

            # Map
            route_roadblock_ids = scenario.get_route_roadblock_ids()
            raw_traffic_light_data = list(scenario.get_traffic_light_status_at_iteration(0))

            has_valid_route = (
                route_roadblock_ids is not None
                and len(route_roadblock_ids) > 0
                and route_roadblock_ids != ['']
            )

            if has_valid_route:
                route_roadblock_ids = route_roadblock_correction(
                    ego_state, map_api, route_roadblock_ids
                )

            coords, traffic_light_data, speed_limit, lane_route = get_neighbor_vector_set_map(
                map_api, self._map_features, ego_coords, self._radius, raw_traffic_light_data
            )

            vector_map = map_process(
                route_roadblock_ids,
                anchor_ego_state,
                coords,
                traffic_light_data,
                speed_limit,
                lane_route,
                self._map_features,
                self._max_elements,
                self._max_points,
            )

            pdm_gt_label = {}

            if self.enable_pdm_gt_label and self.pdm_label_builder is not None and has_valid_route:
                try:
                    pdm_gt_label = self.pdm_label_builder.build_gt_label(
                        scenario=scenario,
                        route_roadblock_ids=route_roadblock_ids,
                        traffic_light_data=raw_traffic_light_data,
                    )
                except Exception as e:
                    pdm_gt_label = self.pdm_label_builder._empty_pdm_gt_label(str(e))
            else:
                pdm_gt_label = self.pdm_label_builder._empty_pdm_gt_label("pdm_disabled_or_empty_route")
            # ego & agents future
            ego_agent_future = get_ego_future_array_from_scenario(
                scenario, ego_state, self.num_future_poses, self.future_time_horizon
            )

            future_tracked_objects = [
                tracked_objects.tracked_objects
                for tracked_objects in scenario.get_future_tracked_objects(
                    iteration=0,
                    time_horizon=self.future_time_horizon,
                    num_samples=self.num_future_poses,
                )
            ]

            sampled_future_observations = [present_tracked_objects] + future_tracked_objects
            future_tracked_objects_array_list, _ = sampled_tracked_objects_to_array_list(
                sampled_future_observations
            )
            neighbor_agents_future = agent_future_process(
                anchor_ego_state,
                future_tracked_objects_array_list,
                self.num_agents,
                neighbor_indices,
            )

            # ego current
            ego_current_state = calculate_additional_ego_states(ego_agent_past, time_stamps_past)

            # gather data
            data = {
                "map_name": map_name,
                "token": token,
                "ego_current_state": ego_current_state,
                "ego_agent_future": ego_agent_future,
                "neighbor_agents_past": neighbor_agents_past,
                "neighbor_agents_future": neighbor_agents_future,
                "static_objects": static_objects,
                "ego_past": ego_agent_past,
            }
            data.update(vector_map)
            data.update(pdm_gt_label)

            saved_name = self.save_to_disk(self._save_dir, data)
            return saved_name

        except Exception as e:
            scenario_token = getattr(scenario, "token", "unknown")
            print(f"[ERROR] Failed to process scenario {scenario_token}: {e}")
            return None

    # Use for data preprocess: serial fallback
    def work(self, scenarios) -> List[str]:
        saved_files = []
        for scenario in tqdm(scenarios):
            result = self.process_one(scenario)
            if result is not None:
                saved_files.append(result)
        return saved_files

    def save_to_disk(self, save_dir, data) -> str:
        filename = f"{data['map_name']}_{data['token']}.npz"
        save_path = os.path.join(save_dir, filename)
        np.savez(save_path, **data)
        return filename