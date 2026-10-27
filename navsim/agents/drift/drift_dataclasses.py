"""Drift navigation extensions without modifying NAVSIM's baseline records."""
from dataclasses import dataclass, fields
from typing import Optional, List

import numpy as np
from pyquaternion import Quaternion

from navsim.common.dataclasses import (
    AgentInput as BaseAgentInput, Scene as BaseScene, SensorConfig as BaseSensorConfig,
)


@dataclass
class AgentInput(BaseAgentInput):
    route_lanes: Optional[np.ndarray] = None
    route_roadblock_ids: Optional[List[str]] = None
    route_map_name: Optional[str] = None
    route_ego_pose: Optional[np.ndarray] = None

    @classmethod
    def from_scene_dict_list(cls, scene_dict_list, sensor_blobs_path, num_history_frames, sensor_config):
        base = BaseAgentInput.from_scene_dict_list(
            scene_dict_list, sensor_blobs_path, num_history_frames, sensor_config)
        current = scene_dict_list[num_history_frames - 1]
        translation = current['ego2global_translation']
        yaw = Quaternion(*current['ego2global_rotation']).yaw_pitch_roll[0]
        return cls(base.ego_statuses, base.cameras, base.lidars,
                   route_roadblock_ids=current.get('roadblock_ids'),
                   route_map_name=current.get('map_location'),
                   route_ego_pose=np.array([translation[0], translation[1], yaw]))


class SensorConfig(BaseSensorConfig):
    @classmethod
    def build_front_sensors(cls, include=True):
        active = {'cam_f0', 'cam_l0', 'cam_r0', 'lidar_pc'}
        return cls(**{field.name: include if field.name in active else False
                      for field in fields(BaseSensorConfig)})


class Scene(BaseScene):
    @classmethod
    def from_scene_dict_list(cls, *args, **kwargs):
        base = super().from_scene_dict_list(*args, **kwargs)
        return cls(**vars(base))

    def get_agent_input(self):
        base = super().get_agent_input()
        current = self.frames[self.scene_metadata.num_history_frames - 1]
        return AgentInput(base.ego_statuses, base.cameras, base.lidars,
                          route_roadblock_ids=current.roadblock_ids,
                          route_map_name=self.scene_metadata.map_name,
                          route_ego_pose=current.ego_status.ego_pose.copy())
