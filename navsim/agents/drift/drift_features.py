"""Input feature builder for the Drift agent.

Camera / LiDAR preprocessing is reused from ``TransfuserFeatureBuilder``.  On
top of it the builder adds the explicit HDP route condition:

* ``route_lanes``: ego-frame navigation centreline, normalized with the same
  statistics that HDP used for ``route_lanes`` (only x/y/dx/dy are consumed by
  the Drift ``RouteEncoder``).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from navsim.agents.drift.drift_config import DriftConfig
from navsim.agents.diffusiondrive.transfuser_features import TransfuserFeatureBuilder
from navsim.common.dataclasses import AgentInput
from navsim.common.route_lanes import extract_route_lanes, get_map_api
from nuplan.common.actor_state.state_representation import StateSE2

# HDP normalization.json: route_lanes mean / std for (x, y, dx, dy).
ROUTE_MEAN = (10.0, 0.0, 0.0, 0.0)
ROUTE_STD = (20.0, 20.0, 20.0, 20.0)


class DriftFeatureBuilder(TransfuserFeatureBuilder):
    """Feature builder for the Drift agent."""

    def __init__(self, config: DriftConfig):
        super().__init__(config)
        self._config = config
        self._route_mean = torch.tensor(ROUTE_MEAN, dtype=torch.float32)
        self._route_std = torch.tensor(ROUTE_STD, dtype=torch.float32)

    def get_unique_name(self) -> str:
        """Inherited, see superclass."""
        return f"drift_feature_v2_{self._config.route_num}x{self._config.lane_len}"

    def compute_features(self, agent_input: AgentInput) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        features = super().compute_features(agent_input)
        features["route_lanes"] = self._get_route_feature(agent_input)
        return features

    def _get_route_feature(self, agent_input: AgentInput) -> torch.Tensor:
        """Normalized route centreline ``[route_num, lane_len, 4]``."""
        route_num, lane_len = int(self._config.route_num), int(self._config.lane_len)
        route = getattr(agent_input, "route_lanes", None)
        if route is None:
            roadblocks = getattr(agent_input, "route_roadblock_ids", None)
            if roadblocks is None:
                raise ValueError("Drift requires route_lanes or explicit navigation metadata; route is missing")
            if len(roadblocks) == 0:
                route = np.zeros((route_num, lane_len, 4), dtype=np.float32)
            else:
                if agent_input.route_map_name is None or agent_input.route_ego_pose is None:
                    raise ValueError("Route roadblocks require a map name and global ego rear-axle pose")
                route = extract_route_lanes(get_map_api(agent_input.route_map_name),
                                            StateSE2(*agent_input.route_ego_pose), roadblocks, route_num, lane_len)
        route = torch.as_tensor(np.asarray(route, dtype=np.float32))

        if route.shape != (route_num, lane_len, 4):
            raise ValueError(f"route_lanes must be [{route_num}, {lane_len}, 4], got {tuple(route.shape)}")
        if not torch.isfinite(route).all():
            raise ValueError("Non-finite route geometry")

        padding = route.abs().sum(dim=-1) == 0
        route = (route - self._route_mean) / self._route_std
        route[padding] = 0.0
        return route
