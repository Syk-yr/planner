from __future__ import annotations

from typing import List
from pathlib import Path
from dataclasses import dataclass

import lzma
import pickle
from uuid import uuid4

from nuplan.common.utils.io_utils import save_buffer
from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from navsim.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMDrivableMap


@dataclass
class MetricCache:
    """Dataclass for storing metric computation information."""

    file_path: Path
    trajectory: InterpolatedTrajectory
    ego_state: EgoState

    observation: PDMObservation
    centerline: PDMPath
    route_lane_ids: List[str]
    drivable_area_map: PDMDrivableMap

    def dump(self) -> None:
        """Dump metric cache to pickle with lzma compression."""
        # TODO: check if file_path must really be pickled
        pickle_object = pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL)
        payload = lzma.compress(pickle_object, preset=0)
        if is_s3_path(self.file_path):
            save_buffer(self.file_path, payload)
            return
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.file_path.with_name(f".{self.file_path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_bytes(payload)
            temporary.replace(self.file_path)
        finally:
            temporary.unlink(missing_ok=True)
