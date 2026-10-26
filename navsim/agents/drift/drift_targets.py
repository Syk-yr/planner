"""Target builder for the Drift agent.

NAVSIM provides 2 Hz future poses (0.5 s).  Drift predicts at 10 Hz, so the
same ground-truth trajectory is linearly resampled to ``future_len`` steps at
``drift_dt``.  The original 2 Hz trajectory is kept as ``trajectory`` for the
NAVSIM loss fallback and metrics.
"""

from __future__ import annotations

from typing import Dict

import torch

from navsim.agents.drift.drift_config import DriftConfig
from navsim.common.dataclasses import Scene
from navsim.agents.common.trajectory_sampling import interpolate_trajectory
from navsim.planning.training.abstract_feature_target_builder import AbstractTargetBuilder


class DriftTargetBuilder(AbstractTargetBuilder):
    """Target builder for the Drift agent."""

    def __init__(self, config: DriftConfig):
        self._config = config

    def get_unique_name(self) -> str:
        """Inherited, see superclass."""
        return f"drift_target_{self._config.future_len}x{self._config.drift_dt:g}"

    def compute_targets(self, scene: Scene) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        num_poses = int(self._config.trajectory_sampling.num_poses)
        poses = scene.get_future_trajectory(num_trajectory_frames=num_poses).poses
        drift_poses = interpolate_trajectory(
            poses,
            future_len=int(self._config.future_len),
            drift_dt=float(self._config.drift_dt),
            interval=float(self._config.trajectory_sampling.interval_length),
        )
        return {
            "trajectory": torch.tensor(poses, dtype=torch.float32),
            "trajectory_drift": torch.tensor(drift_poses, dtype=torch.float32),
        }
