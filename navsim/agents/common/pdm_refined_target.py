"""PDM-refined trajectory target builder and supervision selection.

``PDMRefinedTargetBuilder`` reads the per-scene cache written by
``run_pdm_refinement_caching.py`` and adds it to the NAVSIM target dictionary.
For Drift it preserves native 10 Hz simulated poses as padded, masked positives.
Missing/obsolete caches are errors; an empty successfully scored pool is valid.

``select_supervision_targets`` implements the three supervision modes:

* ``none``    : original human GT only (baseline),
* ``refined`` : PDM-refined trajectory where valid, GT otherwise,
* ``mixed``   : per-sample random choice between refined and GT.
"""

from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from navsim.common.dataclasses import Scene
from navsim.planning.training.abstract_feature_target_builder import AbstractTargetBuilder

CACHE_FILE_NAME = "pdm_refined_target.gz"
CACHE_SCHEMA_VERSION = 3
QUALITY_PROTOCOL = 'native_dense_and_tracked_safety_v1'


class PDMRefinedTargetBuilder(AbstractTargetBuilder):
    """Load the offline PDM-refined trajectory for a scene."""

    def __init__(self, config, cache_path: Optional[str] = None):
        self._config = config
        resolved = cache_path or getattr(config, "pdm_refined_cache_path", None)
        if resolved is None:
            raise ValueError("pdm_refined_cache_path is required by PDMRefinedTargetBuilder")
        self._cache_path = Path(resolved)
        self._future_len = getattr(config, "future_len", None)
        self._drift_dt = getattr(config, "drift_dt", None)
        self._capacity = int(getattr(config, "max_refined_trajectories", 8))
        if self._capacity < 1:
            raise ValueError("max_refined_trajectories must be positive")

    def get_unique_name(self) -> str:
        """Inherited, see superclass."""
        # The Drift agent adds an extra 10 Hz target, keep its cache separate.
        sampling = self._config.trajectory_sampling
        name = f"pdm_refined_target_v{CACHE_SCHEMA_VERSION}_{sampling.num_poses}x{sampling.interval_length:g}_k{self._capacity}"
        return f"{name}_drift{self._future_len}x{self._drift_dt:g}" if self._future_len else name

    def compute_targets(self, scene: Scene) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        metadata = scene.scene_metadata
        path = self._cache_path / metadata.log_name / metadata.initial_token / CACHE_FILE_NAME

        if not path.is_file():
            raise FileNotFoundError(f"Missing PDM-refined cache: {path}. Generate it before target caching.")

        with gzip.open(path, "rb") as file:
            data = pickle.load(file)
        return self.targets_from_payload(data, source=str(path))

    def targets_from_payload(self, data: dict, source: str = "in-memory refinement") -> Dict[str, torch.Tensor]:
        """Convert offline or freshly refined data through the same validation path."""
        num_poses = int(self._config.trajectory_sampling.num_poses)
        path = source
        if data.get("schema_version") != CACHE_SCHEMA_VERSION:
            raise ValueError(f"Outdated refined cache: {path}; regenerate with the v3 refiner")
        if data.get('quality_protocol') != QUALITY_PROTOCOL:
            raise ValueError(f'Missing raw-label/tracked feasibility checks: {path}; regenerate refinement')
        if data.get("coordinate_frame") != "ego_rear_axle" or not np.isclose(
            data.get("interval_length", -1), self._config.trajectory_sampling.interval_length
        ):
            raise ValueError(f"Refined cache frame/timestamps do not match the agent: {path}")

        refined = np.asarray(data["refined_trajectory"], dtype=np.float32)
        if refined.shape != (num_poses, 3) or not np.isfinite(refined).all():
            raise ValueError(f"Refined trajectory for {path} must be [{num_poses}, 3], got {refined.shape}")

        targets = self._empty_target(num_poses)
        targets["refined_trajectory"] = torch.from_numpy(refined)
        targets["refined_valid"] = torch.tensor(bool(data["refined_valid"]), dtype=torch.bool)
        pool = np.asarray(data["refined_trajectories"], dtype=np.float32)
        scores = np.asarray(data["refined_scores"], dtype=np.float32)
        if pool.ndim != 3 or pool.shape[1:] != (num_poses, 3) or scores.shape != (len(pool),):
            raise ValueError(f"Invalid refined candidate pool: {path}")
        if not np.isfinite(pool).all() or not np.isfinite(scores).all():
            raise ValueError(f"Non-finite refined labels: {path}")
        if (scores < 0).any() or (scores > 1).any():
            raise ValueError(f'Refined scores must be in [0, 1]: {path}')
        if bool(data['refined_valid']) and not any(np.array_equal(refined, candidate) for candidate in pool):
            raise ValueError(f'Selected refine is not a member of the screened pool: {path}')
        dense_dt = data.get('dense_interval_length', -1)
        if not np.isfinite(dense_dt) or dense_dt <= 0:
            raise ValueError(f'Missing native dense refine sampling: {path}')
        dense_steps = round(num_poses * self._config.trajectory_sampling.interval_length / dense_dt)
        dense_pool = np.asarray(data['refined_trajectories_dense'], dtype=np.float32)
        dense_selected = np.asarray(data['refined_trajectory_dense'], dtype=np.float32)
        if dense_pool.shape != (len(pool), dense_steps, 3) or dense_selected.shape != (dense_steps, 3):
            raise ValueError(f'Invalid native dense refine shape: {path}')
        ratio = self._config.trajectory_sampling.interval_length / dense_dt
        step = round(ratio)
        if step < 1 or not np.isclose(step, ratio) or dense_steps != num_poses * step:
            raise ValueError(f'Dense/NAVSIM timestamps disagree: {path}')
        if (not np.isfinite(dense_pool).all() or not np.isfinite(dense_selected).all()
                or not np.allclose(dense_pool[:, step-1::step], pool, rtol=0, atol=1e-5)
                or not np.allclose(dense_selected[step-1::step], refined, rtol=0, atol=1e-5)):
            raise ValueError(f'Dense labels do not match NAVSIM poses: {path}')
        if bool(data['refined_valid']) and not any(np.array_equal(dense_selected, candidate) for candidate in dense_pool):
            raise ValueError(f'Selected dense refine is not in the screened pool: {path}')
        count = min(len(pool), self._capacity)
        targets["refined_trajectories"][:count] = torch.from_numpy(pool[:count])
        targets["refined_trajectories_valid"][:count] = True
        targets["refined_trajectories_scores"][:count] = torch.from_numpy(scores[:count])
        if self._future_len is not None and self._drift_dt is not None:
            if dense_steps != self._future_len or not np.isclose(dense_dt, self._drift_dt):
                raise ValueError(f'Native dense refine timestamps do not match Drift: {path}')
            targets["refined_trajectory_drift"] = torch.from_numpy(dense_selected)
            targets["refined_trajectories_drift"][:count] = torch.from_numpy(dense_pool[:count])
        return targets

    def _empty_target(self, num_poses: int) -> Dict[str, torch.Tensor]:
        zeros = torch.zeros(num_poses, 3, dtype=torch.float32)
        targets = {
            "refined_trajectory": zeros,
            "refined_valid": torch.tensor(False, dtype=torch.bool),
            "refined_trajectories": torch.zeros(self._capacity, num_poses, 3),
            "refined_trajectories_valid": torch.zeros(self._capacity, dtype=torch.bool),
            "refined_trajectories_scores": torch.zeros(self._capacity),
        }
        if self._future_len is not None and self._drift_dt is not None:
            targets["refined_trajectory_drift"] = torch.zeros(int(self._future_len), 3, dtype=torch.float32)
            targets["refined_trajectories_drift"] = torch.zeros(self._capacity, int(self._future_len), 3)
        return targets


def select_supervision_targets(
    targets: Dict[str, torch.Tensor],
    mode: str,
    mix_prob: float = 0.5,
    key: str = "trajectory",
) -> Dict[str, torch.Tensor]:
    """Replace ``targets[key]`` with the PDM-refined trajectory for training."""
    if targets is None or mode == "none":
        return targets
    if mode not in ("refined", "mixed"):
        raise ValueError(f"Unknown refined supervision mode {mode!r}")

    refined_key = f"refined_{key}"
    if refined_key not in targets:
        raise ValueError(f"Missing {refined_key}; regenerate the refined target cache")

    gt = targets[key]
    refined = targets[refined_key]
    if gt.shape != refined.shape:
        raise ValueError(f"{refined_key} shape {tuple(refined.shape)} does not match {key} {tuple(gt.shape)}")

    valid = targets.get("refined_valid")
    if valid is None:
        raise ValueError("Missing refined_valid mask")
    else:
        valid = valid.reshape(-1).to(device=gt.device, dtype=torch.bool)
    if valid.shape != (gt.shape[0],) or not torch.isfinite(refined[valid]).all():
        raise ValueError("Invalid refined mask or non-finite valid refined labels")

    if mode == "mixed":
        if not 0.0 <= mix_prob <= 1.0:
            raise ValueError("refined_mix_prob must be within [0, 1]")
        choose = torch.rand(gt.shape[0], device=gt.device) < mix_prob
    else:
        choose = torch.ones_like(valid)

    use_refined = choose & valid
    selected = torch.where(use_refined[:, None, None], refined, gt)

    selected_targets = dict(targets)
    selected_targets[key] = selected
    return selected_targets
