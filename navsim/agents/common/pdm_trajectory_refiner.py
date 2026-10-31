"""Offline PDM trajectory refinement for extra training supervision.

This module reproduces the candidate-generation / simulation / scoring pipeline
of :class:`PDMClosedPlanner` on top of an existing NAVSIM ``MetricCache``:

1. rebuild the PDM proposal manager from the cached centerline, lateral offsets
   and IDM policies,
2. add smooth GT-neighbourhood proposals and simulate all candidates,
3. preserve native dense labels and score the resampled NAVSIM output,
   each paired with the cached NAVSIM reference; check both label and rollout,
4. select a diverse feasible pool within a GT-deviation budget,
5. retain human GT when no refined candidate qualifies.

The result includes a NAVSIM-local ``[K, num_poses, 3]`` pool that can be stored by
``run_pdm_refinement_caching.py`` and consumed by ``PDMRefinedTargetBuilder``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import numpy.typing as npt
from shapely.geometry import Point

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.common.dataclasses import Trajectory
from navsim.agents.common.pdm_refined_target import CACHE_SCHEMA_VERSION, QUALITY_PROTOCOL
from navsim.agents.common.trajectory_sampling import interpolate_trajectory
from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.planning.simulation.planner.pdm_planner.proposal.batch_idm_policy import BatchIDMPolicy
from navsim.planning.simulation.planner.pdm_planner.proposal.pdm_generator import PDMGenerator
from navsim.planning.simulation.planner.pdm_planner.proposal.pdm_proposal import PDMProposalManager
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import parallel_discrete_path
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array, coords_array_to_polygon_array
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex


@dataclass
class PDMRefineResult:
    """Result of refining one scene trajectory with PDM."""

    refined_trajectory: npt.NDArray[np.float32]  # [num_poses, 3], ego frame
    refined_valid: bool
    pdm_score: float
    gt_pdm_score: float
    gt_deviation: float
    selected_source: str  # "pdm" | "gt_neighbourhood" | "gt" | "fallback_gt"
    num_candidates: int
    refined_trajectories: npt.NDArray[np.float32]  # [K, num_poses, 3], diverse positives
    refined_scores: npt.NDArray[np.float32]
    refined_deviations: npt.NDArray[np.float32]
    refined_sources: List[str]
    interval_length: float
    refined_trajectory_dense: npt.NDArray[np.float32]
    refined_trajectories_dense: npt.NDArray[np.float32]
    dense_interval_length: float
    diagnostics: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "quality_protocol": QUALITY_PROTOCOL,
            "interval_length": self.interval_length,
            "dense_interval_length": self.dense_interval_length,
            "refined_trajectory_dense": self.refined_trajectory_dense.astype(np.float32),
            "refined_trajectories_dense": self.refined_trajectories_dense.astype(np.float32),
            "coordinate_frame": "ego_rear_axle",
            "refined_trajectory": self.refined_trajectory.astype(np.float32),
            "refined_valid": bool(self.refined_valid),
            "pdm_score": float(self.pdm_score),
            "gt_pdm_score": float(self.gt_pdm_score),
            "gt_deviation": float(self.gt_deviation),
            "selected_source": str(self.selected_source),
            "num_candidates": int(self.num_candidates),
            "diagnostics": self.diagnostics,
            "refined_trajectories": self.refined_trajectories.astype(np.float32),
            "refined_scores": self.refined_scores.astype(np.float32),
            "refined_deviations": self.refined_deviations.astype(np.float32),
            "refined_sources": self.refined_sources,
        }


class PDMTrajectoryRefiner:
    """Generate and score PDM candidates for a cached NAVSIM scene."""

    def __init__(
        self,
        proposal_sampling: TrajectorySampling,
        trajectory_sampling: TrajectorySampling,
        output_sampling: TrajectorySampling,
        lateral_offsets: Optional[List[float]] = None,
        speed_limit_fraction: Optional[List[float]] = None,
        fallback_target_velocity: float = 15.0,
        min_gap_to_lead_agent: float = 1.0,
        headway_time: float = 1.5,
        accel_max: float = 1.5,
        decel_max: float = 3.0,
        max_gt_deviation: float = 2.0,
        gt_deviation_weight: float = 0.0,
        min_score_gain: float = 0.0,
        require_no_collision: bool = True,
        require_drivable: bool = True,
        use_map_speed_limit: bool = True,
        max_refined_trajectories: int = 8,
        min_pairwise_distance: float = 0.25,
        gt_lateral_offsets: Optional[List[float]] = None,
        gt_time_scales: Optional[List[float]] = None,
        require_ttc: bool = True,
        require_driving_direction: bool = True,
        max_tracking_error: float = 0.5,
        pool_require_gt_score: bool = False,
    ):
        if proposal_sampling.interval_length != trajectory_sampling.interval_length:
            raise ValueError("proposal_sampling and trajectory_sampling must share the interval length")
        if output_sampling.interval_length < proposal_sampling.interval_length:
            raise ValueError("output_sampling is finer than proposal_sampling")
        if trajectory_sampling.num_poses < proposal_sampling.num_poses:
            raise ValueError("trajectory_sampling must cover the proposal horizon")
        if abs(output_sampling.time_horizon - proposal_sampling.time_horizon) > 1e-6:
            raise ValueError("Output labels must cover the scored proposal horizon")

        self._proposal_sampling = proposal_sampling
        self._trajectory_sampling = trajectory_sampling
        self._output_sampling = output_sampling

        self._generator = PDMGenerator(trajectory_sampling, proposal_sampling)
        self._simulator = PDMSimulator(proposal_sampling)
        self._scorer = PDMScorer(proposal_sampling)

        self._lateral_offsets = list(lateral_offsets) if lateral_offsets is not None else []
        self._idm_kwargs = {
            "speed_limit_fraction": list(speed_limit_fraction)
            if speed_limit_fraction is not None
            else [0.2, 0.4, 0.6, 0.8, 1.0],
            "fallback_target_velocity": float(fallback_target_velocity),
            "min_gap_to_lead_agent": float(min_gap_to_lead_agent),
            "headway_time": float(headway_time),
            "accel_max": float(accel_max),
            "decel_max": float(decel_max),
        }

        self._max_gt_deviation = float(max_gt_deviation)
        self._gt_deviation_weight = float(gt_deviation_weight)
        self._min_score_gain = float(min_score_gain)
        self._use_map_speed_limit = bool(use_map_speed_limit)
        self._max_refined = int(max_refined_trajectories)
        self._min_pairwise_distance = float(min_pairwise_distance)
        self._gt_lateral_offsets = list(gt_lateral_offsets) if gt_lateral_offsets is not None else [-0.5, 0.0, 0.5]
        self._gt_time_scales = list(gt_time_scales) if gt_time_scales is not None else [0.9, 1.0, 1.1]
        self._max_tracking_error = float(max_tracking_error)
        if not isinstance(pool_require_gt_score, bool):
            raise ValueError('pool_require_gt_score must be a boolean')
        self._pool_require_gt_score = pool_require_gt_score
        if not all((require_no_collision, require_drivable, require_ttc, require_driving_direction)):
            raise ValueError('Refine supervision requires all feasibility checks; relaxed labels are not supported')
        if not np.isfinite(self._max_tracking_error) or self._max_tracking_error <= 0:
            raise ValueError('max_tracking_error must be finite and positive (meters)')
        if self._max_refined < 1 or self._min_pairwise_distance <= 0 or self._max_gt_deviation < 0:
            raise ValueError("Invalid refined capacity, diversity distance or GT deviation")
        limits = (self._min_pairwise_distance, self._max_gt_deviation, self._gt_deviation_weight, self._min_score_gain)
        if any(not np.isfinite(v) or v < 0 for v in limits):
            raise ValueError("Refinement thresholds must be finite and non-negative")
        if any(not np.isfinite(v) or v <= 0 for v in self._gt_time_scales):
            raise ValueError("GT time scales must be finite and positive")
        if not np.isfinite(self._gt_lateral_offsets).all():
            raise ValueError("GT lateral offsets must be finite")

        step = int(round(float(output_sampling.interval_length) / float(proposal_sampling.interval_length)))
        if step < 1 or abs(step * proposal_sampling.interval_length - output_sampling.interval_length) > 1e-6:
            raise ValueError("output interval must be a multiple of the proposal interval")
        # PDM state arrays include t=0; Drift prediction arrays do not.
        indices = np.arange(step, step * int(output_sampling.num_poses) + 1, step, dtype=np.int64)
        if indices[-1] >= int(proposal_sampling.num_poses) + 1:
            raise ValueError("output_sampling exceeds the proposal horizon")
        self._output_indices = indices

    @property
    def output_sampling(self) -> TrajectorySampling:
        return self._output_sampling

    def refine(
        self,
        metric_cache: MetricCache,
        gt_trajectory: Trajectory,
        map_api: Optional[AbstractMap] = None,
    ) -> PDMRefineResult:
        """Refine ``gt_trajectory`` with PDM candidates from ``metric_cache``."""
        gt_poses = np.asarray(gt_trajectory.poses, dtype=np.float64)
        expected = (int(self._output_sampling.num_poses), 3)
        if gt_poses.shape != expected or not np.isfinite(gt_poses).all():
            raise ValueError(f"GT trajectory must be {expected}, got {gt_poses.shape}")
        if abs(gt_trajectory.trajectory_sampling.interval_length - self.output_sampling.interval_length) > 1e-6:
            raise ValueError("GT timestamps do not match output_sampling")

        ego_state = metric_cache.ego_state
        if metric_cache.centerline is None or metric_cache.observation is None:
            raise ValueError("Metric cache lacks the centerline or observation required for refinement")

        proposal_manager = self._build_proposal_manager(metric_cache, map_api)
        proposal_states = self._generator.generate_proposals(
            ego_state, metric_cache.observation, proposal_manager
        )

        gt_states = self._trajectory_to_states(gt_trajectory, ego_state)
        # PDMGenerator allocates the longer final-trajectory array (51 states
        # with the default config), but only fills the proposal horizon (41).
        proposal_states = proposal_states[:, : self._proposal_sampling.num_poses + 1]
        neighbours = self._gt_neighbourhood(gt_poses)
        state_batches = [gt_states[None], proposal_states]
        if neighbours:
            state_batches.append(np.stack([self._trajectory_to_states(Trajectory(p, self.output_sampling), ego_state) for p in neighbours]))
        states = np.concatenate(state_batches, axis=0)
        simulated_states = self._simulator.simulate_proposals(states, ego_state)

        candidates = np.concatenate(
            [gt_poses[None], np.stack([self._states_to_local(simulated_states[i], ego_state) for i in range(1, len(simulated_states))])],
            axis=0,
        ).astype(np.float32)  # score exactly the precision persisted in the label cache
        # Preserve the actual simulator's 10 Hz path. Re-interpolating the 2 Hz
        # output creates artificial velocity/jerk jumps in rec supervision.
        gt_dense = interpolate_trajectory(gt_poses, self._proposal_sampling.num_poses,
                                         self._proposal_sampling.interval_length, self.output_sampling.interval_length)
        dense_candidates = np.concatenate([gt_dense[None], np.stack([
            self._states_to_local(simulated_states[i], ego_state, dense=True)
            for i in range(1, len(simulated_states))])], axis=0).astype(np.float32)
        deviations = np.linalg.norm(candidates[..., :2] - gt_poses[None, ..., :2], axis=-1).mean(axis=-1)
        if not np.isfinite(candidates).all() or not np.isfinite(deviations).all():
            raise ValueError("PDM simulation produced non-finite candidate labels")
        # Score the exact 2 Hz labels after re-tracking them. Pair each with the
        # same cached PDM reference, as navsim.evaluate.pdm_score does; scoring
        # the entire candidate pool changes the progress denominator.
        self._last_label_checks = None
        scores, feasible = self._score_labels(candidates, metric_cache, dense_candidates)
        eligible = feasible & np.isfinite(scores) & np.isfinite(deviations) & (deviations <= self._max_gt_deviation)
        sources = ["gt"] + ["pdm"] * len(proposal_states) + ["gt_neighbourhood"] * len(neighbours)
        diagnostics = self._diagnose_candidates(scores, feasible, deviations, eligible, sources)
        diagnostics['initial_speed_mps'] = float(np.linalg.norm(ego_state.dynamic_car_state.rear_axle_velocity_2d.array))
        diagnostics['gt_endpoint_m'] = float(np.linalg.norm(gt_poses[-1, :2]))
        if not eligible.any():
            return self._fallback(gt_poses, "fallback_gt", num_candidates=len(candidates), gt_score=float(scores[0]), diagnostics=diagnostics)

        indices = self._select_diverse_indices(candidates, scores, deviations, eligible)
        selected_eligible = np.zeros_like(eligible)
        selected_eligible[indices] = True
        selected_eligible[0] = eligible[0]
        best_idx = self._select_candidate_index(scores, deviations, selected_eligible) if selected_eligible.any() else 0
        diagnostics['selected_pool'] = len(indices)
        diagnostics['pool_score_rejected'] = diagnostics['feasible_below_gt_score_count'] if self._pool_require_gt_score else 0
        diagnostics['diversity_or_capacity_rejected'] = diagnostics['eligible_count'] - len(indices) - diagnostics['pool_score_rejected']
        diagnostics['selected_by_source'] = {source: sum(sources[i] == source for i in indices)
                                             for source in ('pdm', 'gt_neighbourhood')}
        return PDMRefineResult(
            refined_trajectory=candidates[best_idx].astype(np.float32),
            refined_valid=best_idx != 0,
            pdm_score=float(scores[best_idx]),
            gt_pdm_score=float(scores[0]),
            gt_deviation=float(deviations[best_idx]),
            selected_source=sources[best_idx],
            num_candidates=len(candidates),
            refined_trajectories=candidates[indices].astype(np.float32),
            refined_scores=scores[indices].astype(np.float32),
            refined_deviations=deviations[indices].astype(np.float32),
            refined_sources=[sources[i] for i in indices],
            interval_length=float(self.output_sampling.interval_length),
            refined_trajectory_dense=dense_candidates[best_idx],
            refined_trajectories_dense=dense_candidates[indices],
            dense_interval_length=float(self._proposal_sampling.interval_length),
            diagnostics=diagnostics,
        )

    def _select_candidate_index(
        self,
        scores: npt.NDArray[np.float64],
        deviations: npt.NDArray[np.float64],
        eligible: npt.NDArray[np.bool_],
    ) -> int:
        """Return candidate index (0 = GT); candidates must already be eligible."""
        objective = scores - self._gt_deviation_weight * deviations
        objective = np.where(eligible, objective, -np.inf)
        best_idx = int(np.argmax(objective))

        # Keep the human trajectory unless PDM improves the score by a margin.
        if best_idx == 0 or (eligible[0] and scores[best_idx] < scores[0] + self._min_score_gain):
            return 0
        return best_idx

    def _select_diverse_indices(self, candidates, scores, deviations, eligible) -> List[int]:
        objective = scores - self._gt_deviation_weight * deviations
        chosen: List[int] = []
        for idx in np.argsort(-objective, kind="stable"):
            if idx == 0 or not eligible[idx]:
                continue
            if self._pool_require_gt_score and eligible[0] and scores[idx] < scores[0] + self._min_score_gain:
                continue
            distances = np.linalg.norm(candidates[[0] + chosen, :, :2] - candidates[idx, :, :2], axis=-1).mean(axis=-1)
            if (distances < self._min_pairwise_distance).any():
                continue
            chosen.append(int(idx))
            if len(chosen) == self._max_refined:
                break
        return chosen

    def _diagnose_candidates(self, scores, feasible, deviations, eligible, sources):
        """Per-scene overlapping rejection counts, excluding the human GT."""
        checks = self._last_label_checks
        result = {
            'candidate_count': len(scores) - 1,
            'gt_feasible': bool(feasible[0]),
            'gt_score': float(scores[0]),
            'feasible_count': int(feasible[1:].sum()),
            'eligible_count': int(eligible[1:].sum()),
            'over_gt_deviation_count': int((deviations[1:] > self._max_gt_deviation).sum()),
            'feasible_below_gt_score_count': int((eligible[1:] & (scores[1:] < scores[0] + self._min_score_gain)).sum()) if eligible[0] else 0,
            'source_count': {source: sources.count(source) for source in ('pdm', 'gt_neighbourhood')},
            'selected_pool': 0,
            'pool_score_rejected': 0,
            'diversity_or_capacity_rejected': 0,
            'selected_by_source': {'pdm': 0, 'gt_neighbourhood': 0},
        }
        if checks is not None:
            for key in ('tracking_pass', 'raw_contact_free', 'tracked_contact_free'):
                result[key + '_failed'] = int((~checks[key][1:]).sum())
            for key in ('raw_metrics', 'tracked_metrics'):
                metric = checks[key][1:]
                result[f'{key}_nonfinite_failed'] = int((~np.isfinite(metric).all(axis=1)).sum())
                for i, name in enumerate(('collision', 'drivable', 'ttc', 'direction')):
                    result[f'{key}_{name}_failed'] = int((~np.isfinite(metric[:, i]) | (metric[:, i] < 1.)).sum())
        return result

    def _gt_neighbourhood(self, gt_poses) -> List[np.ndarray]:
        """Smooth lateral offsets and time warps around the human trajectory."""
        source = np.concatenate([np.zeros((1, 3)), gt_poses], axis=0)
        source[:, 2] = np.unwrap(source[:, 2])
        times = np.arange(len(source)) * self.output_sampling.interval_length
        u = times[1:] / times[-1]
        ramp = 10 * u**3 - 15 * u**4 + 6 * u**5
        candidates = []
        for scale in self._gt_time_scales:
            query = times[1:] * scale
            warped = np.stack([np.interp(query, times, source[:, i]) for i in range(3)], axis=-1)
            # Continue at terminal velocity instead of clipping a faster sample
            # into an artificial stop at the end of the demonstration.
            extra = np.maximum(query - times[-1], 0.0)
            warped += extra[:, None] * (source[-1] - source[-2]) / self.output_sampling.interval_length
            for offset in self._gt_lateral_offsets:
                if abs(scale - 1.0) < 1e-9 and abs(offset) < 1e-9:
                    continue
                candidate = warped.copy()
                normal = np.stack([-np.sin(warped[:, 2]), np.cos(warped[:, 2])], axis=-1)
                candidate[:, :2] += offset * ramp[:, None] * normal
                xy = np.concatenate([np.zeros((1, 2)), candidate[:, :2]], axis=0)
                delta = np.diff(xy, axis=0)
                moving = np.linalg.norm(delta, axis=-1) > 1e-4
                candidate[moving, 2] = np.arctan2(delta[moving, 1], delta[moving, 0])
                candidate[:, 2] = np.arctan2(np.sin(candidate[:, 2]), np.cos(candidate[:, 2]))
                candidates.append(candidate)
        return candidates

    def _score_labels(self, candidates, metric_cache, dense_candidates=None):
        ego = metric_cache.ego_state
        reference = get_trajectory_as_array(metric_cache.trajectory, self._proposal_sampling, ego.time_point)
        states = [reference] + [self._trajectory_to_states(Trajectory(p, self.output_sampling), ego) for p in candidates]
        simulated = self._simulator.simulate_proposals(np.stack(states), ego)
        scores = np.empty(len(candidates), dtype=np.float64)
        # transform_trajectory intentionally fills future velocity/acceleration
        # with zeros for the tracker. Reconstruct them before raw-label checks.
        if dense_candidates is None:
            raw = np.stack(states[1:])  # also supports auditing legacy 2 Hz labels
        else:
            if dense_candidates.shape != (len(candidates), self._proposal_sampling.num_poses, 3):
                raise ValueError('Dense refine labels must cover the complete proposal horizon')
            if not np.isfinite(dense_candidates).all() or not np.allclose(
                    dense_candidates[:, self._output_indices-1], candidates, rtol=0, atol=1e-5):
                raise ValueError('Dense labels must agree with the saved NAVSIM output')
            raw = np.stack([self._trajectory_to_states(Trajectory(p, self._proposal_sampling), ego)
                            for p in dense_candidates])
        dt = self._proposal_sampling.interval_length
        velocity = np.gradient(raw[..., StateIndex.POINT], dt, axis=1)
        yaw = raw[..., StateIndex.HEADING]
        cos, sin = np.cos(yaw), np.sin(yaw)
        # The cached PDM reference may contain pose-only (zero-dynamics) states.
        # Initial conditions must come from the observed ego, not that reference.
        vx, vy = ego.dynamic_car_state.rear_axle_velocity_2d.array
        velocity[:, 0, 0] = vx * cos[:, 0] - vy * sin[:, 0]
        velocity[:, 0, 1] = vx * sin[:, 0] + vy * cos[:, 0]
        acceleration = np.gradient(velocity, dt, axis=1)
        # PDM velocity/acceleration channels are longitudinal/lateral in the
        # vehicle frame, although positions and headings are in the world frame.
        for value, indices in ((velocity, StateIndex.VELOCITY_2D), (acceleration, StateIndex.ACCELERATION_2D)):
            raw[..., indices] = np.stack([value[..., 0]*cos + value[..., 1]*sin,
                                          -value[..., 0]*sin + value[..., 1]*cos], axis=-1)
        vehicle = ego.car_footprint.vehicle_parameters
        raw_coords = state_array_to_coords_array(raw, vehicle)
        tracked_coords = state_array_to_coords_array(simulated[1:], vehicle)
        tracking_error = np.linalg.norm(raw_coords - tracked_coords, axis=-1).max(axis=(1, 2))
        checks = {'tracking_error_m': tracking_error,
                  'tracking_pass': np.isfinite(tracking_error) & (tracking_error <= self._max_tracking_error),
                  'raw_contact_free': self._contact_free(raw_coords, metric_cache.observation),
                  'tracked_contact_free': self._contact_free(tracked_coords, metric_cache.observation),
                  'raw_metrics': np.empty((len(candidates), 5)),
                  'tracked_metrics': np.empty((len(candidates), 5))}
        self._last_label_checks = checks
        feasible = checks['tracking_pass'].copy()
        # Check all contacts, not only PDM's at-fault classification. Red-light
        # polygons are included when present; standard NAVSIM v1 metric caches
        # contain no traffic-light geometry, so this cannot certify signal rules.
        feasible &= checks['raw_contact_free'] & checks['tracked_contact_free']
        for i in range(len(candidates)):
            # Geometry and dynamics of the exact saved/interpolated label must
            # pass as well as the tracker rollout. A controller may hide bad labels.
            self._scorer.score_proposals(
                np.stack([reference, raw[i]]), metric_cache.observation, metric_cache.centerline,
                metric_cache.route_lane_ids, metric_cache.drivable_area_map,
            )
            feasible[i] &= self._passes_metrics()
            checks['raw_metrics'][i] = self._metric_values()
            scores[i] = self._scorer.score_proposals(
                simulated[[0, i + 1]], metric_cache.observation, metric_cache.centerline,
                metric_cache.route_lane_ids, metric_cache.drivable_area_map,
            )[1]
            feasible[i] &= self._passes_metrics()
            checks['tracked_metrics'][i] = self._metric_values()
        if not np.isfinite(scores).all():
            raise ValueError("PDM scoring produced non-finite label scores")
        return scores, feasible

    def _passes_metrics(self):
        values = self._metric_values()
        # Comfort is a soft term in the existing PDM score, not a feasibility
        # veto. Keep it in diagnostics; collision/drivable/TTC/direction stay hard.
        return bool(np.isfinite(values).all() and (values[:4] >= 1.).all())

    def _metric_values(self):
        multi, weighted = self._scorer._multi_metrics, self._scorer._weighted_metrics
        return np.array([multi[MultiMetricIndex.NO_COLLISION, 1],
                           multi[MultiMetricIndex.DRIVABLE_AREA, 1],
                           weighted[WeightedMetricIndex.TTC, 1],
                           weighted[WeightedMetricIndex.DRIVING_DIRECTION, 1],
                           weighted[WeightedMetricIndex.COMFORTABLE, 1]])

    @staticmethod
    def _contact_free(coords, observation):
        polygons = coords_array_to_polygon_array(coords)
        valid = np.ones(len(coords), dtype=bool)
        for time_idx in range(coords.shape[1]):
            intersections = observation[time_idx].query(polygons[:, time_idx], predicate='intersects')
            if intersections.size:
                valid[intersections[0]] = False
        return valid

    # ------------------------------------------------------------------
    # candidates
    # ------------------------------------------------------------------
    def _build_proposal_manager(
        self,
        metric_cache: MetricCache,
        map_api: Optional[AbstractMap],
    ) -> PDMProposalManager:
        centerline = metric_cache.centerline
        paths = [centerline]
        for offset in self._lateral_offsets:
            paths.append(PDMPath(parallel_discrete_path(centerline.discrete_path, offset)))

        idm_policies = BatchIDMPolicy(**self._idm_kwargs)
        manager = PDMProposalManager(lateral_proposals=paths, longitudinal_policies=idm_policies)
        manager.update(self._resolve_speed_limit(metric_cache, map_api))
        return manager

    def _resolve_speed_limit(self, metric_cache: MetricCache, map_api: Optional[AbstractMap]) -> Optional[float]:
        if not self._use_map_speed_limit or map_api is None:
            return None

        ego_state = metric_cache.ego_state
        point = Point(float(ego_state.rear_axle.x), float(ego_state.rear_axle.y))
        lane_ids = metric_cache.drivable_area_map.intersects(point)
        route_lane_ids = set(metric_cache.route_lane_ids)

        for lane_id in lane_ids:
            if lane_id not in route_lane_ids:
                continue
            lane = map_api.get_map_object(lane_id, SemanticMapLayer.LANE)
            if lane is None:
                lane = map_api.get_map_object(lane_id, SemanticMapLayer.LANE_CONNECTOR)
            if lane is not None and lane.speed_limit_mps is not None and lane.speed_limit_mps > 0:
                return float(lane.speed_limit_mps)
        return None

    def _trajectory_to_states(self, trajectory: Trajectory, ego_state: EgoState) -> npt.NDArray[np.float64]:
        pdm_trajectory = transform_trajectory(trajectory, ego_state)
        return get_trajectory_as_array(
            pdm_trajectory,
            self._proposal_sampling,
            ego_state.time_point,
        )

    def _states_to_local(
        self,
        states: npt.NDArray[np.float64],
        ego_state: EgoState,
        dense: bool = False,
    ) -> npt.NDArray[np.float64]:
        poses = states[1:self._proposal_sampling.num_poses+1, :3] if dense else states[self._output_indices, :3]
        delta = poses[:, :2] - np.array([ego_state.rear_axle.x, ego_state.rear_axle.y])
        cos_h, sin_h = np.cos(ego_state.rear_axle.heading), np.sin(ego_state.rear_axle.heading)
        xy = np.stack(
            [cos_h * delta[:, 0] + sin_h * delta[:, 1], -sin_h * delta[:, 0] + cos_h * delta[:, 1]],
            axis=-1,
        )
        heading = np.arctan2(
            np.sin(poses[:, 2] - ego_state.rear_axle.heading),
            np.cos(poses[:, 2] - ego_state.rear_axle.heading),
        )
        return np.concatenate([xy, heading[:, None]], axis=-1)

    def _fallback(
        self,
        gt_poses: npt.NDArray[np.float64],
        source: str,
        num_candidates: int,
        gt_score: float = 0.0,
        diagnostics: Optional[dict] = None,
    ) -> PDMRefineResult:
        return PDMRefineResult(
            refined_trajectory=gt_poses.astype(np.float32),
            refined_valid=False,
            pdm_score=gt_score,
            gt_pdm_score=gt_score,
            gt_deviation=0.0,
            selected_source=source,
            num_candidates=int(num_candidates),
            refined_trajectories=np.empty((0, len(gt_poses), 3), dtype=np.float32),
            refined_scores=np.empty(0, dtype=np.float32),
            refined_deviations=np.empty(0, dtype=np.float32),
            refined_sources=[],
            interval_length=float(self.output_sampling.interval_length),
            refined_trajectory_dense=interpolate_trajectory(gt_poses, self._proposal_sampling.num_poses,
                self._proposal_sampling.interval_length, self.output_sampling.interval_length),
            refined_trajectories_dense=np.empty((0, self._proposal_sampling.num_poses, 3), dtype=np.float32),
            dense_interval_length=float(self._proposal_sampling.interval_length),
            diagnostics=diagnostics,
        )
