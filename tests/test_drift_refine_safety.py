"""Adversarial label checks using real NAVSIM PDM geometry and dynamics."""
import unittest
import numpy as np
from shapely.geometry import box
from unittest.mock import patch

from test_drift_refinement import straight_scene, make_refiner
from navsim.agents.drift.drift_config import DriftConfig
from navsim.agents.common.pdm_refined_target import PDMRefinedTargetBuilder
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex


class RefineSafetyTests(unittest.TestCase):
    def test_raw_excursion_rejected_even_if_controller_hides_it(self):
        cache, gt = straight_scene()
        refiner = make_refiner()
        good = refiner._trajectory_to_states(gt, cache.ego_state)
        bad = gt.poses.copy()
        bad[3, 1] = 8.  # unsafe nominal target, apparently perfect tracked rollout
        with patch.object(refiner._simulator, 'simulate_proposals', return_value=np.stack([good, good])):
            scores, valid = refiner._score_labels(bad[None], cache)
        self.assertAlmostEqual(scores[0], 1.)
        self.assertFalse(valid[0])

    def test_all_contacts_and_available_red_light_polygons_rejected(self):
        cache, gt = straight_scene()
        refiner = make_refiner()
        states = refiner._trajectory_to_states(gt, cache.ego_state)[None]
        from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
        coords = state_array_to_coords_array(states, cache.ego_state.car_footprint.vehicle_parameters)
        self.assertTrue(refiner._contact_free(coords, cache.observation)[0])
        for token in ('rear_contact', 'red_light_lane'):
            observation = [PDMOccupancyMap([token], [box(8., -1., 9., 1.)])] * 41
            self.assertFalse(refiner._contact_free(coords, observation)[0])

    def test_comfort_is_soft_but_ttc_remains_a_hard_gate(self):
        cache, gt = straight_scene()
        refiner = make_refiner()
        scores, valid = refiner._score_labels(gt.poses[None], cache)
        self.assertTrue(valid[0])
        self.assertGreater(scores[0], 0.)
        comfortable_score = refiner._scorer._aggregate_scores()[1]
        refiner._scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, 1] = 0.
        self.assertTrue(refiner._passes_metrics())
        self.assertLess(refiner._scorer._aggregate_scores()[1], comfortable_score)
        refiner._scorer._weighted_metrics[WeightedMetricIndex.TTC, 1] = 0.
        self.assertFalse(refiner._passes_metrics())
        with self.assertRaisesRegex(ValueError, 'all feasibility'):
            make_refiner(require_no_collision=False)

    def test_label_checks_are_invariant_to_world_rotation(self):
        from test_drift_refinement import EgoState, StateSE2, StateVector2D, TimePoint, get_pacifica_parameters
        from test_drift_refinement import InterpolatedTrajectory, PDMPath, PDMDrivableMap, SemanticMapLayer
        cache, gt = straight_scene()
        def rotated_ego(t):
            return EgoState.build_from_rear_axle(StateSE2(0., 5.*t, np.pi/2),
                StateVector2D(5., 0.), StateVector2D(0., 0.), 0.,
                TimePoint(int(round(t*1e6))), get_pacifica_parameters())
        cache.ego_state = rotated_ego(0.)
        cache.trajectory = InterpolatedTrajectory([rotated_ego(i*.1) for i in range(51)])
        cache.centerline = PDMPath([StateSE2(0., y, np.pi/2) for y in range(-20, 121)])
        cache.drivable_area_map = PDMDrivableMap(['roadblock', 'lane'],
            [SemanticMapLayer.ROADBLOCK, SemanticMapLayer.LANE], [box(-6, -30, 6, 130)]*2)
        scores, valid = make_refiner()._score_labels(gt.poses[None], cache)
        self.assertTrue(valid[0])
        self.assertAlmostEqual(scores[0], 1.)

    def test_pose_only_reference_does_not_override_observed_initial_speed(self):
        from test_drift_refinement import EgoState, StateVector2D
        from navsim.evaluate.pdm_score import transform_trajectory
        cache, gt = straight_scene()
        ego = cache.ego_state
        reference_origin = EgoState.build_from_rear_axle(ego.rear_axle,
            StateVector2D(0., 0.), StateVector2D(0., 0.), 0., ego.time_point,
            ego.car_footprint.vehicle_parameters)
        cache.trajectory = transform_trajectory(gt, reference_origin)
        _, valid = make_refiner()._score_labels(gt.poses[None], cache)
        self.assertTrue(valid[0])

    def test_old_or_unchecked_caches_cannot_become_rec_targets(self):
        cache, gt = straight_scene()
        result = make_refiner().refine(cache, gt)
        builder = PDMRefinedTargetBuilder(DriftConfig(pdm_refined_cache_path='unused'))
        payload = result.to_dict()
        builder.targets_from_payload(payload)
        with self.assertRaisesRegex(ValueError, 'Outdated'):
            builder.targets_from_payload(dict(payload, schema_version=2))
        with self.assertRaisesRegex(ValueError, 'feasibility'):
            builder.targets_from_payload(dict(payload, quality_protocol='unchecked'))
        with self.assertRaisesRegex(ValueError, 'screened pool'):
            builder.targets_from_payload(dict(payload, refined_valid=True, refined_trajectory=gt.poses+100))
        corrupted = dict(payload)
        corrupted['refined_trajectory_dense'] = payload['refined_trajectory_dense'].copy()
        corrupted['refined_trajectory_dense'][4, 0] += 1.
        with self.assertRaisesRegex(ValueError, 'match NAVSIM'):
            builder.targets_from_payload(corrupted)

    def test_native_dense_labels_are_preserved_not_interpolated(self):
        cache, gt = straight_scene()
        refiner = make_refiner(lateral_offsets=[-1., 1.])
        result = refiner.refine(cache, gt)
        self.assertGreater(len(result.refined_trajectories_dense), 0)
        from navsim.agents.common.trajectory_sampling import interpolate_trajectory
        interpolated = np.stack([interpolate_trajectory(p, 40, .1, .5) for p in result.refined_trajectories])
        self.assertGreater(np.abs(interpolated-result.refined_trajectories_dense).max(), 1e-5)
        _, valid = refiner._score_labels(result.refined_trajectories, cache, result.refined_trajectories_dense)
        self.assertTrue(valid.all())


if __name__ == '__main__':
    unittest.main()
