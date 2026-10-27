"""CPU regressions for sensor Drift and PDM supervision (no dataset/GPU needed).

Run from the repo root: python -m unittest discover -s tests -p test_drift_refinement.py -v
Uses real nuPlan PDM components on a synthetic empty straight road. This is not
a real-map, benchmark, or closed-loop driving validation.
"""

import csv
import gzip
import lzma
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf
from shapely.geometry import box

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.agents.drift.drift_agent import DriftAgent
from navsim.agents.drift.drift_config import DriftConfig
from navsim.agents.drift.drift_features import DriftFeatureBuilder
from navsim.agents.drift.drift_loss import official_drift_target, trajectory_to_drift_features
from navsim.agents.drift.drift_modules.drift_head import ModeDecoder23, SegModeDecoder23
from navsim.agents.drift.drift_targets import interpolate_trajectory
from navsim.agents.common.pdm_refined_target import PDMRefinedTargetBuilder, select_supervision_targets, CACHE_SCHEMA_VERSION
from navsim.agents.common.pdm_trajectory_refiner import PDMTrajectoryRefiner
from navsim.common.dataclasses import Trajectory
from navsim.agents.drift.drift_dataclasses import AgentInput
from navsim.agents.drift.drift_dataloader import MetricCacheLoader
from navsim.common.route_lanes import extract_route_lanes
from navsim.evaluate.pdm_score import pdm_score, select_pdm_trajectory
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMDrivableMap
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath


def make_refiner(**kwargs):
    return PDMTrajectoryRefiner(TrajectorySampling(num_poses=40, interval_length=0.1),
                                TrajectorySampling(num_poses=50, interval_length=0.1),
                                TrajectorySampling(num_poses=8, interval_length=0.5),
                                use_map_speed_limit=False, **kwargs)


def straight_scene():
    def ego_at(t):
        return EgoState.build_from_rear_axle(
            StateSE2(5.0 * t, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0),
            0.0, TimePoint(int(round(t * 1e6))), get_pacifica_parameters(),
        )
    proposal = TrajectorySampling(num_poses=40, interval_length=0.1)
    trajectory = TrajectorySampling(num_poses=50, interval_length=0.1)
    observation = PDMObservation(trajectory, proposal, map_radius=100.0, observation_sample_res=1)
    observation.update_detections_tracks([DetectionsTracks(TrackedObjects([])) for _ in range(51)])
    cache = MetricCache(
        Path("synthetic/metric_cache.pkl"), InterpolatedTrajectory([ego_at(i * 0.1) for i in range(51)]),
        ego_at(0.0), observation, PDMPath([StateSE2(x, 0.0, 0.0) for x in range(-20, 121)]),
        ["lane"], PDMDrivableMap(["roadblock", "lane"], [SemanticMapLayer.ROADBLOCK, SemanticMapLayer.LANE],
                                 [box(-30, -6, 130, 6), box(-30, -6, 130, 6)]),
    )
    poses = np.stack([2.5 * np.arange(1, 9), np.zeros(8), np.zeros(8)], axis=-1)
    return cache, Trajectory(poses)


class DriftRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_drift_amp_and_padding(self):
        torch.manual_seed(7)
        generated = (torch.randn(2, 4, 160) * 100).requires_grad_()
        positives = torch.randn(2, 2, 160) * 100
        base, base_scale, _ = official_drift_target(generated, positives)
        padded = torch.cat([positives, torch.full((2, 3, 160), float("nan"))], dim=1)
        mask = torch.tensor([[True, True, False, False, False]]).expand(2, -1)
        with torch.autocast("cpu", dtype=torch.float16):
            target, scale, _ = official_drift_target(generated, padded, positive_mask=mask)
        torch.testing.assert_close(target, base, atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(scale, base_scale)
        ((generated - target) / scale).square().mean().backward()
        self.assertTrue(torch.isfinite(generated.grad).all())
        self.assertFalse(target.requires_grad)
        changed, _, _ = official_drift_target(generated, positives[:, :1])
        self.assertGreater((changed - target).abs().max().item(), 1e-4)
        with self.assertRaises(ValueError):
            official_drift_target(generated, padded)

    def test_target_timestamps_and_heading(self):
        poses = np.stack([2.5 * np.arange(1, 9), np.zeros(8), np.zeros(8)], axis=-1)
        dense = interpolate_trajectory(poses, 40, 0.1, 0.5)
        np.testing.assert_allclose(dense[4::5], poses)
        normalized = trajectory_to_drift_features(torch.tensor(dense), torch.zeros(4), torch.tensor([0.5, 0.5, 1.0, 1.0]))
        torch.testing.assert_close(normalized[:, 0], torch.ones(40))
        wrapped = np.array([[0., 0., 3.1], [0., 0., -3.1]])
        result = interpolate_trajectory(wrapped, 10, 0.1, 0.5)
        self.assertGreater(abs(result[6, 2]), 3.0)

    def test_both_decoders_multimodal_backward_without_scoring_head(self):
        for segmented in (False, True):
            with self.subTest(segmented=segmented):
                config = DriftConfig(hidden_dim=24, num_heads=4, decoder_depth=1, num_modes=4,
                                     is_seg_decoder=segmented, drift_weight=0.0)
                head = (SegModeDecoder23 if segmented else ModeDecoder23)(config)
                scene = torch.randn(2, 5, 24, requires_grad=True)
                route = torch.randn(2, 25, 20, 4)
                gt = head.mode_bank[0:1].expand(2, -1, -1)
                positives = torch.stack([gt, head.mode_bank[2:3].expand_as(gt), torch.zeros_like(gt)], dim=1)
                mask = torch.tensor([[True, True, False], [True, False, False]])
                result = head(scene, route, gt, positives, mask)
                self.assertEqual(result["trajectory_candidates"].shape, (2, 4, 8, 3))
                self.assertNotIn("trajectory", result)
                self.assertNotIn("loss_score", result)
                self.assertNotIn("mode_logits", result)
                self.assertFalse(any("score_head" in name for name, _ in head.named_parameters()))
                self.assertEqual(result["loss_drift"].item(), 0.0)
                result["loss"].backward()
                self.assertTrue(torch.isfinite(scene.grad).all())
                for param in head.parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                head.eval()
                with torch.no_grad():
                    a, b = head(scene, route), head(scene, route, gt * 100)
                torch.testing.assert_close(a["trajectory_candidates"], b["trajectory_candidates"])
                self.assertNotIn("best_idx", a)

    def test_sensor_model_and_optimizer_contract(self):
        for segmented in (False, True):
            with self.subTest(segmented=segmented):
                self._sensor_model_and_optimizer_contract(segmented)

    def _sensor_model_and_optimizer_contract(self, segmented):
        config = DriftConfig(image_architecture="resnet18", lidar_architecture="resnet18", image_pretrained=False,
                             hidden_dim=24, num_heads=4, decoder_depth=1, num_modes=4, is_seg_decoder=segmented,
                             refined_supervision="multimodal", pdm_refined_cache_path="unused_for_cached_training")
        config.img_vert_anchors, config.img_horz_anchors = 2, 4
        config.lidar_vert_anchors = config.lidar_horz_anchors = 2
        agent = DriftAgent(config, lr=1e-4)
        features = {"camera_feature": torch.randn(2, 3, 64, 128, requires_grad=True),
                    "lidar_feature": torch.randn(2, 1, 256, 256, requires_grad=True),
                    "status_feature": torch.randn(2, 8), "route_lanes": torch.randn(2, 25, 20, 4)}
        targets = {"trajectory_drift": torch.zeros(2, 40, 3), "trajectory": torch.zeros(2, 8, 3),
                   "refined_trajectories_drift": torch.zeros(2, 8, 40, 3),
                   "refined_trajectories_valid": torch.zeros(2, 8, dtype=torch.bool)}
        outputs = agent(features, targets)
        outputs["loss"].backward()
        for name in ("camera_feature", "lidar_feature"):
            self.assertTrue(torch.isfinite(features[name].grad).all())
            self.assertGreater(features[name].grad.abs().sum().item(), 0.0)
        missing = [name for name, p in agent.named_parameters() if p.requires_grad and p.grad is None]
        self.assertEqual(missing, [])
        optimization = agent.get_optimizers()
        optimizer, scheduler = optimization["optimizer"], optimization["lr_scheduler"]
        for _ in range(4):
            self.assertAlmostEqual(optimizer.param_groups[1]["lr"] / optimizer.param_groups[0]["lr"], 0.5)
            optimizer.step()
            scheduler.step()
        agent.eval()
        with torch.no_grad():
            outputs = agent(features)
        metrics = agent.compute_loss(features, targets, outputs)
        self.assertLessEqual(metrics["oracle_ade"], metrics["all_mode_ade"] + 1e-5)
        self.assertNotIn("selected_ade", metrics)
        with self.assertRaisesRegex(ValueError, "metric_cache"):
            agent.compute_trajectory(None)
        # Exercise actual sensor -> candidate-list conversion without a real dataset.
        builder = SimpleNamespace(compute_features=lambda _: {key: value[0].detach() for key, value in features.items()})
        with patch.object(agent, "get_feature_builders", return_value=[builder]):
            candidates = agent.compute_trajectory_candidates(None)
        self.assertEqual(len(candidates), 4)
        self.assertEqual(candidates[0].poses.shape, (8, 3))
        cache, gt = straight_scene()
        with patch.object(agent, "compute_trajectory_candidates", return_value=[Trajectory(np.zeros_like(gt.poses)), gt]):
            self.assertIs(agent.compute_trajectory(None, metric_cache=cache), gt)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "partial.pt"
            torch.save({"state_dict": {"agent._model._head.state_mean": agent._model._head.state_mean.detach()}}, checkpoint)
            with self.assertRaises(RuntimeError):
                agent._load_checkpoint(str(checkpoint))
        keys = DriftAgent._remap_state_dict({"module.agent._transfuser_model._backbone.weight": torch.ones(1)})
        self.assertIn("_model._backbone.weight", keys)

    def test_pdm_candidate_selection_matches_existing_evaluator(self):
        cache, gt = straight_scene()
        sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
        simulator, scorer = PDMSimulator(sampling), PDMScorer(sampling)
        stopped = Trajectory(np.zeros_like(gt.poses))
        candidates = [stopped, gt, gt]
        expected = [pdm_score(cache, candidate, sampling, simulator, scorer) for candidate in candidates]
        trajectory, result, index = select_pdm_trajectory(cache, candidates, sampling, simulator, scorer)
        self.assertEqual(index, 1)
        self.assertIs(trajectory, gt)
        self.assertEqual(result, expected[index])
        self.assertGreater(result.score, expected[0].score)
        # Adding another candidate cannot change an existing candidate's PDM score.
        _, one_result, _ = select_pdm_trajectory(cache, [gt], sampling, simulator, scorer)
        self.assertEqual(result, one_result)
        with self.assertRaises(ValueError):
            select_pdm_trajectory(cache, [], sampling, simulator, scorer)
        with self.assertRaises(ValueError):
            select_pdm_trajectory(None, [gt], sampling, simulator, scorer)
        with self.assertRaises(ValueError):
            select_pdm_trajectory(cache, [Trajectory(np.full_like(gt.poses, np.nan))], sampling, simulator, scorer)
        with self.assertRaises(ValueError):
            select_pdm_trajectory(cache, [gt], TrajectorySampling(num_poses=20, interval_length=0.1), simulator, scorer)

    def test_pdm_evaluation_runner_and_submission_contract(self):
        from navsim.planning.script import run_pdm_score as runner
        from navsim.planning.script.run_create_submission_pickle import run_test_evaluation
        cache, gt = straight_scene()
        sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
        simulator, scorer = PDMSimulator(sampling), PDMScorer(sampling)
        agent = SimpleNamespace(requires_metric_cache=True, requires_scene=False, initialize=lambda: None,
                                get_sensor_config=lambda: None,
                                compute_trajectory_candidates=lambda _: [Trajectory(np.zeros_like(gt.poses)), gt])
        cfg = OmegaConf.create({"simulator": {}, "scorer": {}, "agent": {}, "metric_cache_path": "unused",
                               "train_test_split": {"scene_filter": {}}, "sensor_blobs_path": "unused",
                               "navsim_log_path": "unused"})
        scene_loader = SimpleNamespace(tokens=["token"], get_agent_input_from_token=lambda _: None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metric_cache.xz"
            with lzma.open(path, "wb") as file:
                pickle.dump(cache, file)
            loader = SimpleNamespace(tokens=["token"], metric_cache_paths={"token": path})
            with patch.object(runner, "instantiate", side_effect=[simulator, scorer, agent, SimpleNamespace()]), \
                 patch.object(runner, "MetricCacheLoader", return_value=loader), \
                 patch.object(runner, "SceneLoader", return_value=scene_loader):
                rows = runner.run_pdm_score([{"cfg": cfg, "log_file": "log", "tokens": ["token"]}])
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["valid"])
        self.assertTrue(rows[0]["pdm_selection"])
        self.assertAlmostEqual(rows[0]["score"], 1.0)
        # Fail before iterating scenes instead of writing an empty submission.
        with self.assertRaisesRegex(ValueError, "metric-cache"):
            run_test_evaluation(agent, None, Path("unused"), Path("unused"))

    def test_pdm_full_pipeline_and_exact_label_scores(self):
        cache, gt = straight_scene()
        refiner = make_refiner(lateral_offsets=[-1.0, 1.0])
        result = refiner.refine(cache, gt)
        self.assertGreater(result.num_candidates, 15)
        self.assertGreater(len(result.refined_trajectories), 1)
        self.assertLessEqual(len(result.refined_trajectories), 8)
        for pose, score in zip(result.refined_trajectories, result.refined_scores):
            actual = pdm_score(cache, Trajectory(pose), refiner._proposal_sampling,
                               PDMSimulator(refiner._proposal_sampling), PDMScorer(refiner._proposal_sampling))
            self.assertAlmostEqual(score, actual.score, places=5)
            self.assertEqual(actual.no_at_fault_collisions, 1.0)
            self.assertEqual(actual.drivable_area_compliance, 1.0)
        pool = np.concatenate([gt.poses[None], result.refined_trajectories], axis=0)
        for i in range(len(pool)):
            for j in range(i):
                self.assertGreaterEqual(np.linalg.norm(pool[i, :, :2] - pool[j, :, :2], axis=-1).mean(), 0.25 - 1e-5)

    def test_pdm_initial_state_and_sampling_validation(self):
        cache, _ = straight_scene()
        refiner = make_refiner()
        states = np.zeros((41, 11))
        states[:, 0] = np.arange(41) * 0.5
        np.testing.assert_allclose(refiner._states_to_local(states, cache.ego_state)[:, 0], 2.5 * np.arange(1, 9))
        with self.assertRaises(ValueError):
            PDMTrajectoryRefiner(TrajectorySampling(num_poses=40, interval_length=0.1),
                                 TrajectorySampling(num_poses=50, interval_length=0.1),
                                 TrajectorySampling(num_poses=16, interval_length=0.25))

    def test_diversity_and_ineligible_gt(self):
        refiner = make_refiner(max_refined_trajectories=3)
        candidates = np.zeros((5, 8, 3))
        candidates[:, :, 0] = np.array([0., 0.01, 0.5, 0.51, 1.0])[:, None]
        indices = refiner._select_diverse_indices(candidates, np.ones(5), np.zeros(5), np.ones(5, dtype=bool))
        self.assertEqual(indices, [2, 4])
        selected = refiner._select_candidate_index(np.array([0.8, 0.7]), np.zeros(2), np.array([False, True]))
        self.assertEqual(selected, 1)

    def test_refined_cache_roundtrip_masks_and_failures(self):
        cache, gt = straight_scene()
        result = make_refiner().refine(cache, gt)
        with tempfile.TemporaryDirectory() as directory:
            config = DriftConfig(pdm_refined_cache_path=directory, refined_supervision="multimodal")
            builder = PDMRefinedTargetBuilder(config)
            scene = SimpleNamespace(scene_metadata=SimpleNamespace(log_name="log", initial_token="token"))
            with self.assertRaises(FileNotFoundError):
                builder.compute_targets(scene)
            path = Path(directory) / "log/token/pdm_refined_target.gz"
            path.parent.mkdir(parents=True)
            with gzip.open(path, "wb") as file:
                pickle.dump(result.to_dict(), file)
            targets = builder.compute_targets(scene)
            count = len(result.refined_trajectories)
            self.assertEqual(targets["refined_trajectories_valid"].sum(), count)
            self.assertEqual(targets["refined_trajectories_drift"].shape, (8, 40, 3))
            torch.testing.assert_close(targets["refined_trajectories_drift"][:count, 4::5], targets["refined_trajectories"][:count])
            torch.testing.assert_close(targets["refined_trajectories_drift"][:count],
                                       torch.from_numpy(result.refined_trajectories_dense))
            with gzip.open(path, "wb") as file:
                pickle.dump({"refined_trajectory": gt.poses}, file)
            with self.assertRaises(ValueError):
                builder.compute_targets(scene)

    def test_supervision_replacement_keeps_invalid_gt(self):
        targets = {"trajectory": torch.zeros(2, 8, 3), "refined_trajectory": torch.ones(2, 8, 3),
                   "refined_valid": torch.tensor([True, False])}
        selected = select_supervision_targets(targets, "mixed", mix_prob=1)
        self.assertEqual(selected["trajectory"][0].sum(), 24)
        self.assertEqual(selected["trajectory"][1].sum(), 0)
        self.assertEqual(targets["trajectory"].sum(), 0)
        with self.assertRaises(ValueError):
            select_supervision_targets({"trajectory": targets["trajectory"]}, "mixed")

    def test_no_eligible_refinement_retains_gt_with_empty_pool(self):
        cache, gt = straight_scene()
        cache.drivable_area_map = PDMDrivableMap(["roadblock", "lane"],
            [SemanticMapLayer.ROADBLOCK, SemanticMapLayer.LANE], [box(100, 100, 110, 110)] * 2)
        result = make_refiner().refine(cache, gt)
        self.assertFalse(result.refined_valid)
        self.assertEqual(result.refined_trajectories.shape, (0, 8, 3))
        np.testing.assert_allclose(result.refined_trajectory, gt.poses)
        cache.centerline = None
        with self.assertRaises(ValueError):
            make_refiner().refine(cache, gt)

    def test_metadata_shards_and_windows_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata = Path(directory) / "metadata"
            metadata.mkdir()
            for index, path in enumerate(["/cache/log/token_a/metric_cache.pkl", "C:\\cache\\log\\token_b\\metric_cache.pkl"]):
                with (metadata / f"{index}.csv").open("w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(["file_name"])
                    writer.writerow([path])
            self.assertEqual(set(MetricCacheLoader(Path(directory)).tokens), {"token_a", "token_b"})

    def test_route_geometry_custom_dimensions_and_lazy_baseline(self):
        lane = SimpleNamespace(id="lane", get_roadblock_id=lambda: "1",
                               baseline_path=SimpleNamespace(discrete_path=[StateSE2(10., 20., 0.), StateSE2(10., 30., 0.)]))
        map_api = SimpleNamespace(get_proximal_map_objects=lambda **kw: {SemanticMapLayer.LANE: [lane]})
        lanes = extract_route_lanes(map_api, StateSE2(10., 20., np.pi / 2), [1], route_num=2, lane_len=4)
        np.testing.assert_allclose(lanes[0, :, 0], np.linspace(0, 10, 4), atol=1e-6)
        np.testing.assert_allclose(lanes[0, :, 1], 0, atol=1e-6)
        feature = DriftFeatureBuilder(DriftConfig(route_num=2, lane_len=4))
        agent_input = AgentInput([], [], [], route_roadblock_ids=["1"], route_map_name="synthetic", route_ego_pose=np.array([10., 20., np.pi / 2]))
        with patch("navsim.agents.drift.drift_features.get_map_api", return_value=map_api):
            self.assertEqual(feature._get_route_feature(agent_input).shape, (2, 4, 4))
        with self.assertRaises(ValueError):
            feature._get_route_feature(AgentInput([], [], []))

    def test_cache_worker_result_aggregation(self):
        from navsim.planning.script import run_pdm_refinement_caching as script
        loader = SimpleNamespace(tokens=["token"], scene_frames_dicts={"token": [{"log_name": "log"}]})
        cfg = OmegaConf.create({"navsim_log_path": "unused", "metric_cache_path": "unused", "train_test_split": {"scene_filter": {}}})
        with patch.object(script, "build_logger"), patch.object(script, "build_worker"), \
                patch.object(script, "instantiate"), patch.object(script, "SceneLoader", return_value=loader), \
                patch.object(script, "MetricCacheLoader", return_value=SimpleNamespace(tokens=["token"])), \
                patch.object(script, "worker_map", return_value=[{"success": 1, "invalid": 0, "skipped": 0, "failure": 0}]):
            script.main.__wrapped__(cfg)

    def test_cache_worker_atomic_write_resume_and_rebuild(self):
        from navsim.planning.script import run_pdm_refinement_caching as script
        cache, gt = straight_scene()
        scene = SimpleNamespace(map_api=None, get_future_trajectory=lambda **kwargs: gt)
        loader = SimpleNamespace(tokens=["token"], scene_frames_dicts={"token": [{"log_name": "log"}]},
                                 get_scene_from_token=lambda token: scene)
        with tempfile.TemporaryDirectory() as directory:
            metric_path = Path(directory) / "metric_cache.pkl"
            metric_path.write_bytes(b"synthetic metric source fingerprint")
            metrics = SimpleNamespace(metric_cache_paths={"token": metric_path}, get_from_token=lambda token: cache)
            cfg = OmegaConf.create({"navsim_log_path": directory, "metric_cache_path": directory,
                                    "refined_cache_path": directory, "force_feature_computation": False,
                                    "refiner": {"audit": "synthetic"}, "train_test_split": {"scene_filter": {}}})
            with patch.object(script, "instantiate", side_effect=[make_refiner(), SimpleNamespace()] * 3), \
                    patch.object(script, "SceneLoader", return_value=loader), \
                    patch.object(script, "MetricCacheLoader", return_value=metrics):
                args = [{"cfg": cfg, "log_file": "log", "tokens": ["token"]}]
                self.assertEqual(script.refine_scenarios(args)[0]["success"], 1)
                self.assertEqual(script.refine_scenarios(args)[0]["skipped"], 1)
                output = Path(directory) / "log/token/pdm_refined_target.gz"
                output.write_bytes(b"incomplete write")
                self.assertEqual(script.refine_scenarios(args)[0]["success"], 1)
            self.assertEqual(list(output.parent.glob("*.tmp")), [])
            with gzip.open(output, "rb") as file:
                self.assertEqual(pickle.load(file)["schema_version"], CACHE_SCHEMA_VERSION)


if __name__ == "__main__":
    unittest.main()
