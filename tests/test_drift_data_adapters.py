import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from navsim.common import dataclasses as baseline
from navsim.common import dataloader as baseline_loader
from navsim.agents.drift import drift_dataloader
from navsim.agents.drift.drift_dataclasses import Scene, SensorConfig
from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent


class DataAdapterTests(unittest.TestCase):
    def test_sensor_requests_preserve_baseline_and_drift_inputs(self):
        configs = [SensorConfig.build_front_sensors([3]), TransfuserAgent.get_sensor_config(None)]
        for config in configs:
            self.assertIsInstance(config, baseline.SensorConfig)
            self.assertEqual(config.get_sensors_at_iteration(2), [])
            self.assertEqual(set(config.get_sensors_at_iteration(3)),
                             {'cam_f0', 'cam_l0', 'cam_r0', 'lidar_pc'})
        self.assertNotIn('build_front_sensors', vars(baseline.SensorConfig))

    def test_route_comes_from_current_history_frame(self):
        frames = []
        for index in range(3):
            status = baseline.EgoStatus(np.array([10. + index, 20., 0.]),
                                        np.zeros(2), np.zeros(2), np.ones(4))
            frames.append(SimpleNamespace(ego_status=status, cameras=None, lidar=None,
                                          roadblock_ids=[str(index)]))
        scene = Scene(SimpleNamespace(num_history_frames=2, map_name='test'), None, frames)
        agent_input = scene.get_agent_input()
        self.assertEqual(agent_input.route_roadblock_ids, ['1'])
        np.testing.assert_array_equal(agent_input.route_ego_pose, [11., 20., 0.])
        np.testing.assert_allclose(agent_input.ego_statuses[-1].ego_pose, np.zeros(3))
        self.assertNotIn('route_roadblock_ids', vars(baseline.AgentInput))

    def test_original_log_filter_matches_baseline_and_can_be_quiet(self):
        frames = [dict(token=str(index), roadblock_ids=['road']) for index in range(6)]
        scene_filter = baseline.SceneFilter(num_history_frames=2, num_future_frames=1,
                                            frame_interval=1, tokens=['1', '3'])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'log.pkl').write_bytes(pickle.dumps(frames))
            with patch.object(baseline_loader, 'tqdm', side_effect=lambda items, **kwargs: items):
                expected, _ = baseline_loader.filter_scenes(root, scene_filter)
            with patch.object(drift_dataloader, 'tqdm', side_effect=lambda items, **kwargs: items) as progress:
                actual = drift_dataloader.filter_scenes(root, scene_filter, show_progress=False)
            self.assertEqual(actual, expected)
            self.assertTrue(progress.call_args.kwargs['disable'])


if __name__ == '__main__':
    unittest.main()
