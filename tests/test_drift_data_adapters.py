import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from omegaconf import OmegaConf
from navsim.common import dataclasses as baseline
from navsim.common import dataloader as baseline_loader
from navsim.agents.drift import drift_dataloader
from navsim.agents.drift.drift_dataclasses import Scene, SensorConfig
from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent
from navsim.planning.script import run_training, run_dataset_caching


class DataAdapterTests(unittest.TestCase):
    def test_sensor_requests_preserve_baseline_and_drift_inputs(self):
        configs = [SensorConfig.build_front_sensors([3]), TransfuserAgent.get_sensor_config(None)]
        expected = [
            {'cam_f0', 'cam_l0', 'cam_r0', 'lidar_pc'},
            {'cam_f0', 'cam_l0', 'cam_l1', 'cam_l2', 'cam_r0', 'cam_r1', 'cam_r2', 'cam_b0', 'lidar_pc'},
        ]
        for config, sensors in zip(configs, expected):
            self.assertIsInstance(config, baseline.SensorConfig)
            self.assertEqual(config.get_sensors_at_iteration(2), [])
            self.assertEqual(set(config.get_sensors_at_iteration(3)), sensors)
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
                expected = baseline_loader.filter_scenes(root, scene_filter)
            with patch.object(drift_dataloader, 'tqdm', side_effect=lambda items, **kwargs: items) as progress:
                actual = drift_dataloader.filter_scenes(root, scene_filter, show_progress=False)
            self.assertEqual(actual, expected)
            self.assertTrue(progress.call_args.kwargs['disable'])

    def test_shared_training_and_caching_select_agent_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ('train','val'):
                frames=[dict(token=name+str(i),roadblock_ids=['road'],log_name=name) for i in range(3)]
                (root/(name+'.pkl')).write_bytes(pickle.dumps(frames))
            cfg=OmegaConf.create(dict(navsim_log_path=directory,sensor_blobs_path=directory,
                train_logs=['train'],val_logs=['val'],cache_path=None,force_cache_computation=False,
                agent={},train_test_split={'scene_filter':{
                    '_target_':'navsim.common.dataclasses.SceneFilter',
                    'num_history_frames':2,'num_future_frames':1,'frame_interval':1,'has_route':True}}))
            for loader_class in (baseline_loader.SceneLoader,drift_dataloader.SceneLoader):
                agent=SimpleNamespace(get_sensor_config=baseline.SensorConfig.build_no_sensors,
                                      get_feature_builders=lambda:[],get_target_builders=lambda:[])
                if loader_class is drift_dataloader.SceneLoader:
                    agent.scene_loader_class=loader_class
                with self.subTest(loader=loader_class):
                    train,val=run_training.build_datasets(cfg,agent)
                    for dataset,name in ((train,'train'),(val,'val')):
                        self.assertIsInstance(dataset._scene_loader,loader_class)
                        self.assertEqual(dataset._scene_loader.tokens,[name+'1'])
                    # Exercise the same worker used by run_dataset_caching.
                    instantiate=run_dataset_caching.instantiate
                    with patch.object(run_dataset_caching,'instantiate',side_effect=lambda node:
                                      agent if node is cfg.agent else instantiate(node)), \
                         patch.object(run_dataset_caching,'Dataset') as dataset:
                        run_dataset_caching.cache_features([dict(cfg=cfg,log_file='train',tokens=['train1'])])
                    loader=dataset.call_args.kwargs['scene_loader']
                    self.assertIsInstance(loader,loader_class)
                    scene_type=Scene if loader_class is drift_dataloader.SceneLoader else baseline.Scene
                    with patch.object(scene_type,'from_scene_dict_list',return_value=Mock()) as factory:
                        loader.get_scene_from_token('train1')
                    self.assertEqual(factory.call_args.args[1],root)


if __name__ == '__main__':
    unittest.main()
