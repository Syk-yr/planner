"""Small CPU regressions: unified caching/resume without maps or sensor files.

python -m unittest discover -s tests -p test_drift_unified_cache.py -v
"""
import gzip
import lzma
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from navsim.agents.drift.drift_config import DriftConfig
from navsim.agents.common.pdm_refined_target import PDMRefinedTargetBuilder, CACHE_SCHEMA_VERSION, QUALITY_PROTOCOL
from navsim.planning.script import run_drift_caching as pipeline
from navsim.planning.training.dataset import CacheOnlyDataset
from navsim.planning.metric_caching import metric_cache_processor as metric_module
from navsim.agents.drift.drift_dataloader import MetricCacheLoader
from nuplan.planning.training.experiments.cache_metadata_entry import CacheMetadataEntry, save_cache_metadata


class UnifiedCacheTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'logs').mkdir()
        (self.root / 'logs/log.pkl').write_bytes(b'test log identity')
        self.cfg = OmegaConf.create({
            'agent': {'config': {'_target_': 'navsim.agents.drift.drift_config.DriftConfig',
                                 'image_pretrained': False, 'refined_supervision': 'multimodal',
                                 'pdm_refined_cache_path': str(self.root / 'refined')}},
            'metric_cache_path': str(self.root / 'metric'), 'cache_path': str(self.root / 'train'),
            'refined_cache_path': str(self.root / 'refined'), 'sensor_blobs_path': str(self.root / 'sensors'),
            'navsim_log_path': str(self.root / 'logs'),
            'force_cache_computation': False, 'force_feature_computation': False,
            'refiner': {'max_gt_deviation': 2.0},
            'train_test_split': {'scene_filter': {
                '_target_': 'navsim.common.dataclasses.SceneFilter', 'num_history_frames': 4,
                'num_future_frames': 10, 'frame_interval': 1, 'has_route': True,
            }},
        })
        self.config = instantiate(self.cfg.agent.config)
        self.payload = {
            'schema_version': CACHE_SCHEMA_VERSION, 'quality_protocol': QUALITY_PROTOCOL, 'coordinate_frame': 'ego_rear_axle', 'interval_length': .5,
            'refined_trajectory': np.zeros((8, 3), dtype=np.float32), 'refined_valid': True,
            'refined_trajectories': np.zeros((1, 8, 3), dtype=np.float32), 'refined_scores': np.ones(1),
            'dense_interval_length': .1,
            'refined_trajectory_dense': np.zeros((40, 3), dtype=np.float32),
            'refined_trajectories_dense': np.zeros((1, 40, 3), dtype=np.float32),
        }
        self.refiner = Mock(output_sampling=self.config.trajectory_sampling)
        self.refiner.refine.return_value.to_dict.return_value = self.payload
        self.feature = Mock()
        self.feature.get_unique_name.return_value = 'drift_features'
        self.feature.compute_features.return_value = {'camera_feature': torch.zeros(3, 2, 2)}
        self.gt = Mock()
        self.gt.get_unique_name.return_value = 'drift_gt'
        self.gt.compute_targets.return_value = {'trajectory': torch.zeros(8, 3)}
        self.scene = Mock()
        self.loader = Mock(tokens=['token'], scene_frames_dicts={'token': [{'log_name': 'log'}]})
        self.loader.get_scene_from_token.return_value = self.scene
        self.metric_path = self.root / 'metric/log/unknown/token/metric_cache.pkl'

        def compute_metric(_):
            if not self.metric_path.exists():
                self.metric_path.parent.mkdir(parents=True)
                self.metric_path.write_bytes(b'metric')
            return Mock()

        self.processor = Mock()
        self.processor.load_or_compute_metric_cache.side_effect = compute_metric
        for patcher in (
            patch.dict(os.environ, NUPLAN_MAPS_ROOT='unused'),
            patch.object(pipeline, 'instantiate', side_effect=lambda node: self.refiner if node is self.cfg.refiner else instantiate(node)),
            patch.object(pipeline, 'DriftFeatureBuilder', return_value=self.feature),
            patch.object(pipeline, 'DriftTargetBuilder', return_value=self.gt),
            patch.object(pipeline, 'MetricCacheProcessor', return_value=self.processor),
            patch.object(pipeline, 'SceneLoader', return_value=self.loader),
            patch.object(pipeline, 'NavSimScenario', return_value=Mock()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_cache(self):
        return pipeline.cache_logs([{'cfg': self.cfg, 'log_file': 'log'}])[0]

    def test_output_is_training_compatible_and_resume_skips_computation(self):
        self.assertEqual(self.run_cache()['written'], 1)
        self.assertFalse((self.root / 'refined').exists())
        dataset = CacheOnlyDataset(str(self.root / 'train'), [self.feature],
                                   [self.gt, PDMRefinedTargetBuilder(self.config)])
        _, targets = dataset[0]
        self.assertEqual(int(targets['refined_trajectories_valid'].sum()), 1)
        self.assertEqual(tuple(targets['refined_trajectories_drift'].shape), (8, 40, 3))
        self.assertEqual(self.run_cache()['skipped'], 1)
        self.loader.get_scene_from_token.assert_called_once()
        self.refiner.refine.assert_called_once()
        self.feature.compute_features.assert_called_once()

    def test_refiner_change_refreshes_only_labels_and_failed_write_can_resume(self):
        self.run_cache()
        self.cfg.refiner.max_gt_deviation = 1.0
        self.assertEqual(self.run_cache()['written'], 1)

        self.feature.compute_features.assert_called_once()
        self.gt.compute_targets.assert_called_once()
        self.assertEqual(self.refiner.refine.call_count, 2)
        self.cfg.refiner.max_gt_deviation = .5
        self.refiner.refine.side_effect = RuntimeError('interrupted refinement')
        self.assertEqual(self.run_cache()['failures'], 1)
        incomplete = pipeline.read_manifest(self.root / 'train/log/token' / pipeline.MANIFEST)
        self.assertNotIn('refiner', incomplete)
        self.refiner.refine.side_effect = None
        self.assertEqual(self.run_cache()['written'], 1)

    def test_decoder_and_loss_changes_do_not_rebuild_data(self):
        self.run_cache()
        self.cfg.agent.config.is_seg_decoder = False
        self.cfg.agent.config.planning_hybrid_loss = .02
        self.cfg.agent.config.use_bridge_prior = False
        self.assertEqual(self.run_cache()['skipped'], 1)
        self.feature.compute_features.assert_called_once()
        self.gt.compute_targets.assert_called_once()
        self.refiner.refine.assert_called_once()

    def test_v2_target_does_not_satisfy_v3_training_or_resume(self):
        self.run_cache()
        builder = PDMRefinedTargetBuilder(self.config)
        path = self.root / 'train/log/token' / (builder.get_unique_name() + '.gz')
        path.rename(path.with_name(path.name.replace('_v3_', '_v2_')))
        dataset = CacheOnlyDataset(str(self.root/'train'), [self.feature], [self.gt, builder])
        self.assertEqual(len(dataset), 0)
        self.assertEqual(self.run_cache()['written'], 1)
        self.feature.compute_features.assert_called_once()
        self.assertEqual(self.refiner.refine.call_count, 2)

    def test_old_default_manifest_is_upgraded_without_recomputation(self):
        self.run_cache()
        path = self.root / 'train/log/token' / pipeline.MANIFEST
        manifest = pipeline.read_manifest(path)
        old_config = OmegaConf.to_container(self.cfg.agent.config, resolve=True)
        for key in ('pdm_refined_cache_path','refined_supervision','refined_mix_prob','image_pretrained'):
            old_config.pop(key,None)
        old_config['is_seg_decoder'] = False
        manifest['builders'] = pipeline.fingerprint({
            'version':1,'builder_config':old_config,
            'sensors':str((self.root/'sensors').resolve()),'maps':'unused',
            'map_version':os.environ.get('NUPLAN_MAP_VERSION','nuplan-maps-v1.0'),
            'history':4,'future':10,'log':pipeline.source_identity(self.root/'logs/log.pkl')})
        pipeline.write_atomic(path,manifest,json_file=True)
        self.cfg.agent.config.is_seg_decoder = True
        self.cfg.agent.config.train_epochs = 10
        self.assertEqual(self.run_cache()['skipped'],1)
        self.feature.compute_features.assert_called_once()
        self.refiner.refine.assert_called_once()
        self.assertNotEqual(pipeline.read_manifest(path)['builders'], manifest['builders'])

    def test_failed_feature_configuration_change_is_not_reused_as_legacy(self):
        self.run_cache()
        self.cfg.agent.config.route_num = 12
        self.feature.compute_features.side_effect = RuntimeError('interrupted feature rebuild')
        self.assertEqual(self.run_cache()['failures'], 1)
        self.feature.compute_features.side_effect = None
        self.assertEqual(self.run_cache()['written'], 1)
        self.assertEqual(self.feature.compute_features.call_count, 3)

    def test_existing_refinement_is_reused_and_converted_identically(self):
        self.processor.load_or_compute_metric_cache(None)
        payload = dict(self.payload, metric_source=tuple(pipeline.source_identity(self.metric_path)),
                       refiner_config=OmegaConf.to_container(self.cfg.refiner))
        source = self.root / 'refined/log/token/pdm_refined_target.gz'
        source.parent.mkdir(parents=True)
        with gzip.open(source, 'wb') as file:
            pickle.dump(payload, file)
        self.processor.reset_mock()
        self.assertEqual(self.run_cache()['written'], 1)
        self.processor.load_or_compute_metric_cache.assert_not_called()
        self.refiner.refine.assert_not_called()
        builder = PDMRefinedTargetBuilder(self.config)
        scene = SimpleNamespace(scene_metadata=SimpleNamespace(log_name='log', initial_token='token'))
        disk = builder.compute_targets(scene)
        memory = builder.targets_from_payload(payload)
        for key in disk:
            torch.testing.assert_close(disk[key], memory[key], rtol=0, atol=0)

    def test_subset_run_preserves_existing_metric_index(self):
        old = self.root / 'metric/old_log/unknown/old_token/metric_cache.pkl'
        save_cache_metadata([CacheMetadataEntry(old)], self.root / 'metric', 0)
        result = dict(written=1, skipped=0, failures=0, positives=1,
                      metadata=[CacheMetadataEntry(self.metric_path)])
        with patch.object(pipeline, 'build_logger'), patch.object(pipeline, 'build_worker'), \
                patch.object(pipeline, 'run_cache_tasks', return_value=[result]):
            pipeline.main.__wrapped__(self.cfg)
        self.assertEqual(set(MetricCacheLoader(self.root / 'metric').tokens), {'old_token', 'token'})

    def test_metric_object_reuse_and_corrupt_file_rebuild(self):
        processor = object.__new__(metric_module.MetricCacheProcessor)
        processor._cache_path = self.root / 'metric'
        processor._force_feature_computation = False
        processor._get_planner_inputs = Mock(return_value=(Mock(), Mock()))
        processor._interpolate_gt_observation = Mock()
        processor._pdm_closed = Mock()
        processor._pdm_closed._route_lane_dict = {}
        scenario = SimpleNamespace(log_name='log', scenario_type='unknown', token='token', initial_ego_state=None)
        self.metric_path.parent.mkdir(parents=True)
        with lzma.open(self.metric_path, 'wb') as file:
            pickle.dump({'cached': True}, file)
        self.assertEqual(processor.load_or_compute_metric_cache(scenario), {'cached': True})
        processor._get_planner_inputs.assert_not_called()
        self.metric_path.write_bytes(b'interrupted metric write')
        fresh = Mock()
        with patch.object(metric_module, 'MetricCache', return_value=fresh):
            self.assertIs(processor.load_or_compute_metric_cache(scenario), fresh)
        processor._get_planner_inputs.assert_called_once()
        fresh.dump.assert_called_once()


if __name__ == '__main__':
    unittest.main()
