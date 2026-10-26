"""Drift must remain runnable without adding fields to the baseline agent."""
import unittest
import torch
from navsim.agents.drift.drift_config import DriftConfig
from navsim.agents.drift.drift_agent import DriftAgent
from navsim.agents.drift.drift_backbone import DriftBackbone
from navsim.agents.drift.drift_scheduler import WarmupCosLR
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig


class DriftRecoveryTests(unittest.TestCase):
    def test_drift_owns_required_config_backbone_and_scheduler(self):
        torch.set_num_threads(2)
        config = DriftConfig(image_pretrained=False, refined_supervision='none',
            pdm_refined_cache_path=None, image_architecture='resnet18', lidar_architecture='resnet18',
            hidden_dim=24, num_heads=4, decoder_depth=1, num_modes=4)
        before = dict(vars(TransfuserConfig))
        agent = DriftAgent(config, lr=5e-4)
        self.assertIs(type(agent._model._backbone), DriftBackbone)
        scheduler = agent.get_optimizers()['lr_scheduler']
        self.assertIs(type(scheduler), WarmupCosLR)
        self.assertEqual(dict(vars(TransfuserConfig)), before)
        self.assertEqual(agent._model._backbone.config.image_pretrained, False)
        # Module relocation keeps checkpoint keys, with no extra model wrapper.
        self.assertIn('_model._backbone.image_encoder.conv1.weight', agent.state_dict())


if __name__ == '__main__':
    unittest.main()
