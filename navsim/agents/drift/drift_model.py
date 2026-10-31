"""DD sensor/perception pipeline with a native eight-pose Drift head."""
import torch
from torch import nn
from torch.nn import functional as F
from navsim.agents.drift.drift_scene import DriftSceneEncoder
from navsim.agents.drift.drift_modules.drift_head import ModeDecoder23, SegModeDecoder23
from navsim.agents.diffusiondrive.transfuser_model_v2 import AgentHead
from navsim.agents.diffusiondrive.modules.blocks import linear_relu_ln
from navsim.agents.diffusiondrive.transfuser_loss import transfuser_loss


class DriftModel(DriftSceneEncoder):
    def __init__(self, config):
        super().__init__(config)
        if config.use_perception_supervision:
            self._bev_semantic_head = nn.Sequential(
                nn.Conv2d(
                    config.bev_features_channels,
                    config.bev_features_channels,
                    kernel_size=(3, 3),
                    stride=1,
                    padding=(1, 1),
                    bias=True,
                ),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    config.bev_features_channels,
                    config.num_bev_classes,
                    kernel_size=(1, 1),
                    stride=1,
                    padding=0,
                    bias=True,
                ),
                nn.Upsample(
                    size=(config.lidar_resolution_height // 2, config.lidar_resolution_width),
                    mode="bilinear",
                    align_corners=False,
                ),
            )

        self._build_query_decoder()
        if config.use_perception_supervision:
            self._agent_head = AgentHead(config.num_bounding_boxes, config.tf_d_ffn, config.tf_d_model)
        self.bev_proj = nn.Sequential(*linear_relu_ln(config.tf_d_model, 1, 1,
            config.tf_d_model + config.bev_features_channels))
        self._scene_projection = nn.Linear(config.tf_d_model, config.hidden_dim)
        self._status_projection = nn.Linear(config.tf_d_model, config.hidden_dim)
        self._head = (SegModeDecoder23 if config.is_seg_decoder else ModeDecoder23)(config)

    def forward(self, features, targets=None):
        required = ('trajectory', 'agent_states', 'agent_labels', 'bev_semantic_map') if self._config.use_perception_supervision else ('trajectory',)
        if self.training and (targets is None or any(key not in targets for key in required)):
            raise ValueError(f'Native Drift requires transfuser_target labels: {required}')
        upscale, shape, keyval, status = self._encode_sensor_features(features)
        coarse = keyval[:, :-1].transpose(1, 2).reshape(len(keyval), -1, *shape)
        coarse = F.interpolate(coarse, size=upscale.shape[-2:], mode='bilinear', align_corners=False)
        bev = torch.cat((coarse, upscale), dim=1)
        bev = self.bev_proj(bev.flatten(-2).transpose(1, 2)).transpose(1, 2).reshape(len(keyval), -1, *upscale.shape[-2:])
        queries = self._encode_queries(keyval)
        output = {}
        if self._config.use_perception_supervision:
            output['bev_semantic_map'] = self._bev_semantic_head(upscale)
            output.update(self._agent_head(queries[:, 1:]))
        output.update(self._head(self._scene_projection(queries), self._status_projection(status), bev,
                                 targets=targets if self.training else None))
        if self.training and self._config.use_perception_supervision:
            # Use DD's exact detection/Hungarian and semantic losses. Its
            # trajectory term is already computed by Drift and must not repeat.
            perception = transfuser_loss(targets, {**output, 'trajectory_loss': output['loss'].new_zeros(())}, self._config)
            output['loss'] = output['loss'] + perception['loss']
            for key in ('agent_class_loss', 'agent_box_loss', 'bev_semantic_loss'):
                output[key] = perception[key].detach()
            if not torch.isfinite(output['loss']):
                raise ValueError('Non-finite native Drift loss')
        return output
