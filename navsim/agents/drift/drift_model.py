"""DiffusionDrive scene encoder, Drift generator and learned mode selection."""
import torch
from torch import nn
from navsim.agents.drift.drift_scene import DriftSceneEncoder
from navsim.agents.drift.drift_loss import trajectory_to_drift_features, ego_planning_hybrid_loss
from navsim.agents.drift.drift_modules.drift_head import ModeDecoder23, SegModeDecoder23


class DriftModel(DriftSceneEncoder):
    def __init__(self, config):
        super().__init__(config)
        self._build_query_decoder()
        self._scene_projection = nn.Linear(config.tf_d_model, config.hidden_dim)
        self._head = (SegModeDecoder23 if config.is_seg_decoder else ModeDecoder23)(config)

    def forward(self, features, targets=None):
        _, _, keyval, _ = self._encode_sensor_features(features)
        scene = self._scene_projection(self._encode_queries(keyval))
        gt = positives = valid = None
        if self.training:
            if targets is None:
                raise ValueError('Training requires GT targets')
            head = self._head
            gt = trajectory_to_drift_features(targets['trajectory_drift'], head.state_mean, head.state_std)
            hybrid_targets = targets['trajectory_drift'][:, None]
            if self._config.use_refine and self._config.refined_supervision == 'multimodal':
                refined = targets['refined_trajectories_drift']
                mask = targets['refined_trajectories_valid'].bool()
                if refined.shape != (gt.shape[0], mask.shape[1], gt.shape[1], 3):
                    raise ValueError('Refined trajectories and masks have incompatible shapes')
                if not torch.isfinite(refined[mask]).all():
                    raise ValueError('Non-finite valid refined supervision; regenerate the cache')
                refined = refined.masked_fill(~mask[..., None, None], 0.)
                hybrid_targets = torch.cat([hybrid_targets, refined], dim=1)
                norm = trajectory_to_drift_features(refined, head.state_mean, head.state_std)
                positives = torch.cat([gt[:, None], norm], dim=1)
                valid = torch.cat([torch.ones((gt.shape[0], 1), device=gt.device, dtype=torch.bool), mask], dim=1)
        out = self._head(scene, features['route_lanes'], gt, positives, valid,
                         target_poses=targets.get('trajectory') if self.training else None)
        if self.training:
            pred_all = out.pop('prediction_for_hybrid')
            matched_idx = out.pop('matched_positive_idx')
            matched_poses = hybrid_targets.gather(
                1, matched_idx[..., None, None].expand(-1, -1, pred_all.shape[-2], 3))
            hybrid = ego_planning_hybrid_loss(
                pred_all, matched_poses, self._head.state_mean, self._head.state_std,
                gt_idx=out['matched_gt_idx'], gt_weight=self._config.planning_hybrid_gt_weight)
            out['ego_planning_loss'] = out['loss'].detach()
            out['ego_planning_hybrid_loss'] = hybrid.detach()
            out['loss_hybrid'] = self._config.planning_hybrid_loss * hybrid.detach()
            out['loss'] = out['loss'] + self._config.planning_hybrid_loss * hybrid
            if not torch.isfinite(out['loss']):
                raise ValueError('Non-finite Drift loss')
        return out
