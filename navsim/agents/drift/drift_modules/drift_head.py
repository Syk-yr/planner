"""Native 2 Hz Drift generation with DD scene interaction and pose regression."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from typing import Dict, Union, List
from navsim.agents.drift.drift_loss import drift_features_to_trajectory, matched_trajectory_loss
from navsim.agents.drift.drift_selection import TrajectorySelectionHead, trajectory_selection_loss
from navsim.agents.diffusiondrive.modules.blocks import GridSampleCrossBEVAttention
from navsim.agents.drift.drift_modules.drift_blocks import segment_starts, segmentize_full_modes, assemble_segments, xycs_to_xyh
from navsim.agents.drift.drift_modules.drift_transformer import DriftTransformer, DriftTransformerSegMode
from navsim.agents.drift.drift_features import BoundingBox2DIndex

class AgentHead(nn.Module):
    """Bounding box prediction head."""

    def __init__(
        self,
        num_agents: int,
        d_ffn: int,
        d_model: int,
    ):
        """
        Initializes prediction head.
        :param num_agents: maximum number of agents to predict
        :param d_ffn: dimensionality of feed-forward network
        :param d_model: input dimensionality
        """
        super(AgentHead, self).__init__()

        self._num_objects = num_agents
        self._d_model = d_model
        self._d_ffn = d_ffn

        self._mlp_states = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, BoundingBox2DIndex.size()),
        )

        self._mlp_label = nn.Sequential(
            nn.Linear(self._d_model, 1),
        )

    def forward(self, agent_queries) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        agent_states = self._mlp_states(agent_queries)
        agent_states[..., BoundingBox2DIndex.POINT] = agent_states[..., BoundingBox2DIndex.POINT].tanh() * 32
        agent_states[..., BoundingBox2DIndex.HEADING] = agent_states[..., BoundingBox2DIndex.HEADING].tanh() * np.pi

        agent_labels = self._mlp_label(agent_queries).squeeze(dim=-1)

        return {"agent_states": agent_states, "agent_labels": agent_labels}

class DriftDecoderBase(nn.Module):
    def __init__(self, config):
        super().__init__()
        self._config = config
        self._future_len, self._num_modes = config.future_len, config.num_modes
        self.full_num_modes = config.num_modes
        self.rec_weight, self.drift_weight = config.rec_weight, config.drift_weight
        self.use_refine, self.use_drift_obj = config.use_refine, config.use_drift_obj
        self.temperatures, self.consistency_weight = config.temperatures, config.consistency_weight
        self.selection_weight = config.trajectory_weight * config.trajectory_cls_weight
        self.selection_head = TrajectorySelectionHead(config.hidden_dim)
        payload = torch.load(config.anchor_path, map_location='cpu', weights_only=True)
        if not isinstance(payload, dict):
            payload = {'anchors': payload}
        anchors = payload['anchors'].float()
        if anchors.ndim != 3 or anchors.shape[0] < config.num_modes or anchors.shape[1] < 40 or anchors.shape[2] != 4:
            raise ValueError('Expected the existing 10 Hz increment anchor asset [M,>=40,4]')
        for name in ('state_mean', 'state_std'):
            expected = torch.tensor(getattr(config, name), dtype=torch.float32)
            if name in payload and not torch.allclose(torch.as_tensor(payload[name]).float(), expected):
                raise ValueError(f'Anchor {name} differs from configuration')
            self.register_buffer(name, expected)
        self.register_buffer('mode_bank', anchors[:config.num_modes, :40].contiguous())
        std = payload.get('anchor_std', torch.full_like(anchors, config.noise_std))
        std = torch.as_tensor(std).float()[:config.num_modes, :40]
        if std.shape != self.mode_bank.shape or not torch.isfinite(std).all() or (std < 0).any() or not torch.isfinite(self.mode_bank).all():
            raise ValueError('Invalid anchor or increment noise statistics')
        self.register_buffer('mode_bank_std', std.clamp_min(1e-6).contiguous())
        self.register_buffer('representation_version', torch.tensor(2))
        self.register_buffer('output_indices', torch.arange(4, 40, 5), persistent=False)
        self.register_buffer('eval_noise', torch.randn(1, config.num_modes, 3, 3,
            generator=torch.Generator().manual_seed(0)), persistent=False)
        self.bev_query = nn.Linear(config.future_len * 2, config.tf_d_model)
        # Reuse DD's sampler at its native width (its value projection is 256).
        self.cross_bev_attention = GridSampleCrossBEVAttention(config.tf_d_model, config.tf_num_head,
            in_bev_dims=config.tf_d_model, num_points=config.future_len, config=config)
        self.bev_projection = nn.Linear(config.tf_d_model, config.hidden_dim)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        for name in ('mode_bank', 'mode_bank_std', 'state_mean', 'state_std', 'representation_version'):
            value = state_dict.get(prefix + name)
            expected = getattr(self, name)
            if value is not None and (value.shape != expected.shape or not torch.equal(value.cpu().float(), expected.cpu().float())):
                error_msgs.append(f'{prefix}{name} differs from the configured anchor/representation')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def _anchor_poses(self, increments):
        full = drift_features_to_trajectory(increments, self.state_mean, self.state_std)
        return xycs_to_xyh(full).index_select(-2, self.output_indices)

    @staticmethod
    def _normalize_xy(xy):
        # DD's position normalization; never use the old increment scale here.
        return torch.stack(((xy[..., 0] + 1.2) * 2 / 56.9 - 1,
                            (xy[..., 1] + 20) * 2 / 46 - 1), dim=-1)

    def _spatial_features(self, xy, bev_feature):
        query = self.bev_query(self._normalize_xy(xy).flatten(-2))
        return self.bev_projection(self.cross_bev_attention(query, xy, bev_feature, bev_feature.shape[-2:]))

    def _sample_anchor_gaussian_prior(self, mode_all: torch.Tensor) -> torch.Tensor:
        """Anchor-Gaussian-2 prior (hybrid low-frequency noise), as in Drift."""
        B = mode_all.shape[0]
        sigma_all = self.mode_bank_std[None].expand(B, -1, -1, -1).to(device=mode_all.device, dtype=mode_all.dtype)

        _, M, T, _ = mode_all.shape
        calc_dtype = torch.float32 if mode_all.dtype in (torch.float16, torch.bfloat16) else mode_all.dtype
        anchor_xy = mode_all[..., :2].to(calc_dtype)
        sigma_xy = sigma_all[..., :2].to(calc_dtype).clamp_min(0.0)

        K = min(3, T)
        t = torch.arange(T, device=mode_all.device, dtype=calc_dtype)
        k = torch.arange(K, device=mode_all.device, dtype=calc_dtype)
        basis = torch.cos(torch.pi * k[:, None] * (t[None, :] + 0.5) / T)
        basis = basis / basis.square().sum(dim=0, keepdim=True).sqrt().clamp_min(1e-6)

        # One multiplicative field shared by x/y, two additive fields (one per axis).
        eps = (torch.randn(B, M, 3, K, device=mode_all.device, dtype=calc_dtype) if self.training
               else self.eval_noise.to(device=mode_all.device, dtype=calc_dtype).expand(B, -1, -1, -1))
        z = torch.einsum("bmdk,kt->bmtd", eps, basis)
        z_mul, z_add = z[..., 0], z[..., 1:3]

        # Keep the multiplicative variance <= sigma_xy^2 on both axes.
        anchor_power = anchor_xy.square().sum(dim=-1)
        target_power = sigma_xy.square().sum(dim=-1)
        q_energy = (target_power / anchor_power.clamp_min(1e-8)).sqrt()
        axis_limit = torch.where(
            anchor_xy.abs() > 1e-6,
            sigma_xy / anchor_xy.abs().clamp_min(1e-6),
            torch.full_like(sigma_xy, float("inf")),
        )
        q = torch.minimum(q_energy, axis_limit.min(dim=-1).values).clamp(0.0, 0.25)
        mul_std_xy = q[..., None] * anchor_xy
        add_std_xy = (sigma_xy.square() - mul_std_xy.square()).clamp_min(0.0).sqrt()

        scale = (1.0 + q * z_mul).clamp(0.25, 1.75)
        delta_xy = anchor_xy * (scale[..., None] - 1.0) + add_std_xy * z_add
        prior_all = mode_all.clone()
        prior_all[..., :2] = (anchor_xy + delta_xy).to(mode_all.dtype)

        prior_all = torch.cat([prior_all[..., :2], F.normalize(prior_all[..., 2:4], dim=-1, eps=1e-6)], dim=-1)
        return prior_all

    def _drift_positive_bank(
        self,
        gt_poses: torch.Tensor,
        refined_poses: torch.Tensor = None,
        refined_valid_mask: torch.Tensor = None,
    ):
        B, T, D = gt_poses.shape
        if not bool(getattr(self, "use_refine", False)):
            return gt_poses[:, None], None, {}
        if refined_poses is None or refined_valid_mask is None:
            return gt_poses[:, None], None, {}
        if refined_poses.ndim != 4 or refined_poses.shape[0] != B or refined_poses.shape[2:] != (T, D):
            raise ValueError(
                f"refined_trajectories must be [B,R,{T},{D}], "
                f"got {tuple(refined_poses.shape)}"
            )
        R = refined_poses.shape[1]
        if refined_valid_mask.shape != (B, R):
            raise ValueError(f"refined_valid_mask must be [B,R]={B,R}, got {tuple(refined_valid_mask.shape)}")
        if R == 0:
            return gt_poses[:, None], None, {}

        refined_poses = refined_poses.to(device=gt_poses.device, dtype=gt_poses.dtype).detach()
        valid = refined_valid_mask.to(device=gt_poses.device, dtype=torch.bool)
        if not torch.isfinite(refined_poses[valid]).all():
            raise ValueError('Non-finite valid refined supervision')
        # Even a completely invalid slot must never contaminate the transport
        # field through NaNs: replace it by GT, but give it ZERO weight.
        refined_poses = torch.where(valid[:, :, None, None], refined_poses, gt_poses[:, None])
        n_valid = valid.sum(dim=1)

        if not bool(valid.any().item()):
            return gt_poses[:, None], None, {
                "refine_valid_count": n_valid.float().mean().detach(),
                "refine_active_fraction": valid.any(dim=1).float().mean().detach(),
            }

        gt_majority_mass = 0.6
        has_refined = n_valid > 0
        gt_mass = torch.where(
            has_refined,
            torch.full_like(n_valid, gt_majority_mass, dtype=gt_poses.dtype),
            torch.ones_like(n_valid, dtype=gt_poses.dtype),
        )
        refine_mass_per_slot = (
            (1.0 - gt_majority_mass) / n_valid.clamp_min(1).to(gt_poses.dtype)
        )[:, None] * valid.to(gt_poses.dtype)
        weights = torch.cat([gt_mass[:, None], refine_mass_per_slot], dim=1)
        positives = torch.cat([gt_poses[:, None], refined_poses], dim=1)
        stats = {
            "refine_valid_count": n_valid.float().mean().detach(),
            "refine_active_fraction": valid.any(dim=1).float().mean().detach(),
            "refine_gt_mass": gt_mass.mean().detach(),
            "refine_total_mass": refine_mass_per_slot.sum(dim=1).mean().detach(),
        }
        return positives, weights, stats

    def _segment_consistency_matrix(self, pred_segments: torch.Tensor) -> torch.Tensor:
        """Overlap consistency between adjacent segments, ``[B, G]``."""
        squeeze_g = False
        if pred_segments.dim() == 4:
            pred_segments = pred_segments[:, None]
            squeeze_g = True

        B, G, P, L, D = pred_segments.shape
        losses = []
        for i in range(P - 1):
            s0 = self.segment_starts[i]
            s1 = self.segment_starts[i + 1]
            overlap = s0 + self.action_len - s1
            if overlap <= 0:
                continue
            left = pred_segments[:, :, i, -overlap:, :]
            right = pred_segments[:, :, i + 1, :overlap, :]
            losses.append((left - right).abs().mean(dim=(-1, -2)))

        out = pred_segments.new_zeros(B, G) if not losses else torch.stack(losses, dim=0).mean(dim=0)
        return out[:, 0] if squeeze_g else out

    def forward(self, scene_tokens, status_encoding, bev_feature, targets=None):
        batch = scene_tokens.shape[0]
        modes = self.mode_bank[None].expand(batch, -1, -1, -1)
        # Sample in the original increment prior, then integrate and sample.
        # This preserves temporal covariance and mode identity, without any GT.
        prior_xy = self._anchor_poses(self._sample_anchor_gaussian_prior(modes))[..., :2]
        context = self._spatial_features(prior_xy, bev_feature)
        delta, mode_features, segments = self._generate(prior_xy, scene_tokens, status_encoding, context)
        poses = torch.cat((prior_xy + delta[..., :2], math.pi * delta[..., 2:3].tanh()), dim=-1)
        # The selector reads the generated candidate's actual spatial context.
        logits = self.selection_head(mode_features + self._spatial_features(poses[..., :2], bev_feature))
        if not torch.isfinite(poses).all() or not torch.isfinite(logits).all():
            raise ValueError('Non-finite native Drift output')
        chosen = logits.argmax(1)
        outputs = {'trajectory_candidates': poses, 'prediction_all': poses, 'mode_logits': logits,
                   'trajectory': poses[torch.arange(batch, device=poses.device), chosen]}
        if not self.training:
            return outputs
        if targets is None or targets['trajectory'].shape != (batch, 8, 3):
            raise ValueError('Training requires original NAVSIM trajectory [B,8,3]')
        gt = targets['trajectory'].float()
        refined = valid = None
        if self.use_refine and self._config.refined_supervision == 'multimodal':
            refined, valid = targets['refined_trajectories'], targets['refined_trajectories_valid']
        positives, weights, stats = self._drift_positive_bank(gt, refined, valid)
        if weights is None:
            weights = positives.new_ones(positives.shape[:2])
        cls, label = trajectory_selection_loss(logits, self._anchor_poses(modes)[..., :2], gt)
        with torch.autocast(device_type=poses.device.type, enabled=False):
            rec, drift, info, _ = matched_trajectory_loss(poses, positives, weights, gt_idx=label,
                rec_weight=self.rec_weight, drift_weight=self.drift_weight if self.use_drift_obj else 0.,
                temperatures=self.temperatures)
            consistency = poses.new_zeros(()) if segments is None else self.consistency_weight * self._segment_consistency_matrix(segments.float()).mean()
            weighted_cls = self.selection_weight * cls
            total = rec + drift + consistency + weighted_cls
        with torch.no_grad():
            ade = (poses[..., :2] - gt[:, None, :, :2]).norm(dim=-1).mean(-1)
            label_ade = ade.gather(1, label[:, None]).mean()
            stats.update(selection_label_accuracy=(chosen == label).float().mean(),
                selection_label_oracle_agreement=(label == ade.argmin(1)).float().mean(),
                selection_label_ade=label_ade, selection_label_oracle_ade_gap=label_ade - ade.min(1).values.mean(),
                selected_ade=ade.gather(1, chosen[:, None]).mean(), oracle_ade=ade.min(1).values.mean(),
                all_mode_ade=ade.mean(), worst_mode_ade=ade.max(1).values.mean())
        outputs.update(loss=total, loss_ego_rec=rec.detach(), loss_drift=drift.detach(),
            loss_consistency=consistency.detach(), loss_selection_cls=weighted_cls.detach(),
            selection_focal_loss=cls.detach(), raw_drift=info['raw'], drift_scale_inputs=info['scale_inputs'],
            matched_gt_idx=label, **stats, **info)
        return outputs


class ModeDecoder23(DriftDecoderBase):
    def __init__(self, config):
        super().__init__(config)
        self.drift_net = self._build_drift_net(config)

    def _build_drift_net(self, config):
        return DriftTransformer(depth=config.decoder_depth, output_dim=3, hidden_dim=config.hidden_dim,
            heads=config.num_heads, dropout=config.decoder_drop_path_rate, future_length=8, latent_dim=2)

    def _generate(self, prior_xy, scene, status, context):
        delta, features = self.drift_net.forward_modes(self._normalize_xy(prior_xy), scene, status, context, return_features=True)
        return delta.reshape(*prior_xy.shape[:-1], 3), features, None


class SegModeDecoder23(ModeDecoder23):
    def __init__(self, config):
        self.action_len, self.action_overlap = config.action_len, config.action_overlap
        self.segment_starts = segment_starts(config.future_len, self.action_len, self.action_overlap)
        super().__init__(config)

    def _build_drift_net(self, config):
        return DriftTransformerSegMode(depth=config.decoder_depth, action_len=self.action_len,
            action_overlap=self.action_overlap, num_segments=len(self.segment_starts), state_dim=2,
            output_state_dim=3, hidden_dim=config.hidden_dim, heads=config.num_heads,
            dropout=config.decoder_drop_path_rate)

    def _generate(self, prior_xy, scene, status, context):
        z = segmentize_full_modes(self._normalize_xy(prior_xy), self.segment_starts, self.action_len)
        delta, features = self.drift_net.forward_modes(z, scene, status, context, return_features=True)
        prior_segments = segmentize_full_modes(prior_xy, self.segment_starts, self.action_len)
        segments = torch.cat((prior_segments + delta[..., :2], math.pi * delta[..., 2:3].tanh()), -1)
        full = assemble_segments(delta, future_len=8, action_len=self.action_len,
            action_overlap=self.action_overlap, method='linear')
        return full.reshape(*prior_xy.shape[:-1], 3), features, segments
