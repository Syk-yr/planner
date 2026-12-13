"""One-step Drift decoding conditioned on four-view scene tokens."""
import math

import torch
from torch import nn

from .blocks import segment_starts, segmentize_full_modes, assemble_segments
from .prior import AnchorPrior
from .loss import pose_difference
from .transformer import DriftTransformer, DriftTransformerSegMode


def normalize_xy(xy):
    return torch.stack(((xy[..., 0] + 1.2) * (2. / 56.9) - 1.,
                        (xy[..., 1] + 20.) * (2. / 46.) - 1.), dim=-1)


def compose_pose_residual(base_poses, residual):
    yaw = base_poses[..., 2:] + math.pi * residual[..., 2:].float().tanh()
    # Within the principal interval wrapping is the identity, including its residual gradient at zero.
    wrapped = torch.where(yaw.abs() <= math.pi, yaw, torch.atan2(yaw.sin(), yaw.cos()))
    return torch.cat((base_poses[..., :2] + residual[..., :2], wrapped), dim=-1)


class PriorSceneCrossAttention(nn.Module):
    def __init__(self, config, legacy=False):
        super().__init__()
        self.query = nn.Linear(16, config.scene_dim) if legacy else nn.Sequential(
            nn.Linear(16, config.scene_dim), nn.GELU(), nn.Linear(config.scene_dim, config.scene_dim))
        self.query_norm = nn.Identity() if legacy else nn.LayerNorm(config.scene_dim)
        self.scene_norm = nn.Identity() if legacy else nn.LayerNorm(config.scene_dim)
        self.attention = nn.MultiheadAttention(config.scene_dim, 4, batch_first=True)
        self.out = nn.Linear(config.scene_dim, config.hidden_dim)
        self.project = config.prior_context_type == "cam_projective_attn"
        self.image_size = config.image_size
        if self.project:
            self.view_query = nn.Linear(8 * 3, config.scene_dim)

    def forward(self, xy, scene, features):
        query = self.query(normalize_xy(xy).flatten(-2))
        scene = self.scene_norm(scene)
        if not self.project:
            return self.out(query + self.attention(self.query_norm(query), scene, scene, need_weights=False)[0])
        batch, modes = xy.shape[:2]
        with torch.autocast(xy.device.type, enabled=False):
            # OpenScene's merged lidar coordinates coincide with ego; the extrinsics include camera height.
            points = torch.cat((xy.float(), torch.zeros_like(xy[..., :1]), torch.ones_like(xy[..., :1])), -1)
            camera = torch.einsum("bvij,bmtj->bvmti", features["lidar2cam"].float(), points)[..., :3]
            pixels = torch.einsum("bvij,bvmtj->bvmti", features["cam_K"].float(), camera)
            uv = pixels[..., :2] / pixels[..., 2:].clamp_min(.1)
            uv = uv / uv.new_tensor(self.image_size)
            visible = (camera[..., 2] > .1) & ((uv >= 0) & (uv < 1)).all(-1)
            projected = torch.cat((torch.where(visible[..., None], 2 * uv - 1, 0.), visible[..., None]), -1)
        view_query = query[:, None] + self.view_query(projected.flatten(-2))
        memory = scene.reshape(batch * 4, -1, scene.shape[-1])
        context = self.attention(self.query_norm(view_query).flatten(0, 1), memory, memory, need_weights=False)[0]
        context = context.reshape(batch, 4, modes, -1)
        seen = visible.any(-1)[..., None]
        pooled = (context * seen).sum(1) / seen.sum(1).clamp_min(1)
        return self.out(query + pooled)


class DinoDriftHead(nn.Module):
    def __init__(self, config, legacy=False):
        super().__init__()
        self.config = config
        self.prior = AnchorPrior(config.num_modes, config.anchor_path)
        if config.architecture_mode == "crzr":
            self.seg_condition_mlp = nn.Sequential(nn.Linear(278, 256), nn.GELU(), nn.Linear(256, config.hidden_dim))
        else:
            self.context = PriorSceneCrossAttention(config, legacy)
        self.scene_projection = nn.Linear(config.scene_dim, config.hidden_dim)
        self.ego_projection = nn.Linear(config.ego_dim * (4 if config.full_history_status else 1), config.hidden_dim)
        args = dict(depth=config.decoder_depth, hidden_dim=config.hidden_dim, heads=config.num_heads)
        self.starts = segment_starts(8, config.action_len, config.action_overlap)
        if config.is_seg_decoder:
            self.generator = DriftTransformerSegMode(**args, action_len=config.action_len,
                action_overlap=config.action_overlap, num_segments=len(self.starts))
        else:
            self.generator = DriftTransformer(**args, output_dim=3)

    def _segment_condition(self, prior, rollout):
        z_2s = rollout["z_2s"].detach()
        z_4s = rollout["z_4s"].detach()
        states = torch.stack((z_2s, (z_2s + z_4s) * .5, z_4s), dim=2)
        scores = rollout["subscore_logits"].detach().float().sigmoid()
        yaw = prior[..., 2:]
        geometry = torch.cat((normalize_xy(prior[..., :2]), yaw.cos(), yaw.sin()), dim=-1)
        segments = segmentize_full_modes(geometry, self.starts, self.config.action_len).flatten(-2)
        scores = scores[:, :, None].expand(-1, -1, len(self.starts), -1)
        return self.seg_condition_mlp(torch.cat((states, scores, segments), dim=-1))

    def _compose(self, prior, residual):
        if self.config.architecture_mode == "crzr":
            return compose_pose_residual(prior, residual)
        return torch.cat((prior + residual[..., :2], math.pi * residual[..., 2:].float().tanh()), dim=-1)

    def forward(self, scene, ego, features, *, compute_overlap=False, prior_poses=None, prior_rollout=None):
        cfg = self.config
        if cfg.architecture_mode == "crzr":
            if prior_poses is None or prior_rollout is None:
                raise ValueError("CRZR decoding requires the same sampled poses and rollout as Pass 1")
            prior = prior_poses
            condition = self._segment_condition(prior, prior_rollout)
        else:
            prior = self.prior(len(scene))
            condition = self.context(prior, scene, features)
        memory = self.scene_projection(scene)
        status = self.ego_projection(ego)
        z = normalize_xy(prior[..., :2])
        overlap_loss = prior.new_zeros(())
        if cfg.is_seg_decoder:
            segments = segmentize_full_modes(z, self.starts, cfg.action_len)
            residuals, modes = self.generator.forward_modes(segments, memory, status, condition, return_features=True)
            delta = assemble_segments(residuals, 8, cfg.action_len, cfg.action_overlap)
            if compute_overlap and len(self.starts) > 1 and cfg.action_overlap:
                prior_segments = segmentize_full_modes(prior, self.starts, cfg.action_len)
                segment_poses = self._compose(prior_segments, residuals)
                left = segment_poses[:, :, :-1, -cfg.action_overlap:]
                right = segment_poses[:, :, 1:, :cfg.action_overlap]
                overlap_loss = pose_difference(left, right).abs().mean()
        else:
            delta, modes = self.generator.forward_modes(z, memory, status, condition, return_features=True)
            delta = delta.reshape(*prior.shape[:-1], 3)
        poses = self._compose(prior, delta)
        if getattr(self.config, "debug_check_finite", False) and not torch.isfinite(poses).all():
            raise ValueError("Non-finite Drift candidate")
        return poses, modes, overlap_loss
