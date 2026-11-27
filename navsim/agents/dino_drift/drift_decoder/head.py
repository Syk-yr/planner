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

    def forward(self, scene, ego, features, *, compute_overlap=False):
        cfg = self.config
        prior = self.prior(len(scene))
        condition = self.context(prior, scene, features)
        memory = self.scene_projection(scene)
        status = self.ego_projection(ego)
        z = normalize_xy(prior)
        overlap_loss = prior.new_zeros(())
        if cfg.is_seg_decoder:
            segments = segmentize_full_modes(z, self.starts, cfg.action_len)
            residuals, modes = self.generator.forward_modes(segments, memory, status, condition, return_features=True)
            delta = assemble_segments(residuals, 8, cfg.action_len, cfg.action_overlap)
            if compute_overlap and len(self.starts) > 1 and cfg.action_overlap:
                prior_segments = segmentize_full_modes(prior, self.starts, cfg.action_len)
                segment_poses = torch.cat((prior_segments + residuals[..., :2],
                                           math.pi * residuals[..., 2:].float().tanh()), -1)
                left = segment_poses[:, :, :-1, -cfg.action_overlap:]
                right = segment_poses[:, :, 1:, :cfg.action_overlap]
                overlap_loss = pose_difference(left, right).abs().mean()
        else:
            delta, modes = self.generator.forward_modes(z, memory, status, condition, return_features=True)
            delta = delta.reshape(*prior.shape[:-1], 3)
        poses = torch.cat((prior + delta[..., :2], math.pi * delta[..., 2:].float().tanh()), -1)
        if not torch.isfinite(poses).all():
            raise ValueError("Non-finite Drift candidate")
        return poses, modes, overlap_loss
