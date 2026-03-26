import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import Mlp

from typing import List, Tuple
import math

from hdp_nuplan.utils.normalizer import ObservationNormalizer, StateNormalizer
from hdp_nuplan.model.module.mixer import MixerBlock
from hdp_nuplan.model.module.dit import DiTBlock, FinalLayer
from hdp_nuplan.model.diffusion_utils.drift import (
    drifting_loss,
    drifting_loss_in_feature_space,
    TrajectoryFeatureEncoder,
)

def build_segment_starts(future_len: int, action_len: int, action_overlap: int) -> List[int]:
    assert action_len > 0
    assert 0 <= action_overlap < action_len

    if future_len <= action_len:
        return [0]

    delta = action_len - action_overlap
    starts = list(range(0, future_len - action_len + 1, delta))

    tail_start = future_len - action_len
    if starts[-1] != tail_start:
        starts.append(tail_start)

    return starts


def segmentize_trajectory(traj: torch.Tensor, action_len: int, action_overlap: int) -> Tuple[torch.Tensor, List[int]]:
    """
    traj: [B, T, D]
    return:
        segments: [B, P, L, D]
        starts:   List[int]
    """
    B, T, D = traj.shape
    starts = build_segment_starts(T, action_len, action_overlap)
    segments = [traj[:, s:s + action_len, :].unsqueeze(1) for s in starts]
    segments = torch.cat(segments, dim=1)
    return segments, starts


def assemble_segments(segments: torch.Tensor, future_len: int, starts: List[int]) -> torch.Tensor:
    """
    segments: [B, P, L, D]
    return:
        full_traj: [B, T, D]
    """
    B, P, L, D = segments.shape
    device = segments.device
    dtype = segments.dtype

    full = torch.zeros(B, future_len, D, device=device, dtype=dtype)
    cnt = torch.zeros(B, future_len, 1, device=device, dtype=dtype)

    for i, s in enumerate(starts):
        full[:, s:s + L, :] += segments[:, i, :, :]
        cnt[:, s:s + L, :] += 1.0

    full = full / cnt.clamp_min(1.0)
    return full


def segment_consistency_loss(pred_segments: torch.Tensor, starts: List[int]) -> torch.Tensor:
    """
    pred_segments: [B, P, L, D]
    对相邻 segment 的 overlap 区域做一致性约束
    """
    B, P, L, D = pred_segments.shape
    losses = []

    for i in range(P - 1):
        s0 = starts[i]
        s1 = starts[i + 1]
        overlap = s0 + L - s1
        if overlap > 0:
            left = pred_segments[:, i, -overlap:, :]
            right = pred_segments[:, i + 1, :overlap, :]
            losses.append(F.mse_loss(left, right, reduction="mean"))

    if len(losses) == 0:
        return pred_segments.new_tensor(0.0)

    return torch.stack(losses).mean()

class RouteEncoder(nn.Module):
    def __init__(self, route_num, lane_len, drop_path_rate=0.3, hidden_dim=192, tokens_mlp_dim=32, channels_mlp_dim=64):
        super().__init__()

        self._channel = channels_mlp_dim

        self.channel_pre_project = Mlp(
            in_features=4, hidden_features=channels_mlp_dim,
            out_features=channels_mlp_dim, act_layer=nn.GELU, drop=0.
        )
        self.token_pre_project = Mlp(
            in_features=route_num * lane_len, hidden_features=tokens_mlp_dim,
            out_features=tokens_mlp_dim, act_layer=nn.GELU, drop=0.
        )

        self.Mixer = MixerBlock(tokens_mlp_dim, channels_mlp_dim, drop_path_rate)
        self.norm = nn.LayerNorm(channels_mlp_dim)
        self.emb_project = Mlp(
            in_features=channels_mlp_dim, hidden_features=hidden_dim,
            out_features=hidden_dim, act_layer=nn.GELU, drop=drop_path_rate
        )

    def forward(self, x):
        """
        x: [B, P, V, D]
        """
        x = x[..., :4]

        B, P, V, _ = x.shape
        mask_v = torch.sum(torch.ne(x[..., :4], 0), dim=-1).to(x.device) == 0
        mask_p = torch.sum(~mask_v, dim=-1) == 0
        mask_b = torch.sum(~mask_p, dim=-1) == 0
        x = x.view(B, P * V, -1)

        valid_indices = ~mask_b.view(-1)
        x = x[valid_indices]

        x = self.channel_pre_project(x)
        x = x.permute(0, 2, 1)
        x = self.token_pre_project(x)
        x = x.permute(0, 2, 1)
        x = self.Mixer(x)

        x = torch.mean(x, dim=1)
        x = self.emb_project(self.norm(x))

        x_result = torch.zeros((B, x.shape[-1]), device=x.device)
        x_result[valid_indices] = x
        return x_result.view(B, -1)


class DriftTransformer(nn.Module):
    """
    One-step conditional trajectory generator.
    Replaces diffusion DiT.
    """
    def __init__(
        self,
        route_encoder: nn.Module,
        depth: int,
        output_dim: int,
        hidden_dim: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        mlp_ratio: float = 4.0,
        future_length: int = 80,
        latent_dim: int = 4,
    ):
        super().__init__()

        self.route_encoder = route_encoder
        self.agent_embedding = nn.Embedding(future_length, hidden_dim)
        self.ego_state_proj = nn.Linear(2, hidden_dim)
        # self.ego_state_proj = nn.Sequential(
        #     nn.Linear(2, hidden_dim),
        #     nn.LayerNorm(hidden_dim),
        #     nn.SiLU(),
        #     nn.Linear(hidden_dim, hidden_dim),
        # )
        # z -> hidden token
        self.preproj = Mlp(
            in_features=latent_dim,
            hidden_features=512,
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.
        )

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, heads, dropout, mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_dim, output_dim)

        # route condition projection
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, z, cross_c, route_lanes, ego_current_states):
        """
        z:       [B, T, 4]
        cross_c: [B, N, D]
        """
        B, T, _ = z.shape

        x = self.preproj(z)
        x_embedding = self.agent_embedding.weight[None, :, :].expand(B, -1, -1) # (B, T, D) 
        ego_state_embedding = self.ego_state_proj(ego_current_states)
        ego_state_embedding = ego_state_embedding[:, None, :]
        x = x + x_embedding + ego_state_embedding

        route_encoding = self.route_encoder(route_lanes)   # [B, D]
        y = self.cond_proj(route_encoding)                 # [B, D]
        # ego_cond = self.ego_state_proj(ego_current_states)
        # y = self.cond_proj(route_encoding) + 0.1 * ego_cond

        for block in self.blocks:
            x = block(x, cross_c, y)

        x = self.final_layer(x, y)                         # [B, T, 4]
        return x


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        self._future_len = config.future_len

        self.drift_net = DriftTransformer(
            route_encoder=RouteEncoder(
                config.route_num,
                config.lane_len,
                drop_path_rate=config.encoder_drop_path_rate,
                hidden_dim=config.hidden_dim,
            ),
            depth=config.decoder_depth,
            output_dim=4,          # x, y, cos, sin
            hidden_dim=config.hidden_dim,
            heads=config.num_heads,
            dropout=config.decoder_drop_path_rate,
            future_length=config.future_len,
            latent_dim=4,
        )

        self._state_normalizer: StateNormalizer = config.state_normalizer
        self._observation_normalizer: ObservationNormalizer = config.observation_normalizer

        # loss configs
        self.drift_temp = getattr(config, "drift_temp", 0.05)
        self.rec_weight = getattr(config, "rec_weight", 1.0)
        self.drift_weight = getattr(config, "drift_weight", 1.0)
        self.use_feature_drift = getattr(config, "use_feature_drift", False)

        if self.use_feature_drift:
            self.traj_feature_encoder = TrajectoryFeatureEncoder(
                future_len=config.future_len,
                input_dim=4,
                hidden_dim=getattr(config, "drift_feature_hidden_dim", 256),
                out_dim=getattr(config, "drift_feature_dim", 256),
            )
        else:
            self.traj_feature_encoder = None

    def _postprocess_prediction(self, pred_norm: torch.Tensor) -> torch.Tensor:
        """
        pred_norm: [B, T, 4], normalized incremental state
        """
        x0 = self._state_normalizer.inverse(pred_norm.reshape(pred_norm.shape[0], -1, 4))
        x0 = torch.cat(
            [
                torch.cumsum(x0[..., :2], dim=-2),
                x0[..., 2:],
            ],
            dim=-1,
        )
        return x0

    def _compute_train_loss(self, pred_norm: torch.Tensor, gt_norm: torch.Tensor) -> dict:
        """
        pred_norm / gt_norm: [B, T, 4]
        """
        loss_rec = F.l1_loss(pred_norm, gt_norm) * self.rec_weight

        if self.use_feature_drift:
            loss_drift = drifting_loss_in_feature_space(
                pred_norm,
                gt_norm,
                self.traj_feature_encoder,
                temp=self.drift_temp,
                drift_weight=self.drift_weight,
            )
        else:
            loss_drift = drifting_loss(
                pred_norm,
                gt_norm,
                temp=self.drift_temp,
                drift_weight=self.drift_weight,
            )

        loss = loss_rec + loss_drift
        return {
            "loss": loss,
            "loss_rec": loss_rec,
            "loss_drift": loss_drift,
        }

    def forward(self, encoder_outputs, inputs):
        """
        Train:
            inputs must contain gt trajectory in normalized incremental format:
                inputs["sampled_trajectories"]: [B, T, 4]

        Infer:
            sample z once and run one forward pass
        """
        ego_neighbor_encoding = encoder_outputs["encoding"]
        B = ego_neighbor_encoding.shape[0]
        route_lanes = inputs["route_lanes"]
        ego_v = inputs['ego_current_state'][:, 4:6]

        if self.training:
            gt_traj = inputs["sampled_trajectories"]      # [B, T, 4], normalized target
            z = torch.randn_like(gt_traj) * 0.1

            pred_traj = self.drift_net(
                z,
                ego_neighbor_encoding,
                route_lanes,
                ego_v,
            ).reshape(B, -1, 4)

            loss_dict = self._compute_train_loss(pred_traj, gt_traj)

            return {
                "prediction": pred_traj,
                "target": gt_traj,
                **loss_dict,
            }

        else:
            z = torch.randn(B, self._future_len, 4, device=ego_neighbor_encoding.device) * 0.1
            pred_traj = self.drift_net(
                z,
                ego_neighbor_encoding,
                route_lanes,
                ego_v,
            ).reshape(B, -1, 4)

            pred_world = self._postprocess_prediction(pred_traj)

            return {
                "prediction": pred_world
            }


class DriftTransformerSeg(nn.Module):
    """
    One-step conditional trajectory generator.
    Replaces diffusion DiT.
    """
    def __init__(
        self,
        route_encoder: nn.Module,
        depth: int,
        output_dim: int,
        hidden_dim: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        mlp_ratio: float = 4.0,
        future_length: int = 80,
        latent_dim: int = 4,
    ):
        super().__init__()

        self.route_encoder = route_encoder
        self.step_embedding = nn.Embedding(future_length, hidden_dim)
        self.agent_embedding = nn.Embedding(64, hidden_dim)        
        # self.ego_state_proj = nn.Linear(2, hidden_dim)

        # z -> hidden token
        self.preproj = Mlp(
            in_features=latent_dim,
            hidden_features=512,
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.
        )

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, heads, dropout, mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_dim, output_dim)

        # route condition projection
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, z, cross_c, route_lanes, ego_current_states):
        """
        z:       [B, P, L, 4]
        cross_c: [B, N, D]
        """
        B, P, L, _ = z.shape

        # flatten segment dimension into batch
        z = z.reshape(B * P, L, -1)

        cross_c = cross_c.repeat_interleave(P, dim=0)  # [B*P, N, D]

        # ego_state_embedding = self.ego_state_proj(ego_current_states)   # [B, D]
        # ego_state_embedding = ego_state_embedding.repeat_interleave(P, dim=0)[:, None, :]  # [B*P, 1, D]

        route_encoding = self.route_encoder(route_lanes)   # [B, D]
        y = self.cond_proj(route_encoding)                 # [B, D]
        y = y.repeat_interleave(P, dim=0)                  # [B*P, D]

        x = self.preproj(z)  # [B*P, L, D]

        step_ids = torch.arange(L, device=z.device)
        step_emb = self.step_embedding(step_ids)[None, :, :].expand(B * P, -1, -1)

        seg_ids = torch.arange(P, device=z.device)
        seg_emb = self.agent_embedding(seg_ids)[None, :, None, :].expand(B, P, L, -1).reshape(B * P, L, -1)

        x = x + step_emb + seg_emb # + ego_state_embedding

        for block in self.blocks:
            x = block(x, cross_c, y)

        x = self.final_layer(x, y)  # [B*P, L, 4]
        x = x.reshape(B, P, L, -1)

        return x


class SegDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        self._future_len = config.future_len
        self.action_len = getattr(config, "action_len", 16)
        self.action_overlap = getattr(config, "action_overlap", 4)
        self.consistency_weight = getattr(config, "consistency_weight", 0.1)

        self.segment_starts = build_segment_starts(
            future_len=self._future_len,
            action_len=self.action_len,
            action_overlap=self.action_overlap,
        )
        self.num_segments = len(self.segment_starts)

        self.drift_net = DriftTransformerSeg(
            route_encoder=RouteEncoder(
                config.route_num,
                config.lane_len,
                drop_path_rate=config.encoder_drop_path_rate,
                hidden_dim=config.hidden_dim,
            ),
            depth=config.decoder_depth,
            output_dim=4,          # x, y, cos, sin
            hidden_dim=config.hidden_dim,
            heads=config.num_heads,
            dropout=config.decoder_drop_path_rate,
            future_length=self.action_len,
            latent_dim=4,
        )

        self._state_normalizer: StateNormalizer = config.state_normalizer
        self._observation_normalizer: ObservationNormalizer = config.observation_normalizer

        # loss configs
        self.drift_temp = getattr(config, "drift_temp", 0.05)
        self.rec_weight = getattr(config, "rec_weight", 1.0)
        self.drift_weight = getattr(config, "drift_weight", 1.0)
        self.use_feature_drift = getattr(config, "use_feature_drift", False)

        if self.use_feature_drift:
            self.traj_feature_encoder = TrajectoryFeatureEncoder(
                future_len=config.future_len,
                input_dim=4,
                hidden_dim=getattr(config, "drift_feature_hidden_dim", 256),
                out_dim=getattr(config, "drift_feature_dim", 256),
            )
        else:
            self.traj_feature_encoder = None

    def _postprocess_prediction(self, pred_norm: torch.Tensor) -> torch.Tensor:
        """
        pred_norm: [B, T, 4], normalized incremental state
        """
        x0 = self._state_normalizer.inverse(pred_norm.reshape(pred_norm.shape[0], -1, 4))
        x0 = torch.cat(
            [
                torch.cumsum(x0[..., :2], dim=-2),
                x0[..., 2:],
            ],
            dim=-1,
        )
        return x0

    def _compute_train_loss(
        self,
        pred_segments: torch.Tensor,   # [B, P, L, 4]
        gt_segments: torch.Tensor,     # [B, P, L, 4]
        pred_full: torch.Tensor,       # [B, T, 4]
        gt_full: torch.Tensor,         # [B, T, 4]
    ) -> dict:
        # 1) local token reconstruction
        loss_rec = F.l1_loss(pred_segments, gt_segments) * self.rec_weight

        # 2) global distribution alignment on assembled full trajectory
        if self.use_feature_drift:
            loss_drift = drifting_loss_in_feature_space(
                pred_full,
                gt_full,
                self.traj_feature_encoder,
                temp=self.drift_temp,
                drift_weight=self.drift_weight,
            )
        else:
            loss_drift = drifting_loss(
                pred_full,
                gt_full,
                temp=self.drift_temp,
                drift_weight=self.drift_weight,
            )

        # 3) segment overlap consistency
        loss_consistency = segment_consistency_loss(pred_segments, self.segment_starts)

        loss = loss_rec + loss_drift + self.consistency_weight * loss_consistency

        return {
            "loss": loss,
            "loss_rec": loss_rec,
            "loss_drift": loss_drift,
            "loss_consistency": loss_consistency,
        }

    def forward(self, encoder_outputs, inputs):
        ego_neighbor_encoding = encoder_outputs["encoding"]
        B = ego_neighbor_encoding.shape[0]
        route_lanes = inputs["route_lanes"]
        ego_v = inputs["ego_current_state"][:, 4:6]

        if self.training:
            gt_full = inputs["sampled_trajectories"]  # [B, T, 4], normalized incremental target
            gt_segments, _ = segmentize_trajectory(gt_full, self.action_len, self.action_overlap)  # [B, P, L, 4]

            z = torch.randn_like(gt_segments) * 0.1

            pred_segments = self.drift_net(
                z,
                ego_neighbor_encoding,
                route_lanes,
                ego_v,
            )  # [B, P, L, 4]

            pred_full = assemble_segments(
                pred_segments,
                future_len=self._future_len,
                starts=self.segment_starts,
            )  # [B, T, 4]

            loss_dict = self._compute_train_loss(
                pred_segments=pred_segments,
                gt_segments=gt_segments,
                pred_full=pred_full,
                gt_full=gt_full,
            )

            return {
                "prediction": pred_full,             # assembled full normalized traj
                "prediction_segments": pred_segments,     # segmented normalized traj
                "target": gt_full,
                "target_segments": gt_segments,
                **loss_dict,
            }

        else:
            z = torch.randn(
                B,
                self.num_segments,
                self.action_len,
                4,
                device=ego_neighbor_encoding.device,
            ) * 0.1

            pred_segments = self.drift_net(
                z,
                ego_neighbor_encoding,
                route_lanes,
                ego_v,
            )  # [B, P, L, 4]

            pred_full = assemble_segments(
                pred_segments,
                future_len=self._future_len,
                starts=self.segment_starts,
            )  # [B, T, 4]

            pred_world = self._postprocess_prediction(pred_full)

            return {
                "prediction": pred_world,
                "prediction_norm": pred_full,
                "prediction_segments": pred_segments,
            }