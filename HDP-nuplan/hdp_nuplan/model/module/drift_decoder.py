import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import Mlp

from typing import List, Tuple, Optional,Sequence
import math

from hdp_nuplan.utils.normalizer import ObservationNormalizer, StateNormalizer
from hdp_nuplan.model.module.mixer import MixerBlock
from hdp_nuplan.model.module.dit import DiTBlock, FinalLayer, DriftSegJointBlock, PostFusion
from hdp_nuplan.model.drift_utils.drift import *

from hdp_nuplan.model.module.utils import *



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
        # self.ego_state_proj = nn.Linear(2, hidden_dim)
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
        # ego_state_embedding = self.ego_state_proj(ego_current_states)
        # ego_state_embedding = ego_state_embedding[:, None, :]
        x = x + x_embedding #+ ego_state_embedding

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
        loss_ego_rec = F.l1_loss(pred_norm, gt_norm) * self.rec_weight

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

        loss = loss_ego_rec + loss_drift
        return {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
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
        loss_ego_rec = F.l1_loss(pred_segments, gt_segments) * self.rec_weight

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

        loss = loss_ego_rec + loss_drift + self.consistency_weight * loss_consistency

        return {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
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
class DriftTransformerSeg2(nn.Module):
    """
    Flow-style segment decoder:
    one segment -> one token
    [B, P, L, 4] --> [B, P, H] --> [B, P, L, 4]
    """
    def __init__(
        self,
        route_encoder: nn.Module,
        depth: int,
        action_len: int,
        action_overlap: int,
        num_segments: int,
        state_dim: int = 4,
        hidden_dim: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        mlp_ratio: float = 4.0,
        use_ego_cond: bool = False,
    ):
        super().__init__()

        self.route_encoder = route_encoder
        self.action_len = action_len
        self.action_overlap = action_overlap
        self.num_segments = num_segments
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.output_dim = action_len * state_dim
        self.use_ego_cond = use_ego_cond

        # whole segment -> one token
        self.preproj = Mlp(
            in_features=self.output_dim,
            hidden_features=max(512, hidden_dim * 2),
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.,
        )

        # optional ego condition
        if self.use_ego_cond:
            self.ego_state_proj = nn.Sequential(
                nn.Linear(2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.ego_state_proj = None

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, heads, dropout, mlp_ratio)
            for _ in range(depth)
        ])

        # one segment token -> one full segment
        self.final_layer = FinalLayer(hidden_dim, self.output_dim)

        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # prebuild fixed Flow-style segment center PE
        pe = build_segment_center_sincos_pe(
            num_segments=num_segments,
            hidden_dim=hidden_dim,
            action_len=action_len,
            action_overlap=action_overlap,
            device=torch.device("cpu"),
        )  # [1, P, H]
        self.register_buffer("segment_pe", pe, persistent=False)

    def _get_segment_pe(self, P: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.segment_pe.shape[1] >= P:
            pe = self.segment_pe[:, :P]
        else:
            pe = build_segment_center_sincos_pe(
                num_segments=P,
                hidden_dim=self.hidden_dim,
                action_len=self.action_len,
                action_overlap=self.action_overlap,
                device=device,
            )
        return pe.to(device=device, dtype=dtype)

    def forward(self, z_seg, cross_c, route_lanes, ego_current_states):
        """
        z_seg:   [B, P, L, 4]
        cross_c: [B, N, H]
        """
        B, P, L, D = z_seg.shape
        assert L == self.action_len, f"Expected action_len={self.action_len}, got {L}"
        assert D == self.state_dim, f"Expected state_dim={self.state_dim}, got {D}"

        # [B, P, L, 4] -> [B, P, L*4]
        z_flat = z_seg.reshape(B, P, -1)

        # segment tokenization
        x = self.preproj(z_flat)  # [B, P, H]

        # Flow-style center-time positional encoding
        x = x + self._get_segment_pe(P, x.device, x.dtype)

        # global condition
        route_encoding = self.route_encoder(route_lanes)   # [B, H]

        if self.use_ego_cond:
            ego_cond = self.ego_state_proj(ego_current_states)  # [B, H]
            y = self.cond_proj(route_encoding + 0.1 * ego_cond)
        else:
            y = self.cond_proj(route_encoding)

        # segment-level self-attn + scene cross-attn
        for block in self.blocks:
            x = block(x, cross_c, y)   # x remains [B, P, H]

        # [B, P, H] -> [B, P, L*4]
        pred = self.final_layer(x, y)
        pred = pred.reshape(B, P, self.action_len, self.state_dim)

        return pred


class SegDecoder2(nn.Module):
    def __init__(self, config):
        super().__init__()

        self._future_len = config.future_len
        self.action_len = getattr(config, "action_len", 16)
        self.action_overlap = getattr(config, "action_overlap", 4)
        self.consistency_weight = getattr(config, "consistency_weight", 0.1)
        self.assemble_method = getattr(config, "assemble_method", "linear")

        self.segment_starts = build_segment_starts(
            future_len=self._future_len,
            action_len=self.action_len,
            action_overlap=self.action_overlap,
        )
        self.num_segments = len(self.segment_starts)

        self.drift_net = DriftTransformerSeg2(
            route_encoder=RouteEncoder(
                config.route_num,
                config.lane_len,
                drop_path_rate=config.encoder_drop_path_rate,
                hidden_dim=config.hidden_dim,
            ),
            depth=config.decoder_depth,
            action_len=self.action_len,
            action_overlap=self.action_overlap,
            num_segments=self.num_segments,
            state_dim=4,
            hidden_dim=config.hidden_dim,
            heads=config.num_heads,
            dropout=config.decoder_drop_path_rate,
            use_ego_cond=getattr(config, "use_ego_cond", False),
        )

        self._state_normalizer: StateNormalizer = config.state_normalizer
        self._observation_normalizer: ObservationNormalizer = config.observation_normalizer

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

    def _assemble_prediction(self, pred_segments: torch.Tensor) -> torch.Tensor:
        if self.assemble_method == "linear":
            return assemble_segments_linear(
                pred_segments,
                future_len=self._future_len,
                starts=self.segment_starts,
                action_overlap=self.action_overlap,
            )
        return assemble_segments(
            pred_segments,
            future_len=self._future_len,
            starts=self.segment_starts,
        )

    def _postprocess_prediction(self, pred_norm: torch.Tensor) -> torch.Tensor:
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
        # local segment reconstruction
        loss_ego_rec = F.l1_loss(pred_segments, gt_segments) * self.rec_weight

        # global full-trajectory drifting loss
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

        # overlap consistency
        loss_consistency = segment_consistency_loss(pred_segments, self.segment_starts)

        loss = loss_ego_rec + loss_drift + self.consistency_weight * loss_consistency

        return {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
            "loss_drift": loss_drift,
            "loss_consistency": loss_consistency,
        }

    def forward(self, encoder_outputs, inputs):
        ego_neighbor_encoding = encoder_outputs["encoding"]   # [B, N, H]
        B = ego_neighbor_encoding.shape[0]
        route_lanes = inputs["route_lanes"]
        ego_v = inputs["ego_current_state"][:, 4:6]

        if self.training:
            gt_full = inputs["sampled_trajectories"]   # [B, T, 4]
            gt_segments, _ = segmentize_trajectory(
                gt_full,
                self.action_len,
                self.action_overlap,
            )  # [B, P, L, 4]

            z = torch.randn_like(gt_segments) * 0.1

            pred_segments = self.drift_net(
                z_seg=z,
                cross_c=ego_neighbor_encoding,
                route_lanes=route_lanes,
                ego_current_states=ego_v,
            )  # [B, P, L, 4]

            pred_full = self._assemble_prediction(pred_segments)  # [B, T, 4]

            loss_dict = self._compute_train_loss(
                pred_segments=pred_segments,
                gt_segments=gt_segments,
                pred_full=pred_full,
                gt_full=gt_full,
            )

            return {
                "prediction": pred_full,
                "prediction_segments": pred_segments,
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
                z_seg=z,
                cross_c=ego_neighbor_encoding,
                route_lanes=route_lanes,
                ego_current_states=ego_v,
            )

            pred_full = self._assemble_prediction(pred_segments)
            pred_world = self._postprocess_prediction(pred_full)

            return {
                "prediction": pred_world,
                "prediction_norm": pred_full,
                "prediction_segments": pred_segments,
            }


class DriftTransformerSegJA(nn.Module):
    """
    Flow-style fusion embedded into Drift's segment generator:
      - segment tokenization
      - segment center positional encoding
      - route/cfg/ego conditioning
      - distance-biased joint attention over
            [agent/static tokens, lane tokens, ego segment tokens]
    """

    def __init__(
        self,
        route_encoder: nn.Module,
        depth: int,
        action_len: int,
        action_overlap: int,
        num_segments: int,
        state_dim: int = 4,
        hidden_dim: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        ff_mult: float = 4.0,
        enable_attn_dist: bool = True,
        token_num: int = 118,
        use_ego_cond: bool = False,
        use_cfg_cond: bool = True,
        use_post_fusion: bool = True
    ):
        super().__init__()

        self.route_encoder = route_encoder
        self.action_len = action_len
        self.action_overlap = action_overlap
        self.num_segments = num_segments
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.output_dim = action_len * state_dim
        self.use_ego_cond = use_ego_cond
        self.use_cfg_cond = use_cfg_cond
        self.use_post_fusion = use_post_fusion

        # [B, P, L*D] -> [B, P, H]
        self.preproj = Mlp(
            in_features=self.output_dim,
            hidden_features=max(hidden_dim * 2, 256),
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )

        # fixed Flow-style segment-center PE
        pe = build_segment_center_sincos_pe(
            num_segments=num_segments,
            hidden_dim=hidden_dim,
            action_len=action_len,
            action_overlap=action_overlap,
            device=torch.device("cpu"),
        )
        self.register_buffer("segment_pe", pe, persistent=False)

        self.cfg_embedding = nn.Embedding(2, hidden_dim) if use_cfg_cond else None

        self.ego_state_proj = (
            nn.Sequential(
                nn.Linear(2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if use_ego_cond
            else None
        )

        # unify global condition
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.blocks = nn.ModuleList(
            [
                DriftSegJointBlock(
                    hidden_dim=hidden_dim,
                    heads=heads,
                    dropout=dropout,
                    ff_mult=ff_mult,
                    enable_attn_dist=enable_attn_dist,
                    token_num=token_num,
                )
                for _ in range(depth)
            ]
        )
        if self.use_post_fusion:
            self.post_fusion = PostFusion(hidden_dim=hidden_dim, heads=heads, action_num=self.num_segments)

        # final ego token -> one whole segment
        self.final_layer = FinalLayer(hidden_dim, self.output_dim)

        self._init_weights()

    def _init_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        self.apply(_basic_init)

    def _get_segment_pe(self, P: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.segment_pe.shape[1] >= P:
            pe = self.segment_pe[:, :P]
        else:
            pe = build_segment_center_sincos_pe(
                num_segments=P,
                hidden_dim=self.hidden_dim,
                action_len=self.action_len,
                action_overlap=self.action_overlap,
                device=device,
            )
        return pe.to(device=device, dtype=dtype)

    def _prepare_attn_dist(
        self,
        token_dist: torch.Tensor,
        n_agent: int,
        n_lane: int,
        n_seg: int,
    ) -> torch.Tensor:
        """
        JAEncoder token_dist is organized as:
            [neighbors/static, lanes, ego_segments, pred_neighbor_loc]
        Here we only keep:
            [neighbors/static, lanes, ego_segments]
        """
        if token_dist is None:
            return None

        total_needed = n_agent + n_lane + n_seg
        cur = token_dist.shape[-1]

        if cur > total_needed:
            token_dist = token_dist[:, :total_needed, :total_needed]
        elif cur < total_needed:
            pad = total_needed - cur
            token_dist = F.pad(token_dist, (0, pad, 0, pad), mode="constant", value=0.0)

        return token_dist

    def _build_global_condition(
        self,
        encoder_outputs: dict,
        route_lanes: torch.Tensor = None,
        ego_current_states: torch.Tensor = None,
        cfg_flags: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        return y: [B, H]
        """
        if "routes_cond" in encoder_outputs and encoder_outputs["routes_cond"] is not None:
            route_cond = encoder_outputs["routes_cond"]
        else:
            if route_lanes is None:
                raise ValueError("route_lanes is required when encoder_outputs['routes_cond'] is absent.")
            route_cond = self.route_encoder(route_lanes)

        cond = route_cond

        if self.use_ego_cond and ego_current_states is not None:
            ego_cond = self.ego_state_proj(ego_current_states)
            cond = cond + 0.1 * ego_cond

        if self.use_cfg_cond:
            if cfg_flags is None:
                cfg_flags = torch.zeros(cond.shape[0], device=cond.device, dtype=torch.long)
            else:
                cfg_flags = cfg_flags.reshape(-1).long().to(cond.device)
            cond = cond + self.cfg_embedding(cfg_flags)

        y = self.cond_proj(cond)
        return y

    def forward(
        self,
        z_seg: torch.Tensor,              # [B, P, L, 4]
        encoder_outputs: dict,
        ego_current_states: torch.Tensor = None,  # [B, 2]
        route_lanes: torch.Tensor = None,
        cfg_flags: torch.Tensor = None,           # [B]
    ):
        B, P, L, D = z_seg.shape
        assert L == self.action_len, f"Expected action_len={self.action_len}, got {L}"
        assert D == self.state_dim, f"Expected state_dim={self.state_dim}, got {D}"

        # JAEncoder protocol:
        # encodings = (agent/static tokens, lane tokens)
        # masks     = (agent/static valid mask, lane valid mask)
        agent_tokens, lane_tokens = encoder_outputs["encodings"]
        agent_mask, lane_mask = encoder_outputs["masks"]   # valid=True
        token_dist = encoder_outputs.get("token_dist", None)

        # [B, P, L, D] -> [B, P, L*D] -> [B, P, H]
        z_flat = z_seg.reshape(B, P, -1)
        ego_tokens = self.preproj(z_flat)
        ego_tokens = ego_tokens + self._get_segment_pe(P, ego_tokens.device, ego_tokens.dtype)

        # route + ego + cfg
        y = self._build_global_condition(
            encoder_outputs=encoder_outputs,
            route_lanes=route_lanes,
            ego_current_states=ego_current_states,
            cfg_flags=cfg_flags,
        )

        # distance bias for joint attention
        token_dist = self._prepare_attn_dist(
            token_dist=token_dist,
            n_agent=agent_tokens.shape[1],
            n_lane=lane_tokens.shape[1],
            n_seg=P,
        )

        # separate adaLN/FFN per modality, shared joint attention over all tokens
        conds = (y, y, y)

        a, l, e = agent_tokens, lane_tokens, ego_tokens
        for block in self.blocks:
            a, l, e = block(
                a,
                l,
                e,
                conds=conds,
                masks=(agent_mask, lane_mask, None),
                attn_dist=token_dist,
            )
        
        if self.use_post_fusion:
            masks = (agent_mask, lane_mask, None)

            kv_token = torch.cat([a, l], dim=1)
            key_mapping_mask = torch.cat([masks[i] for i in range(len(masks)-1)], dim=1)

            e = self.post_fusion(e, kv_token, ~key_mapping_mask)

        pred = self.final_layer(e, y)  # [B, P, L*D]
        pred = pred.reshape(B, P, self.action_len, self.state_dim)
        return pred


class SegJADecoder(nn.Module):
    """
    Drift segment decoder + Flow-style fusion.
    """
    def __init__(self, config):
        super().__init__()

        self._future_len = config.future_len
        self.action_len = getattr(config, "action_len", 20)
        self.action_overlap = getattr(config, "action_overlap", 10)
        self.consistency_weight = getattr(config, "consistency_weight", 0.1)
        self.assemble_method = getattr(config, "assemble_method", "linear")
        self.state_dim = getattr(config, "state_dim", 4)

        self.segment_starts = build_segment_starts(
            future_len=self._future_len,
            action_len=self.action_len,
            action_overlap=self.action_overlap,
        )
        self.num_segments = len(self.segment_starts)

        # IMPORTANT:
        # token_num must match the joint-attention total token length
        # = agent/static + lane + ego_segments
        agent_token_num = config.agent_num + config.static_objects_num
        lane_token_num = config.lane_num
        total_token_num = agent_token_num + lane_token_num + self.num_segments

        self.drift_net = DriftTransformerSegJA(
            route_encoder=RouteEncoder(
                config.route_num,
                config.lane_len,
                drop_path_rate=config.encoder_drop_path_rate,
                hidden_dim=config.hidden_dim,
            ),
            depth=config.decoder_depth,
            action_len=self.action_len,
            action_overlap=self.action_overlap,
            num_segments=self.num_segments,
            state_dim=self.state_dim,
            hidden_dim=config.hidden_dim,
            heads=config.num_heads,
            dropout=config.decoder_drop_path_rate,
            ff_mult=getattr(config, "mlp_ratio", 4.0),
            enable_attn_dist=getattr(config, "enable_attn_dist", True),
            token_num=total_token_num,
            use_ego_cond=getattr(config, "use_ego_cond", False),
            use_cfg_cond=getattr(config, "use_cfg_cond", True),
            use_post_fusion=getattr(config, "use_post_fusion", True),
        )

        self._state_normalizer: StateNormalizer = config.state_normalizer
        self._observation_normalizer: ObservationNormalizer = config.observation_normalizer

        self.drift_temp = getattr(config, "drift_temp", 0.05)
        self.rec_weight = getattr(config, "rec_weight", 1.0)
        self.drift_weight = getattr(config, "drift_weight", 1.0)
        self.use_feature_drift = getattr(config, "use_feature_drift", False)

        if self.use_feature_drift:
            self.traj_feature_encoder = TrajectoryFeatureEncoder(
                future_len=config.future_len,
                input_dim=self.state_dim,
                hidden_dim=getattr(config, "drift_feature_hidden_dim", 256),
                out_dim=getattr(config, "drift_feature_dim", 256),
            )
        else:
            self.traj_feature_encoder = None

    def _postprocess_prediction(self, pred_norm: torch.Tensor) -> torch.Tensor:
        """
        pred_norm: [B, T, D], normalized incremental state
        """
        x0 = self._state_normalizer.inverse(pred_norm.reshape(pred_norm.shape[0], -1, self.state_dim))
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
        pred_segments: torch.Tensor,   # [B, P, L, D]
        gt_segments: torch.Tensor,     # [B, P, L, D]
        pred_full: torch.Tensor,       # [B, T, D]
        gt_full: torch.Tensor,         # [B, T, D]
    ) -> dict:
        # local segment reconstruction
        loss_ego_rec = F.l1_loss(pred_segments, gt_segments) * self.rec_weight

        # global full-trajectory drifting loss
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

        # overlap consistency
        loss_consistency = segment_consistency_loss(pred_segments, self.segment_starts)

        loss = loss_ego_rec + loss_drift + self.consistency_weight * loss_consistency
        return {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
            "loss_drift": loss_drift,
            "loss_consistency": loss_consistency,
        }

    def forward(self, encoder_outputs, inputs):
        """
        Requires:
            encoder_outputs from JAEncoder:
                {
                    "encodings": (agent_tokens, lane_tokens),
                    "masks": (agent_mask, lane_mask),   # valid=True
                    "routes_cond": optional [B, H],
                    "token_dist": optional [B, N, N],
                }

        Train:
            inputs["sampled_trajectories"]: [B, T, D] normalized incremental target

        Infer:
            sample z once and run one forward pass
        """
        agent_tokens, _ = encoder_outputs["encodings"]
        B = agent_tokens.shape[0]

        route_lanes = inputs.get("route_lanes", None)
        ego_v = None
        if "ego_current_state" in inputs and inputs["ego_current_state"] is not None:
            ego_v = inputs["ego_current_state"][:, 4:6]

        cfg_flags = inputs.get("cfg_flags", None)

        if self.training:
            gt_full = inputs["sampled_trajectories"]  # [B, T, D], normalized target
            gt_segments, _ = segmentize_trajectory(
                gt_full,
                action_len=self.action_len,
                action_overlap=self.action_overlap,
            )

            z_seg = torch.randn_like(gt_segments) * 0.1

            pred_segments = self.drift_net(
                z_seg=z_seg,
                encoder_outputs=encoder_outputs,
                ego_current_states=ego_v,
                route_lanes=route_lanes,
                cfg_flags=cfg_flags,
            )

            pred_full = assemble_segments(
                pred_segments,
                future_len=self._future_len,
                starts=self.segment_starts,
            )

            loss_dict = self._compute_train_loss(
                pred_segments=pred_segments,
                gt_segments=gt_segments,
                pred_full=pred_full,
                gt_full=gt_full,
            )

            return {
                "prediction": pred_full,
                "prediction_segments": pred_segments,
                "target": gt_full,
                "target_segments": gt_segments,
                **loss_dict,
            }

        else:
            z_seg = torch.randn(
                B,
                self.num_segments,
                self.action_len,
                self.state_dim,
                device=agent_tokens.device,
                dtype=agent_tokens.dtype,
            ) * 0.1

            pred_segments = self.drift_net(
                z_seg=z_seg,
                encoder_outputs=encoder_outputs,
                ego_current_states=ego_v,
                route_lanes=route_lanes,
                cfg_flags=cfg_flags,
            )

            pred_full = assemble_segments(
                pred_segments,
                future_len=self._future_len,
                starts=self.segment_starts,
            )

            pred_world = self._postprocess_prediction(pred_full)

            return {
                "prediction": pred_world,
                "prediction_segments": pred_segments,
            }