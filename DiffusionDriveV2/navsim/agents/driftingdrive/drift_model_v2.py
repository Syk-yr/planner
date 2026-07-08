from typing import Dict, Optional
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hdp_nuplan.model.diffusion_utils.drift import (
    drifting_loss,
    drifting_loss_in_feature_space,
    TrajectoryFeatureEncoder,
)
from navsim.agents.driftingdrive.drift_config import DriftConfig
from navsim.agents.driftingdrive.drift_backbone import TransfuserBackbone
from navsim.agents.driftingdrive.drift_features import BoundingBox2DIndex
from navsim.agents.driftingdrive.modules.blocks import (
    linear_relu_ln,
    GridSampleCrossBEVAttention,
)


class DriftModel(nn.Module):
    """
    TransFuser scene encoder + one-step drifting trajectory planner.

    设计目标：
    1. 保留 DiffusionDriveV2 / TransFuser 的状态编码器；
    2. 去掉 diffusion 的 scheduler / noisy iterative denoise；
    3. 加回 deep scene conditioning（尤其是 cross-BEV attention）；
    4. 保持原训练接口兼容。
    """

    def __init__(self, config: DriftConfig):
        super().__init__()

        self._query_splits = [
            1,
            config.num_bounding_boxes,
        ]

        self._config = config
        self._backbone = TransfuserBackbone(config)

        # diffusion-style state encoder
        self._keyval_embedding = nn.Embedding(8**2 + 1, config.tf_d_model)  # 8x8 BEV tokens + 1 status token
        self._query_embedding = nn.Embedding(sum(self._query_splits), config.tf_d_model)

        self._bev_downscale = nn.Conv2d(512, config.tf_d_model, kernel_size=1)
        self._status_encoding = nn.Linear(4 + 2 + 2, config.tf_d_model)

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

        tf_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self._tf_decoder = nn.TransformerDecoder(tf_decoder_layer, config.tf_num_layers)

        self._agent_head = AgentHead(
            num_agents=config.num_bounding_boxes,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
        )

        # original v2 fusion helper
        self.bev_proj = nn.Sequential(
            *linear_relu_ln(256, 1, 1, 320),
        )

        # drifting planner with deep scene conditioning
        self._trajectory_head = DriftingTrajectoryHead(
            num_poses=config.trajectory_sampling.num_poses,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
            config=config,
        )

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        targets: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Expected input:
            features["camera_feature"]
            features["lidar_feature"]
            features["status_feature"]
        """

        camera_feature: torch.Tensor = features["camera_feature"]
        lidar_feature: torch.Tensor = features["lidar_feature"]
        status_feature: torch.Tensor = features["status_feature"]

        batch_size = status_feature.shape[0]

        # 1) Scene encoder
        bev_feature_upscale, bev_feature, _ = self._backbone(camera_feature, lidar_feature)
        cross_bev_feature = bev_feature_upscale

        bev_spatial_shape = bev_feature_upscale.shape[2:]
        concat_cross_bev_shape = bev_feature.shape[2:]

        bev_feature_tokens = self._bev_downscale(bev_feature).flatten(-2, -1).permute(0, 2, 1)
        status_encoding = self._status_encoding(status_feature)

        keyval = torch.cat([bev_feature_tokens, status_encoding[:, None]], dim=1)
        keyval = keyval + self._keyval_embedding.weight[None, ...]

        concat_cross_bev = keyval[:, :-1].permute(0, 2, 1).contiguous().view(
            batch_size, -1, concat_cross_bev_shape[0], concat_cross_bev_shape[1]
        )
        concat_cross_bev = F.interpolate(
            concat_cross_bev, size=bev_spatial_shape, mode="bilinear", align_corners=False
        )

        cross_bev_feature = torch.cat([concat_cross_bev, cross_bev_feature], dim=1)
        cross_bev_feature = self.bev_proj(cross_bev_feature.flatten(-2, -1).permute(0, 2, 1))
        cross_bev_feature = cross_bev_feature.permute(0, 2, 1).contiguous().view(
            batch_size, -1, bev_spatial_shape[0], bev_spatial_shape[1]
        )

        query = self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
        query_out = self._tf_decoder(query, keyval)

        trajectory_query, agents_query = query_out.split(self._query_splits, dim=1)

        # 2) Heads
        bev_semantic_map = self._bev_semantic_head(bev_feature_upscale)
        output: Dict[str, torch.Tensor] = {"bev_semantic_map": bev_semantic_map}

        trajectory = self._trajectory_head(
            ego_query=trajectory_query,
            agents_query=agents_query,
            bev_feature=cross_bev_feature,
            bev_spatial_shape=bev_spatial_shape,
            status_encoding=status_encoding[:, None],
            keyval=keyval,
            targets=targets,
        )
        output.update(trajectory)

        agents = self._agent_head(agents_query)
        output.update(agents)

        return output


class AgentHead(nn.Module):
    """Bounding box prediction head."""

    def __init__(
        self,
        num_agents: int,
        d_ffn: int,
        d_model: int,
    ):
        super().__init__()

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
        agent_states = self._mlp_states(agent_queries)
        agent_states[..., BoundingBox2DIndex.POINT] = agent_states[..., BoundingBox2DIndex.POINT].tanh() * 32
        agent_states[..., BoundingBox2DIndex.HEADING] = agent_states[..., BoundingBox2DIndex.HEADING].tanh() * np.pi

        agent_labels = self._mlp_label(agent_queries).squeeze(dim=-1)

        return {"agent_states": agent_states, "agent_labels": agent_labels}


class DriftingTransformerDecoderLayer(nn.Module):
    """
    Drifting-specific decoder layer:
    保留 diffusion planner 的深度场景条件注入能力，
    但去掉 diffusion 的 noisy-step / scheduler 依赖。
    """

    def __init__(
        self,
        num_poses: int,
        d_model: int,
        d_ffn: int,
        config: DriftConfig,
    ):
        super().__init__()

        self.dropout = nn.Dropout(config.tf_dropout)

        # 关键：空间 BEV 条件注入
        self.cross_bev_attention = GridSampleCrossBEVAttention(
            embed_dims=config.tf_d_model,
            num_heads=config.tf_num_head,
            num_points=1,              # 每个 trajectory token 对应一个当前点
            config=config,
            in_bev_dims=d_model,       # 这里必须和传入的 bev_feature 通道一致
        )

        self.self_attn = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self.cross_scene_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self.cross_agent_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self.cross_ego_attention = nn.MultiheadAttention(
            config.tf_d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self.ffn = nn.Sequential(
            nn.Linear(config.tf_d_model, config.tf_d_ffn),
            nn.ReLU(),
            nn.Linear(config.tf_d_ffn, config.tf_d_model),
        )

        self.norm1 = nn.LayerNorm(config.tf_d_model)
        self.norm2 = nn.LayerNorm(config.tf_d_model)
        self.norm3 = nn.LayerNorm(config.tf_d_model)
        self.norm4 = nn.LayerNorm(config.tf_d_model)
        self.norm5 = nn.LayerNorm(config.tf_d_model)

        # one-step drifting refinement heads
        self.base_head = nn.Sequential(
            nn.Linear(config.tf_d_model, config.tf_d_ffn),
            nn.ReLU(),
            nn.Linear(config.tf_d_ffn, 4),
        )
        self.drift_head = nn.Sequential(
            nn.Linear(config.tf_d_model, config.tf_d_ffn),
            nn.ReLU(),
            nn.Linear(config.tf_d_ffn, 4),
        )

    def forward(
        self,
        traj_feature: torch.Tensor,       # [B, T, C]
        traj_points: torch.Tensor,        # [B, T, 2]
        bev_feature: torch.Tensor,        # [B, C, H, W]
        bev_spatial_shape,
        scene_tokens: torch.Tensor,       # [B, N_scene, C]
        agents_query: torch.Tensor,       # [B, N_agent, C]
        ego_query: torch.Tensor,          # [B, 1, C]
    ):
        # GridSampleCrossBEVAttention 期望 [B, Nq, Np, 2]
        traj_points_expanded = traj_points[:, :, None, :]

        traj_feature = self.cross_bev_attention(
            traj_feature,
            traj_points_expanded,
            bev_feature,
            bev_spatial_shape,
        )

        traj_feature = self.norm1(
            traj_feature + self.dropout(
                self.self_attn(traj_feature, traj_feature, traj_feature)[0]
            )
        )

        traj_feature = self.norm2(
            traj_feature + self.dropout(
                self.cross_scene_attention(traj_feature, scene_tokens, scene_tokens)[0]
            )
        )

        traj_feature = self.norm3(
            traj_feature + self.dropout(
                self.cross_agent_attention(traj_feature, agents_query, agents_query)[0]
            )
        )

        traj_feature = self.norm4(
            traj_feature + self.dropout(
                self.cross_ego_attention(traj_feature, ego_query, ego_query)[0]
            )
        )

        traj_feature = self.norm5(traj_feature + self.ffn(traj_feature))

        traj_base = self.base_head(traj_feature)
        traj_drift = self.drift_head(traj_feature)
        traj_out = traj_base + traj_drift

        return traj_feature, traj_out


class DriftingTransformerDecoder(nn.Module):
    """
    Multi-layer drifting decoder.
    类似原始 CustomTransformerDecoder 的层叠结构，
    但不做 diffusion multi-step denoise。
    """

    def __init__(self, decoder_layer: nn.Module, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers

    def forward(
        self,
        traj_feature: torch.Tensor,
        init_traj_points: torch.Tensor,
        bev_feature: torch.Tensor,
        bev_spatial_shape,
        scene_tokens: torch.Tensor,
        agents_query: torch.Tensor,
        ego_query: torch.Tensor,
        traj_points_fn,
    ):
        traj_points = init_traj_points
        all_traj = []

        for layer in self.layers:
            traj_feature, traj_out = layer(
                traj_feature=traj_feature,
                traj_points=traj_points,
                bev_feature=bev_feature,
                bev_spatial_shape=bev_spatial_shape,
                scene_tokens=scene_tokens,
                agents_query=agents_query,
                ego_query=ego_query,
            )
            traj_out[..., 2:4] = F.normalize(traj_out[..., 2:4], dim=-1)
            all_traj.append(traj_out)
            traj_points = traj_points_fn(traj_out).detach()

        return traj_feature, all_traj


class DriftingTrajectoryHead(nn.Module):
    """
    Deep-scene-conditioned one-step drifting planner.

    Input:
        ego_query: [B, 1, C]
        agents_query: [B, N_agent, C]
        bev_feature: [B, C, H, W]
        status_encoding: [B, 1, C]
        keyval: [B, N_scene, C]
    """

    def __init__(
        self,
        num_poses: int,
        d_ffn: int,
        d_model: int,
        config: DriftConfig,
    ):
        super().__init__()

        self._num_poses = num_poses
        self._d_model = d_model
        self._d_ffn = d_ffn
        self._config = config

        # learned initial trajectory tokens
        self._traj_query = nn.Parameter(torch.randn(1, num_poses, d_model) * 0.02)
        self._traj_pos_embed = nn.Parameter(torch.randn(1, num_poses, d_model) * 0.02)

        # 注意：这里输入维度必须是 d_model，不是 320
        self._bev_pool_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        self._init_traj_head = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.ReLU(),
            nn.Linear(d_ffn, 4),
        )

        decoder_layer = DriftingTransformerDecoderLayer(
            num_poses=num_poses,
            d_model=d_model,
            d_ffn=d_ffn,
            config=config,
        )
        self._decoder = DriftingTransformerDecoder(decoder_layer, num_layers=3)

        mean = torch.tensor(config.trajectory_mean, dtype=torch.float32).view(1, 1, 4)
        std = torch.tensor(config.trajectory_std, dtype=torch.float32).view(1, 1, 4)
        self.register_buffer("_traj_mean", mean)
        self.register_buffer("_traj_std", std)
        self._hybrid_detach_window_size = config.hybrid_detach_window_size
        self._rec_weight = config.rec_weight
        self._drift_weight = config.drift_weight
        self._drift_temp = config.drift_temp
        self._use_feature_drift = config.use_feature_drift
        if self._use_feature_drift:
            self._traj_feature_encoder = TrajectoryFeatureEncoder(
                future_len=num_poses,
                input_dim=4,
                hidden_dim=config.drift_feature_hidden_dim,
                out_dim=config.drift_feature_dim,
            )
        else:
            self._traj_feature_encoder = None

    def _normalize_traj(self, traj: torch.Tensor) -> torch.Tensor:
        return (traj - self._traj_mean.to(traj.device)) / self._traj_std.to(traj.device)

    def _inverse_normalize_traj(self, traj: torch.Tensor) -> torch.Tensor:
        return traj * self._traj_std.to(traj.device) + self._traj_mean.to(traj.device)

    def _trajectory_to_increment(self, trajectory: torch.Tensor) -> torch.Tensor:
        delta_xy = torch.cat([trajectory[:, :1, :2], trajectory[:, 1:, :2] - trajectory[:, :-1, :2]], dim=1)
        heading = trajectory[..., 2]
        return torch.cat([delta_xy, torch.cos(heading)[..., None], torch.sin(heading)[..., None]], dim=-1)

    def _increment_to_trajectory(self, increments: torch.Tensor) -> torch.Tensor:
        increments = self._inverse_normalize_traj(increments)
        position = torch.cumsum(increments[..., :2], dim=1)
        heading = torch.atan2(increments[..., 3], increments[..., 2])[..., None]
        return torch.cat([position, heading], dim=-1)

    def _points_from_increment(self, increments: torch.Tensor) -> torch.Tensor:
        increments = self._inverse_normalize_traj(increments)
        return torch.cumsum(increments[..., :2], dim=1)

    def _detached_integral(self, delta_xy: torch.Tensor) -> torch.Tensor:
        if self._hybrid_detach_window_size <= 0:
            return torch.cumsum(delta_xy, dim=1)
        outputs = []
        running = torch.zeros_like(delta_xy[:, 0])
        for step in range(delta_xy.shape[1]):
            running = running + delta_xy[:, step]
            outputs.append(running)
            if (step + 1) % self._hybrid_detach_window_size == 0:
                running = running.detach()
        return torch.stack(outputs, dim=1)

    def _build_scene_tokens(
        self,
        keyval: torch.Tensor,
        bev_feature: torch.Tensor,
        status_encoding: torch.Tensor,
    ) -> torch.Tensor:
        """
        scene tokens = keyval + pooled bev token + status token
        """
        bev_global = bev_feature.mean(dim=(-2, -1))  # [B, C]

        if bev_global.shape[-1] != self._d_model:
            raise RuntimeError(
                f"Unexpected BEV channel dim: got {bev_global.shape[-1]}, expected {self._d_model}."
            )

        bev_global = self._bev_pool_proj(bev_global)[:, None]  # [B,1,C]
        scene_tokens = torch.cat([keyval, bev_global, status_encoding], dim=1)
        return scene_tokens

    def _decode_trajectory(
        self,
        ego_query: torch.Tensor,
        agents_query: torch.Tensor,
        bev_feature: torch.Tensor,
        bev_spatial_shape,
        status_encoding: torch.Tensor,
        keyval: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        one-step drifting decode with deep scene conditioning
        """
        batch_size = ego_query.shape[0]

        traj_tokens = self._traj_query.repeat(batch_size, 1, 1) + self._traj_pos_embed
        scene_tokens = self._build_scene_tokens(keyval, bev_feature, status_encoding)

        init_traj = self._init_traj_head(traj_tokens)
        init_traj[..., 2:4] = F.normalize(init_traj[..., 2:4], dim=-1)

        traj_feature, traj_list = self._decoder(
            traj_feature=traj_tokens,
            init_traj_points=self._points_from_increment(init_traj),
            bev_feature=bev_feature,
            bev_spatial_shape=bev_spatial_shape,
            scene_tokens=scene_tokens,
            agents_query=agents_query,
            ego_query=ego_query,
            traj_points_fn=self._points_from_increment,
        )

        traj_norm = traj_list[-1]
        traj = self._increment_to_trajectory(traj_norm)

        return {
            "trajectory": traj,
            "trajectory_norm": traj_norm,
            "trajectory_latent": traj_feature,
            "trajectory_all_layers": traj_list,
        }

    def _compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        gt_traj = targets["trajectory"]
        gt_norm = self._normalize_traj(self._trajectory_to_increment(gt_traj))
        pred_norm = predictions["trajectory_norm"]

        loss_ego_rec = F.l1_loss(pred_norm, gt_norm) * self._rec_weight
        if self._use_feature_drift:
            loss_drift = drifting_loss_in_feature_space(
                pred_norm,
                gt_norm,
                self._traj_feature_encoder,
                temp=self._drift_temp,
                drift_weight=self._drift_weight,
            )
        else:
            loss_drift = drifting_loss(
                pred_norm,
                gt_norm,
                temp=self._drift_temp,
                drift_weight=self._drift_weight,
            )

        pred_increment = self._inverse_normalize_traj(pred_norm)
        pred_xy = self._detached_integral(pred_increment[..., :2])
        loss_hybrid = torch.sum((pred_xy - gt_traj[..., :2]) ** 2, dim=-1).mean()
        total_loss = loss_ego_rec + loss_drift

        return {
            "trajectory_loss": total_loss,
            "trajectory_hybrid_loss": loss_hybrid,
            "trajectory_loss_dict": {
                "trajectory_loss_rec": loss_ego_rec,
                "trajectory_loss_drift": loss_drift,
                "trajectory_loss_hybrid": loss_hybrid,
            },
        }

    def forward(
        self,
        ego_query: torch.Tensor,
        agents_query: torch.Tensor,
        bev_feature: torch.Tensor,
        bev_spatial_shape,
        status_encoding: torch.Tensor,
        keyval: torch.Tensor,
        targets: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        pred = self._decode_trajectory(
            ego_query=ego_query,
            agents_query=agents_query,
            bev_feature=bev_feature,
            bev_spatial_shape=bev_spatial_shape,
            status_encoding=status_encoding,
            keyval=keyval,
        )

        output = {
            "trajectory": pred["trajectory"],
            "trajectory_norm": pred["trajectory_norm"],
        }

        if self.training and targets is not None:
            loss_dict = self._compute_loss(pred, targets)
            output.update(loss_dict)

        return output