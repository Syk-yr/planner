import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import Mlp

from typing import List, Tuple, Optional,Sequence, Any
import math

from hdp_nuplan.utils.normalizer import ObservationNormalizer, StateNormalizer
from hdp_nuplan.model.module.dit import DiTBlock, FinalLayer, DriftSegJointBlock, PostFusion, RouteEncoder
from hdp_nuplan.model.drift_utils.drift import *
from hdp_nuplan.model.module.utils import *
from hdp_nuplan.model.drift_utils.draw import *


class BaseDecoder(nn.Module):

    def __init__(self, config):
        super().__init__()

        self._future_len = config.future_len
        self._state_normalizer: StateNormalizer = config.state_normalizer
        self._observation_normalizer: ObservationNormalizer = config.observation_normalizer

        # loss configs
        self.drift_temp = getattr(config, "drift_temp", 0.05)
        self.rec_weight = getattr(config, "rec_weight", 1.0)
        self.drift_weight = getattr(config, "drift_weight", 0.2)
        self.use_feature_drift = getattr(config, "use_feature_drift", False)

        # multi-sample configs
        self.gen_per_label = int(getattr(config, "gen_per_label", 8))
        self.soft_bog_tau = float(getattr(config, "soft_bog_tau", 0.2))
        self.drift_rec_ratio = getattr(config, "drift_rec_ratio", None)

        # two-stage rec weighting
        self.rec_front_steps = int(getattr(config, "rec_front_steps", min(self._future_len, 30)))
        self.rec_tail_weight = float(getattr(config, "rec_tail_weight", 0.2))

        # reconstruction aggregation
        self.multi_rec_mode = getattr(config, "multi_rec_mode", "soft_bog")

        # official drift temperatures
        temperatures = getattr(config, "temperatures", [0.02, 0.05, 0.2])
        if not isinstance(temperatures, (list, tuple)):
            temperatures = [float(temperatures)]
        self.temperatures = tuple(float(t) for t in temperatures)

        # optional feature-space drift
        if self.use_feature_drift:
            self.traj_feature_encoder = TrajectoryFeatureEncoder(
                future_len=config.future_len,
                input_dim=4,
                hidden_dim=getattr(config, "drift_feature_hidden_dim", 256),
                out_dim=getattr(config, "drift_feature_dim", 256),
            )
        else:
            self.traj_feature_encoder = None

    # ------------------------------------------------------------------
    # shared builders / helpers
    # ------------------------------------------------------------------
    @staticmethod
    def build_route_encoder(config) -> nn.Module:
        return RouteEncoder(
            config.route_num,
            config.lane_len,
            drop_path_rate=config.encoder_drop_path_rate,
            hidden_dim=config.hidden_dim,
        )

    @staticmethod
    def _repeat_condition(x: torch.Tensor, repeat_n: int) -> torch.Tensor:
        """
        x: [B, ...] -> [B * repeat_n, ...]
        """
        return x.repeat_interleave(repeat_n, dim=0)

    @staticmethod
    def _extract_common_inputs(encoder_outputs, inputs):
        ego_neighbor_encoding = encoder_outputs["encoding"]   # [B, N, D]
        route_lanes = inputs["route_lanes"]                   # [B, P, V, D]
        ego_v = inputs["ego_current_state"][:, 4:6]          # [B, 2]
        return ego_neighbor_encoding, route_lanes, ego_v

    def _postprocess_prediction(self, pred_norm: torch.Tensor) -> torch.Tensor:
        """
        pred_norm: [..., T, 4], normalized incremental state
        return:    [..., T, 4], accumulated world trajectory
        """
        original_shape = pred_norm.shape
        pred_norm_flat = pred_norm.reshape(-1, original_shape[-2], 4)

        x0 = self._state_normalizer.inverse(pred_norm_flat)
        x0 = torch.cat(
            [
                torch.cumsum(x0[..., :2], dim=-2),
                x0[..., 2:],
            ],
            dim=-1,
        )

        return x0.reshape(*original_shape[:-2], original_shape[-2], 4)

    # ------------------------------------------------------------------
    # shared rec weighting
    # ------------------------------------------------------------------
    def _build_global_time_weights(
        self,
        global_t: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        global_t:
            arbitrary shape, values are global timestep indices.
            e.g.
              - Decoder:      [T]
              - SegDecoder2:  [P, L]

        rule:
            t < rec_front_steps  -> weight = 1.0
            else                 -> weight = rec_tail_weight

        normalized to mean=1
        """
        front = min(max(int(self.rec_front_steps), 0), self._future_len)

        w = torch.full(global_t.shape, float(self.rec_tail_weight), device=device, dtype=dtype)
        w = w.masked_fill(global_t < front, 1.0)
        w = w / w.mean().clamp_min(1e-6)
        return w

    def _get_multi_rec_weights(self, rec_all: torch.Tensor) -> torch.Tensor:
        """
        rec_all: [B, G]
        return:  [B, G]
        """
        if self.multi_rec_mode == "soft_bog":
            tau = max(float(self.soft_bog_tau), 1e-6)
            rec_logits = -rec_all / tau
            rec_weights = torch.softmax(rec_logits, dim=1).detach()
        else:  # "anchor_only"
            rec_weights = torch.zeros_like(rec_all)
            rec_weights[:, 0] = 1.0
        return rec_weights

    # ------------------------------------------------------------------
    # shared drift loss
    # ------------------------------------------------------------------
    def _compute_single_drift_loss(
        self,
        pred_full: torch.Tensor,
        gt_full: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_feature_drift:
            return drifting_loss_in_feature_space(
                pred_full,
                gt_full,
                self.traj_feature_encoder,
                temp=self.drift_temp,
                drift_weight=self.drift_weight,
            )
        return drifting_loss(
            pred_full,
            gt_full,
            temp=self.drift_temp,
            drift_weight=self.drift_weight,
        )

    def _compute_multi_drift_loss(
        self,
        pred_full_all: torch.Tensor,   # [B, G, T, 4]
        gt_full: torch.Tensor,         # [B, T, 4]
        loss_ego_rec: torch.Tensor,    # scalar
    ):
        B, G, T, D = pred_full_all.shape

        gen = pred_full_all.reshape(B, G, T * D)   # [B, G, S]
        pos = gt_full.reshape(B, 1, T * D)         # [B, 1, S]

        loss_drift_vec, drift_info = official_drift_loss(
            gen=gen,
            fixed_pos=pos,
            fixed_neg=None,
            weight_gen=None,
            weight_pos=None,
            weight_neg=None,
            R_list=self.temperatures,
        )

        if self.drift_rec_ratio is None:
            drift_weight = self.drift_weight
            loss_drift = loss_drift_vec.mean() * drift_weight
        else:
            raw_drift = loss_drift_vec.mean()
            target_ratio = float(self.drift_rec_ratio)
            base_weight = float(self.drift_weight)

            dynamic_weight = target_ratio * (
                loss_ego_rec.detach() / (raw_drift.detach() + 1e-8)
            )
            drift_weight = min(base_weight, float(dynamic_weight.item()))
            loss_drift = raw_drift * drift_weight

        return loss_drift, drift_weight, drift_info

    # ------------------------------------------------------------------
    # shared logging
    # ------------------------------------------------------------------
    @staticmethod
    def _append_drift_info(
        out: Dict[str, Any],
        drift_info: Optional[dict],
        device: torch.device,
    ) -> Dict[str, Any]:
        if not isinstance(drift_info, dict):
            return out

        for k, v in drift_info.items():
            if torch.is_tensor(v):
                out[f"drift_{k}"] = v if v.numel() == 1 else v.mean()
            else:
                out[f"drift_{k}"] = torch.tensor(float(v), device=device)
        return out

    def _build_multi_loss_output(
        self,
        *,
        loss: torch.Tensor,
        loss_ego_rec: torch.Tensor,
        loss_drift: torch.Tensor,
        drift_weight: float,
        rec_all: torch.Tensor,       # [B, G]
        drift_info: Optional[dict] = None,
        extra_logs: Optional[dict] = None,
    ) -> dict:
        best_rec = rec_all.min(dim=1)[0]
        anchor_rec = rec_all[:, 0]

        out = {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
            "loss_drift": loss_drift,
            "drift_weight": torch.tensor(drift_weight, device=loss.device),
            "rec_best_mean": best_rec.mean(),
            "rec_anchor_mean": anchor_rec.mean(),
            "rec_gap_mean": (anchor_rec - best_rec).mean(),
            "multi_rec_mode": self.multi_rec_mode,
        }

        if extra_logs is not None:
            out.update(extra_logs)

        out = self._append_drift_info(out, drift_info, device=loss.device)
        return out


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



class Decoder(BaseDecoder):
    def __init__(self, config):
        super().__init__(config)

        self.drift_net = DriftTransformer(
            route_encoder=self.build_route_encoder(config),
            depth=config.decoder_depth,
            output_dim=4,
            hidden_dim=config.hidden_dim,
            heads=config.num_heads,
            dropout=config.decoder_drop_path_rate,
            future_length=config.future_len,
            latent_dim=4,
        )
        self.idx = 0

    def _build_time_weights(self, T: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        global_t = torch.arange(T, device=device, dtype=torch.long)
        return self._build_global_time_weights(global_t, device=device, dtype=dtype)

    def _time_weighted_l1(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        assert pred.shape == target.shape
        T = pred.shape[-2]
        w = self._build_time_weights(T, pred.device, pred.dtype).view(1, T, 1)
        return ((pred - target).abs() * w).mean()

    def _time_weighted_l1_matrix(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        assert pred.shape == target.shape
        T = pred.shape[-2]
        w = self._build_time_weights(T, pred.device, pred.dtype).view(1, 1, T, 1)
        return ((pred - target).abs() * w).mean(dim=(2, 3))

    def _compute_train_loss(self, pred_norm: torch.Tensor, gt_norm: torch.Tensor) -> dict:
        loss_ego_rec = self._time_weighted_l1(pred_norm, gt_norm) * self.rec_weight
        loss_drift = self._compute_single_drift_loss(pred_norm, gt_norm)
        loss = loss_ego_rec + loss_drift

        return {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
            "loss_drift": loss_drift,
        }

    def _compute_train_loss_multi(self, pred_all: torch.Tensor, gt_norm: torch.Tensor) -> dict:
        B, G, T, D = pred_all.shape
        assert G == self.gen_per_label, f"Expected G={self.gen_per_label}, got {G}"

        gt_expand = gt_norm[:, None].expand_as(pred_all)
        rec_all = self._time_weighted_l1_matrix(pred_all, gt_expand)  # [B, G]

        rec_weights = self._get_multi_rec_weights(rec_all)
        loss_ego_rec = (rec_weights * rec_all).sum(dim=1).mean() * self.rec_weight

        loss_drift, drift_weight, drift_info = self._compute_multi_drift_loss(
            pred_full_all=pred_all,
            gt_full=gt_norm,
            loss_ego_rec=loss_ego_rec,
        )

        loss = loss_ego_rec + loss_drift

        return self._build_multi_loss_output(
            loss=loss,
            loss_ego_rec=loss_ego_rec,
            loss_drift=loss_drift,
            drift_weight=drift_weight,
            rec_all=rec_all,
            drift_info=drift_info,
        )

    def forward(self, encoder_outputs, inputs):
        """
        Train:
            inputs["sampled_trajectories"]: [B, T, 4]
            normalized incremental target

        Infer:
            sample z once and run one forward pass
        """
        ego_neighbor_encoding = encoder_outputs["encoding"]   # [B, N, D]
        B = ego_neighbor_encoding.shape[0]
        route_lanes = inputs["route_lanes"]                   # [B, P, V, D]
        ego_v = inputs["ego_current_state"][:, 4:6]          # [B, 2]
        G = self.gen_per_label
        device = ego_neighbor_encoding.device
        dtype = ego_neighbor_encoding.dtype

        if self.training:
            gt_traj = inputs["sampled_trajectories"]         # [B, T, 4]
            if G > 1:
                T = gt_traj.shape[1]
                # same-condition multi-sample generation
                z = torch.randn(B * G, T, 4, device=device, dtype=dtype,) # * 0.1

                enc_rep = self._repeat_condition(ego_neighbor_encoding, G)
                route_rep = self._repeat_condition(route_lanes, G)
                ego_v_rep = self._repeat_condition(ego_v, G)

                pred_all = self.drift_net(
                    z,
                    enc_rep,
                    route_rep,
                    ego_v_rep,
                ).reshape(B, G, T, 4)

                loss_dict = self._compute_train_loss_multi(pred_all, gt_traj)

                # keep old training interface compatible
                return {
                    "prediction": pred_all[:, 0],     # anchor branch
                    "prediction_all": pred_all,       # optional debug/log
                    "target": gt_traj,
                    **loss_dict,
                }
            z = torch.randn_like(gt_traj) # * 0.1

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
            if G > 1:
                z = torch.randn(B * G, self._future_len, 4, device=device, dtype=dtype,)

                enc_rep = ego_neighbor_encoding.repeat_interleave(G, dim=0)
                route_rep = route_lanes.repeat_interleave(G, dim=0)
                ego_v_rep = ego_v.repeat_interleave(G, dim=0)

                pred_all = self.drift_net(
                    z,
                    enc_rep,
                    route_rep,
                    ego_v_rep,
                ).reshape(B, G, self._future_len, 4)

                pred_world_all = self._postprocess_prediction(pred_all)   # [B, K, T, 4]

                scores, score_dict = rerank_candidates(pred_world_all, inputs)
                best_idx = scores.argmin(dim=1)                           # [B]

                batch_idx = torch.arange(B, device=best_idx.device)
                pred_best = pred_world_all[batch_idx, best_idx]          # [B, T, 4]
                
                outputs = {
                    "prediction": pred_best,
                    "prediction_all": pred_world_all,
                    "candidate_scores": scores,
                    "best_idx": best_idx,
                    **score_dict,
                }
                self.idx = draw(inputs, outputs, self.idx)
                return outputs

            z = torch.randn(B, self._future_len, 4, device=device) # * 0.1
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


class SegDecoder2(BaseDecoder):
    def __init__(self, config):
        super().__init__(config)

        self.action_len = getattr(config, "action_len", 20)
        self.action_overlap = getattr(config, "action_overlap", 10)
        self.consistency_weight = getattr(config, "consistency_weight", 0.1)
        self.assemble_method = getattr(config, "assemble_method", "linear")

        self.segment_starts = build_segment_starts(
            future_len=self._future_len,
            action_len=self.action_len,
            action_overlap=self.action_overlap,
        )
        self.num_segments = len(self.segment_starts)

        self.drift_net = DriftTransformerSeg2(
            route_encoder=self.build_route_encoder(config),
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
        self.idx = 0

    @staticmethod
    def _repeat_condition(x: torch.Tensor, repeat_n: int) -> torch.Tensor:
        return x.repeat_interleave(repeat_n, dim=0)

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

    def _segment_consistency_matrix(self, pred_segments: torch.Tensor) -> torch.Tensor:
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

        out = pred_segments.new_zeros(B, G) if len(losses) == 0 else torch.stack(losses, dim=0).mean(dim=0)
        return out[:, 0] if squeeze_g else out

    def _build_time_weights(self, P: int, L: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        starts = torch.as_tensor(self.segment_starts[:P], device=device, dtype=torch.long)
        offsets = torch.arange(L, device=device, dtype=torch.long)
        global_t = starts[:, None] + offsets[None, :]     # [P, L]

        w = self._build_global_time_weights(global_t, device=device, dtype=dtype)  # [P, L]
        return w.unsqueeze(-1)  # [P, L, 1]

    def _time_weighted_l1(self, pred_segments: torch.Tensor, gt_segments: torch.Tensor) -> torch.Tensor:
        assert pred_segments.shape == gt_segments.shape
        _, P, L, _ = pred_segments.shape
        w = self._build_time_weights(P, L, pred_segments.device, pred_segments.dtype)
        return ((pred_segments - gt_segments).abs() * w[None]).mean()

    def _time_weighted_l1_matrix(self, pred_segments_all: torch.Tensor, gt_segments: torch.Tensor) -> torch.Tensor:
        B, G, P, L, D = pred_segments_all.shape
        gt_expand = gt_segments[:, None].expand_as(pred_segments_all)
        w = self._build_time_weights(P, L, pred_segments_all.device, pred_segments_all.dtype)
        return ((pred_segments_all - gt_expand).abs() * w[None, None]).mean(dim=(2, 3, 4))

    def _compute_train_loss(
        self,
        pred_segments: torch.Tensor,
        gt_segments: torch.Tensor,
        pred_full: torch.Tensor,
        gt_full: torch.Tensor,
    ) -> dict:
        loss_ego_rec = self._time_weighted_l1(pred_segments, gt_segments) * self.rec_weight
        loss_drift = self._compute_single_drift_loss(pred_full, gt_full)
        loss_consistency = self._segment_consistency_matrix(pred_segments).mean()

        loss = loss_ego_rec + loss_drift + self.consistency_weight * loss_consistency
        return {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
            "loss_drift": loss_drift,
            "loss_consistency": loss_consistency,
        }

    def _compute_train_loss_multi(
        self,
        pred_segments_all: torch.Tensor,
        gt_segments: torch.Tensor,
        pred_full_all: torch.Tensor,
        gt_full: torch.Tensor,
    ) -> dict:
        B, G, P, L, D = pred_segments_all.shape
        assert G == self.gen_per_label, f"Expected G={self.gen_per_label}, got {G}"

        rec_all = self._time_weighted_l1_matrix(pred_segments_all, gt_segments)  # [B, G]
        rec_weights = self._get_multi_rec_weights(rec_all)
        loss_ego_rec = (rec_weights * rec_all).sum(dim=1).mean() * self.rec_weight

        consistency_all = self._segment_consistency_matrix(pred_segments_all)  # [B, G]
        loss_consistency = (rec_weights * consistency_all).sum(dim=1).mean()

        loss_drift, drift_weight, drift_info = self._compute_multi_drift_loss(
            pred_full_all=pred_full_all,
            gt_full=gt_full,
            loss_ego_rec=loss_ego_rec,
        )

        loss = loss_ego_rec + loss_drift + self.consistency_weight * loss_consistency

        return self._build_multi_loss_output(
            loss=loss,
            loss_ego_rec=loss_ego_rec,
            loss_drift=loss_drift,
            drift_weight=drift_weight,
            rec_all=rec_all,
            drift_info=drift_info,
            extra_logs={
                "loss_consistency": loss_consistency,
            },
        )

    def forward(self, encoder_outputs, inputs):
        ego_neighbor_encoding = encoder_outputs["encoding"]   # [B, N, H]
        B = ego_neighbor_encoding.shape[0]
        route_lanes = inputs["route_lanes"]
        ego_v = inputs["ego_current_state"][:, 4:6]
        G = self.gen_per_label
        P = self.num_segments
        L = self.action_len
        device = ego_neighbor_encoding.device
        dtype = ego_neighbor_encoding.dtype

        if self.training:
            gt_full = inputs["sampled_trajectories"]  # [B, T, 4]
            gt_segments, _ = segmentize_trajectory(gt_full,  self.action_len, self.action_overlap, )  # [B, P, L, 4]

            if G > 1:
                z = torch.randn(B * G, P, L, 4, device=device, dtype=dtype,) # * 0.1

                enc_rep = self._repeat_condition(ego_neighbor_encoding, G)
                route_rep = self._repeat_condition(route_lanes, G)
                ego_v_rep = self._repeat_condition(ego_v, G)

                pred_segments_all = self.drift_net(
                    z_seg=z,
                    cross_c=enc_rep,
                    route_lanes=route_rep,
                    ego_current_states=ego_v_rep,
                ).reshape(B, G, P, L, 4)

                pred_full_all = self._assemble_prediction(
                    pred_segments_all.reshape(B * G, P, L, 4)
                ).reshape(B, G, self._future_len, 4)

                loss_dict = self._compute_train_loss_multi(
                    pred_segments_all=pred_segments_all,
                    gt_segments=gt_segments,
                    pred_full_all=pred_full_all,
                    gt_full=gt_full,
                )

                return {
                    "prediction": pred_full_all[:, 0],               # anchor branch for compatibility
                    "prediction_segments": pred_segments_all[:, 0],  # anchor branch for compatibility
                    "prediction_all": pred_full_all,                 # [B, G, T, 4]
                    "prediction_segments_all": pred_segments_all,    # [B, G, P, L, 4]
                    "target": gt_full,
                    "target_segments": gt_segments,
                    **loss_dict,
                }

            # single-sample path
            z = torch.randn_like(gt_segments) # * 0.1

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
            if self.gen_per_label > 1:
                z = torch.randn(B * G, P, L, 4, device=device, dtype=dtype,) # * 0.1

                enc_rep = self._repeat_condition(ego_neighbor_encoding, G)
                route_rep = self._repeat_condition(route_lanes, G)
                ego_v_rep = self._repeat_condition(ego_v, G)

                pred_segments_all = self.drift_net(
                    z_seg=z,
                    cross_c=enc_rep,
                    route_lanes=route_rep,
                    ego_current_states=ego_v_rep,
                ).reshape(B, G, P, L, 4)

                pred_full_all = self._assemble_prediction(
                    pred_segments_all.reshape(B * G, P, L, 4)
                ).reshape(B, G, self._future_len, 4)

                scores, score_dict = rerank_candidates(pred_full_all, inputs)
                best_idx = scores.argmin(dim=1)                           # [B]

                batch_idx = torch.arange(B, device=best_idx.device)
                pred_best = pred_full_all[batch_idx, best_idx]          # [B, T, 4]
                
                outputs = {
                    "prediction": pred_best,
                    "prediction_all": pred_full_all,
                    "candidate_scores": scores,
                    "best_idx": best_idx,
                    **score_dict,
                }
                self.idx = draw(inputs, outputs, self.idx)
                return outputs

            z = torch.randn(B, self.num_segments, self.action_len, 4, device=device, dtype=dtype,) # * 0.1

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


class AnchorConditionedDriftTransformer(nn.Module):
    """
    DiffusionDrive-inspired but drift-native decoder core.

    Key ideas:
    1) anchored noisy initialization
    2) anchor-conditioned trajectory refinement
    3) cascade-like two-stage refinement
    4) per-candidate score head
    """
    def __init__(
        self,
        route_encoder: nn.Module,
        depth: int,
        future_length: int,
        state_dim: int = 4,
        hidden_dim: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        mlp_ratio: float = 4.0,
        use_ego_cond: bool = True,
        num_refine_steps: int = 2,
    ):
        super().__init__()
        self.future_length = future_length
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.use_ego_cond = use_ego_cond
        self.num_refine_steps = num_refine_steps

        self.route_encoder = route_encoder

        # noisy traj -> token
        self.preproj = Mlp(
            in_features=state_dim,
            hidden_features=max(512, hidden_dim * 2),
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )

        # anchor traj -> global anchor condition
        self.anchor_proj = nn.Sequential(
            nn.Linear(future_length * state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        if self.use_ego_cond:
            self.ego_state_proj = nn.Sequential(
                nn.Linear(2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.ego_state_proj = None

        self.step_embedding = nn.Embedding(future_length, hidden_dim)

        # stage-1 blocks
        self.blocks_stage1 = nn.ModuleList([
            DiTBlock(hidden_dim, heads, dropout, mlp_ratio)
            for _ in range(depth)
        ])
        self.final_stage1 = FinalLayer(hidden_dim, state_dim)

        # stage-2 blocks (cascade refinement)
        self.blocks_stage2 = nn.ModuleList([
            DiTBlock(hidden_dim, heads, dropout, mlp_ratio)
            for _ in range(depth)
        ])
        self.final_stage2 = FinalLayer(hidden_dim, state_dim)

        # route / scene condition fusion
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # candidate confidence / selector head
        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def _run_stage(
        self,
        traj_in: torch.Tensor,          # [B', T, 4]
        anchor_feat: torch.Tensor,      # [B', H]
        cross_c: torch.Tensor,          # [B', N, H]
        y: torch.Tensor,                # [B', H]
        blocks: nn.ModuleList,
        final_layer: nn.Module,
    ):
        Bp, T, _ = traj_in.shape

        x = self.preproj(traj_in)  # [B', T, H]

        step_ids = torch.arange(T, device=traj_in.device)
        step_emb = self.step_embedding(step_ids)[None, :, :].expand(Bp, -1, -1)

        x = x + step_emb + anchor_feat[:, None, :]

        for block in blocks:
            x = block(x, cross_c, y)

        delta = final_layer(x, y)   # [B', T, 4]
        return x, delta

    def forward(
        self,
        noisy_anchor_traj: torch.Tensor,   # [B', T, 4]
        anchor_traj: torch.Tensor,         # [B', T, 4]
        cross_c: torch.Tensor,             # [B', N, H]
        route_lanes: torch.Tensor,         # [B', P, V, D]
        ego_current_states: torch.Tensor,  # [B', 2]
    ):
        route_encoding = self.route_encoder(route_lanes)  # [B', H]

        anchor_feat = self.anchor_proj(anchor_traj.reshape(anchor_traj.shape[0], -1))  # [B', H]

        if self.use_ego_cond:
            ego_feat = self.ego_state_proj(ego_current_states)
            y = self.cond_proj(route_encoding + 0.1 * ego_feat + 0.1 * anchor_feat)
        else:
            y = self.cond_proj(route_encoding + 0.1 * anchor_feat)

        # stage-1: predict residual from anchor
        h1, delta1 = self._run_stage(
            traj_in=noisy_anchor_traj,
            anchor_feat=anchor_feat,
            cross_c=cross_c,
            y=y,
            blocks=self.blocks_stage1,
            final_layer=self.final_stage1,
        )
        pred1 = anchor_traj + delta1

        # stage-2: cascade refinement
        if self.num_refine_steps > 1:
            h2, delta2 = self._run_stage(
                traj_in=pred1,
                anchor_feat=anchor_feat,
                cross_c=cross_c,
                y=y,
                blocks=self.blocks_stage2,
                final_layer=self.final_stage2,
            )
            pred2 = pred1 + delta2
            final_hidden = h2
            pred = pred2
        else:
            final_hidden = h1
            pred = pred1

        pooled = final_hidden.mean(dim=1)   # [B', H]
        score = self.score_head(torch.cat([pooled, anchor_feat], dim=-1)).squeeze(-1)  # [B']

        return pred, score


class AnchorDriftTransformer(nn.Module):
    """
    Lightweight anchor-conditioned drift generator.

    Differences from the heavier version:
    - only ONE shared transformer stack
    - only ONE final layer
    - multi-step refinement shares the same weights
    - tiny anchor descriptor projection instead of large anchor MLP
    """
    def __init__(
        self,
        route_encoder: nn.Module,
        depth: int,
        future_length: int,
        state_dim: int = 4,
        hidden_dim: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        mlp_ratio: float = 4.0,
        use_ego_cond: bool = True,
        num_refine_steps: int = 1,
        anchor_desc_dim: int = 8,
    ):
        super().__init__()
        self.future_length = future_length
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.use_ego_cond = use_ego_cond
        self.num_refine_steps = num_refine_steps

        self.route_encoder = route_encoder

        # noisy anchor traj -> token
        self.preproj = Mlp(
            in_features=state_dim,
            hidden_features=max(512, hidden_dim * 2),
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )

        # tiny anchor descriptor -> hidden
        self.anchor_desc_proj = nn.Linear(anchor_desc_dim, hidden_dim)

        if self.use_ego_cond:
            self.ego_state_proj = nn.Linear(2, hidden_dim)
        else:
            self.ego_state_proj = None

        self.step_embedding = nn.Embedding(future_length, hidden_dim)

        # only ONE shared stack
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, heads, dropout, mlp_ratio)
            for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_dim, state_dim)

        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def _run_once(
        self,
        traj_in: torch.Tensor,         # [B', T, 4]
        anchor_desc_emb: torch.Tensor, # [B', H]
        cross_c: torch.Tensor,         # [B', N, H]
        y: torch.Tensor,               # [B', H]
    ):
        Bp, T, _ = traj_in.shape

        x = self.preproj(traj_in)  # [B', T, H]

        step_ids = torch.arange(T, device=traj_in.device)
        step_emb = self.step_embedding(step_ids)[None, :, :].expand(Bp, -1, -1)

        x = x + step_emb + anchor_desc_emb[:, None, :]

        for block in self.blocks:
            x = block(x, cross_c, y)

        delta = self.final_layer(x, y)   # [B', T, 4]
        return x, delta

    def forward(
        self,
        noisy_anchor_traj: torch.Tensor,   # [B', T, 4]
        anchor_traj_norm: torch.Tensor,    # [B', T, 4]
        anchor_desc: torch.Tensor,         # [B', 8]
        cross_c: torch.Tensor,             # [B', N, H]
        route_lanes: torch.Tensor,         # [B', P, V, D]
        ego_current_states: torch.Tensor,  # [B', 2]
    ):
        route_encoding = self.route_encoder(route_lanes)  # [B', H]
        anchor_desc_emb = self.anchor_desc_proj(anchor_desc)  # [B', H]

        if self.use_ego_cond:
            ego_feat = self.ego_state_proj(ego_current_states)
            y = self.cond_proj(route_encoding + 0.1 * ego_feat + 0.1 * anchor_desc_emb)
        else:
            y = self.cond_proj(route_encoding + 0.1 * anchor_desc_emb)

        # first refinement
        h1, delta1 = self._run_once(
            traj_in=noisy_anchor_traj,
            anchor_desc_emb=anchor_desc_emb,
            cross_c=cross_c,
            y=y,
        )
        pred1 = anchor_traj_norm + delta1

        # shared-weight refinement
        pred = pred1
        h_last = h1
        for _ in range(max(0, self.num_refine_steps - 1)):
            h_last, delta = self._run_once(
                traj_in=pred,
                anchor_desc_emb=anchor_desc_emb,
                cross_c=cross_c,
                y=y,
            )
            pred = pred + delta

        sample_feat = h_last.mean(dim=1)   # [B', H]
        return pred1, pred, sample_feat


class AnchorDriftDecoder(nn.Module):
    """
    Lightweight corrected AnchorDriftDecoder.

    Design goals:
    - much lower extra params than the earlier anchor version
    - no heavy anchor/sample/scorer MLP stacks
    - positive anchor assigned from GT-anchor distance
    - best sample chosen only within positive anchor
    - drift only applied inside the positive anchor
    - no PDM score required
    """

    def __init__(self, config):
        super().__init__()

        self._future_len = config.future_len
        self._state_normalizer: StateNormalizer = config.state_normalizer
        self._observation_normalizer: ObservationNormalizer = config.observation_normalizer

        self.num_anchors = int(getattr(config, "num_anchors", 32))
        self.samples_per_anchor = int(getattr(config, "samples_per_anchor", 2))
        self.num_refine_steps = int(getattr(config, "num_refine_steps", 1))

        anchor_noise_levels = getattr(config, "anchor_noise_levels", [0.02, 0.05, 0.10])
        if not isinstance(anchor_noise_levels, (list, tuple)):
            anchor_noise_levels = [float(anchor_noise_levels)]
        self.anchor_noise_levels = [float(x) for x in anchor_noise_levels]

        self.rec_weight = float(getattr(config, "rec_weight", 1.0))
        self.anchor_cls_weight = float(getattr(config, "anchor_cls_weight", 1.0))
        self.score_weight = float(getattr(config, "score_weight", 0.5))
        self.drift_weight = float(getattr(config, "drift_weight", 0.05))
        self.stage1_aux_weight = float(getattr(config, "stage1_aux_weight", 0.5))

        temperatures = getattr(config, "temperatures", [0.02, 0.05, 0.2])
        if not isinstance(temperatures, (list, tuple)):
            temperatures = [float(temperatures)]
        self.temperatures = tuple(float(t) for t in temperatures)

        anchor_path = getattr(config, "anchor_path", None)
        if anchor_path is None:
            raise ValueError("AnchorDriftDecoder requires config.anchor_path")

        payload = torch.load(anchor_path, map_location="cpu")

        if isinstance(payload, dict):
            if "anchors" not in payload:
                raise ValueError(f"'anchors' not found in anchor payload: {anchor_path}")
            anchor_bank_norm = payload["anchors"]   # [K, T, 4]
            anchor_bank_xy = payload.get("anchors_xy_cum", None)
            state_mean = payload.get("state_mean", torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32))
            state_std = payload.get("state_std", torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float32))
        else:
            anchor_bank_norm = payload
            anchor_bank_xy = None
            state_mean = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
            state_std = torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float32)

        anchor_bank_norm = torch.as_tensor(anchor_bank_norm, dtype=torch.float32)
        state_mean = torch.as_tensor(state_mean, dtype=torch.float32)
        state_std = torch.as_tensor(state_std, dtype=torch.float32)

        assert anchor_bank_norm.ndim == 3, f"anchor_bank_norm must be [K, T, 4], got {anchor_bank_norm.shape}"
        assert anchor_bank_norm.shape[1] == self._future_len, \
            f"anchor future length mismatch: {anchor_bank_norm.shape[1]} vs {self._future_len}"
        assert anchor_bank_norm.shape[2] == 4, \
            f"anchor state dim must be 4, got {anchor_bank_norm.shape[2]}"

        if anchor_bank_norm.shape[0] < self.num_anchors:
            raise ValueError(
                f"anchor bank only has {anchor_bank_norm.shape[0]} anchors, but num_anchors={self.num_anchors}"
            )

        anchor_bank_norm = anchor_bank_norm[:self.num_anchors].clone()

        self.register_buffer("anchor_state_mean", state_mean.view(1, 1, 4), persistent=False)
        self.register_buffer("anchor_state_std", state_std.view(1, 1, 4), persistent=False)

        if anchor_bank_xy is None:
            anchor_bank_xy = self._norm_inc_to_cum_xy_static(anchor_bank_norm, state_mean, state_std)
        else:
            anchor_bank_xy = torch.as_tensor(anchor_bank_xy, dtype=torch.float32)[:self.num_anchors].clone()

        # precompute lightweight anchor descriptors (buffer, no trainable params)
        anchor_desc = self._build_anchor_descriptors(anchor_bank_xy)  # [K, 8]

        self.register_buffer("anchor_bank_norm", anchor_bank_norm, persistent=False)  # [K, T, 4]
        self.register_buffer("anchor_bank_xy", anchor_bank_xy, persistent=False)      # [K, T, 2]
        self.register_buffer("anchor_desc", anchor_desc, persistent=False)            # [K, 8]

        self.drift_net = AnchorDriftTransformer(
            route_encoder=RouteEncoder(
                config.route_num,
                config.lane_len,
                drop_path_rate=config.encoder_drop_path_rate,
                hidden_dim=config.hidden_dim,
            ),
            depth=config.decoder_depth,
            future_length=config.future_len,
            state_dim=4,
            hidden_dim=config.hidden_dim,
            heads=config.num_heads,
            dropout=config.decoder_drop_path_rate,
            use_ego_cond=getattr(config, "use_ego_cond", True),
            num_refine_steps=self.num_refine_steps,
            anchor_desc_dim=8,
        )

        H = config.hidden_dim

        # tiny projections only (very small parameter overhead)
        self.scene_to_desc = nn.Linear(H, 8)
        self.sample_to_desc = nn.Linear(H, 8)

    # ------------------------------------------------------------------
    # utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _norm_inc_to_cum_xy_static(
        traj_norm: torch.Tensor,      # [*, T, 4]
        state_mean: torch.Tensor,     # [4]
        state_std: torch.Tensor,      # [4]
    ) -> torch.Tensor:
        while state_mean.ndim < traj_norm.ndim:
            state_mean = state_mean.unsqueeze(0)
            state_std = state_std.unsqueeze(0)

        traj_inc = traj_norm * state_std + state_mean
        xy = torch.cumsum(traj_inc[..., :2], dim=-2)
        return xy

    def _norm_inc_to_cum_xy(self, traj_norm: torch.Tensor) -> torch.Tensor:
        return self._norm_inc_to_cum_xy_static(
            traj_norm,
            self.anchor_state_mean.view(-1),
            self.anchor_state_std.view(-1),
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

    def _build_anchor_descriptors(self, anchor_xy: torch.Tensor) -> torch.Tensor:
        """
        anchor_xy: [K, T, 2] cumulative xy
        returns:   [K, 8]
        descriptor dims:
          0 end_x
          1 end_y
          2 path_length
          3 delta_heading
          4 max_abs_y
          5 mean_abs_y
          6 straightness = end_x / path_length
          7 turn_strength = abs(delta_heading)
        """
        K, T, _ = anchor_xy.shape

        dx = anchor_xy[:, 1:, 0] - anchor_xy[:, :-1, 0]
        dy = anchor_xy[:, 1:, 1] - anchor_xy[:, :-1, 1]
        step_len = torch.sqrt(dx ** 2 + dy ** 2 + 1e-6)
        path_length = step_len.sum(dim=1)

        heading = torch.atan2(dy, dx)                     # [K, T-1]
        delta_heading = heading[:, -1] - heading[:, 0]
        delta_heading = (delta_heading + math.pi) % (2 * math.pi) - math.pi

        end_x = anchor_xy[:, -1, 0]
        end_y = anchor_xy[:, -1, 1]
        max_abs_y = anchor_xy[:, :, 1].abs().max(dim=1).values
        mean_abs_y = anchor_xy[:, :, 1].abs().mean(dim=1)
        straightness = end_x / (path_length + 1e-6)
        turn_strength = delta_heading.abs()

        desc = torch.stack(
            [end_x, end_y, path_length, delta_heading, max_abs_y, mean_abs_y, straightness, turn_strength],
            dim=-1
        )  # [K, 8]

        # normalize across anchor bank (buffer, not learnable)
        mean = desc.mean(dim=0, keepdim=True)
        std = desc.std(dim=0, keepdim=True).clamp_min(1e-6)
        desc = (desc - mean) / std
        return desc

    def _build_anchor_inputs(self, B: int, device, dtype):
        """
        Returns:
            anchor_traj_norm:  [B, K, M, T, 4]
            noisy_anchor_traj: [B, K, M, T, 4]
            anchor_desc:       [B, K, M, 8]
        """
        K, T, D = self.anchor_bank_norm.shape

        anchor_traj_norm = self.anchor_bank_norm.to(device=device, dtype=dtype)[None, :, None, :, :].expand(
            B, K, self.samples_per_anchor, T, D
        )
        anchor_desc = self.anchor_desc.to(device=device, dtype=dtype)[None, :, None, :].expand(
            B, K, self.samples_per_anchor, -1
        )

        noise_levels = torch.tensor(self.anchor_noise_levels, device=device, dtype=dtype)
        idx = torch.randint(
            low=0,
            high=len(self.anchor_noise_levels),
            size=(B, K, self.samples_per_anchor, 1, 1),
            device=device,
        )
        sigma = noise_levels[idx]
        noisy_anchor_traj = anchor_traj_norm + sigma * torch.randn_like(anchor_traj_norm)

        return anchor_traj_norm, noisy_anchor_traj, anchor_desc

    def _compute_anchor_logits(
        self,
        ego_neighbor_encoding: torch.Tensor,   # [B, N, H]
        route_lanes: torch.Tensor,             # [B, P, V, D]
    ) -> torch.Tensor:
        """
        Very lightweight anchor scoring:
        scene_desc · anchor_desc
        """
        B = ego_neighbor_encoding.shape[0]
        K = self.num_anchors

        scene_feat = ego_neighbor_encoding.mean(dim=1)               # [B, H]
        route_feat = self.drift_net.route_encoder(route_lanes)       # [B, H]
        scene_feat = scene_feat + 0.2 * route_feat

        scene_desc = self.scene_to_desc(scene_feat)                  # [B, 8]
        anchor_desc = self.anchor_desc.to(scene_desc.device, scene_desc.dtype)  # [K, 8]

        anchor_logits = (scene_desc[:, None, :] * anchor_desc[None, :, :]).sum(dim=-1) / math.sqrt(8.0)
        return anchor_logits                                         # [B, K]

    def _compute_sample_scores(
        self,
        sample_feat_all: torch.Tensor,         # [B, K, M, H]
        ego_neighbor_encoding: torch.Tensor,   # [B, N, H]
    ) -> torch.Tensor:
        """
        Very lightweight local sample scoring:
        sample_desc · (scene_desc + anchor_desc)
        """
        B, K, M, H = sample_feat_all.shape

        scene_feat = ego_neighbor_encoding.mean(dim=1)               # [B, H]
        scene_desc = self.scene_to_desc(scene_feat)                  # [B, 8]
        sample_desc = self.sample_to_desc(sample_feat_all)           # [B, K, M, 8]
        anchor_desc = self.anchor_desc.to(scene_desc.device, scene_desc.dtype)  # [K, 8]

        target_desc = scene_desc[:, None, None, :] + anchor_desc[None, :, None, :]   # [B, K, 1, 8]
        sample_scores = (sample_desc * target_desc).sum(dim=-1) / math.sqrt(8.0)     # [B, K, M]
        return sample_scores

    def _select_top1(
        self,
        pred_all: torch.Tensor,       # [B, K, M, T, 4]
        anchor_logits: torch.Tensor,  # [B, K]
        sample_scores: torch.Tensor,  # [B, K, M]
    ):
        B, K, M, T, D = pred_all.shape

        anchor_logp = F.log_softmax(anchor_logits, dim=-1)[:, :, None]   # [B, K, 1]
        if M > 1:
            sample_logp = F.log_softmax(sample_scores, dim=-1)            # [B, K, M]
        else:
            sample_logp = torch.zeros_like(sample_scores)

        joint_score = anchor_logp + sample_logp                           # [B, K, M]
        flat_score = joint_score.reshape(B, K * M)
        best_flat_idx = flat_score.argmax(dim=-1)                         # [B]

        flat_pred = pred_all.reshape(B, K * M, T, D)
        pred_top1 = flat_pred[torch.arange(B, device=pred_all.device), best_flat_idx]  # [B, T, 4]

        return pred_top1, joint_score, best_flat_idx

    def _compute_train_loss(
        self,
        pred_stage1_all: torch.Tensor,  # [B, K, M, T, 4]
        pred_stage2_all: torch.Tensor,  # [B, K, M, T, 4]
        anchor_logits: torch.Tensor,    # [B, K]
        sample_scores: torch.Tensor,    # [B, K, M]
        gt_traj: torch.Tensor,          # [B, T, 4]
    ):
        B, K, M, T, D = pred_stage2_all.shape
        device = pred_stage2_all.device

        # 1) positive anchor from GT-anchor distance in cumulative XY space
        with torch.no_grad():
            gt_xy = self._norm_inc_to_cum_xy(gt_traj)                                 # [B, T, 2]
            anchor_xy = self.anchor_bank_xy.to(device=device, dtype=gt_xy.dtype)      # [K, T, 2]
            anchor_dist = ((anchor_xy[None] - gt_xy[:, None]) ** 2).sum(dim=-1).sqrt().mean(dim=-1)  # [B, K]
            anchor_target = anchor_dist.argmin(dim=-1)  # [B]

        loss_anchor_cls = F.cross_entropy(anchor_logits, anchor_target) * self.anchor_cls_weight

        # 2) choose best sample only inside positive anchor
        pos_stage1 = pred_stage1_all[torch.arange(B, device=device), anchor_target]   # [B, M, T, 4]
        pos_stage2 = pred_stage2_all[torch.arange(B, device=device), anchor_target]   # [B, M, T, 4]

        with torch.no_grad():
            pos_xy = self._norm_inc_to_cum_xy(pos_stage2.reshape(B * M, T, D)).reshape(B, M, T, 2)
            gt_xy_rep = gt_xy[:, None, :, :]
            sample_dist = ((pos_xy - gt_xy_rep) ** 2).sum(dim=-1).sqrt().mean(dim=-1)  # [B, M]
            sample_target = sample_dist.argmin(dim=-1)

        best_stage1 = pos_stage1[torch.arange(B, device=device), sample_target]        # [B, T, 4]
        best_stage2 = pos_stage2[torch.arange(B, device=device), sample_target]        # [B, T, 4]

        # 3) stage-wise reconstruction
        loss_stage1 = F.l1_loss(best_stage1, gt_traj)
        loss_stage2 = F.l1_loss(best_stage2, gt_traj)
        loss_ego_rec = self.rec_weight * (self.stage1_aux_weight * loss_stage1 + loss_stage2)

        # 4) local sample ranking only inside positive anchor
        if M > 1:
            pos_scores = sample_scores[torch.arange(B, device=device), anchor_target]  # [B, M]
            loss_score = F.cross_entropy(pos_scores, sample_target) * self.score_weight
        else:
            loss_score = torch.zeros((), device=device, dtype=gt_traj.dtype)

        # 5) positive-anchor-only drift
        loss_drift_vec, drift_info = official_drift_loss(
            gen=pos_stage2.reshape(B, M, T * D),
            fixed_pos=gt_traj.reshape(B, 1, T * D),
            fixed_neg=None,
            weight_gen=None,
            weight_pos=None,
            weight_neg=None,
            R_list=self.temperatures,
        )
        loss_drift = loss_drift_vec.mean() * self.drift_weight

        loss = loss_anchor_cls + loss_ego_rec + loss_score + loss_drift

        out = {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
            "loss_drift": loss_drift,
            "loss_anchor_cls": loss_anchor_cls,
            "loss_score": loss_score,
            "loss_stage1_rec": loss_stage1.detach(),
            "loss_stage2_rec": loss_stage2.detach(),
        }

        if isinstance(drift_info, dict):
            for k, v in drift_info.items():
                if torch.is_tensor(v):
                    out[f"drift_{k}"] = v if v.numel() == 1 else v.mean()
                else:
                    out[f"drift_{k}"] = torch.tensor(float(v), device=device)

        return out

    def forward(self, encoder_outputs, inputs):
        ego_neighbor_encoding = encoder_outputs["encoding"]   # [B, N, H]
        B = ego_neighbor_encoding.shape[0]
        route_lanes = inputs["route_lanes"]                   # [B, P, V, D]
        ego_v = inputs["ego_current_state"][:, 4:6]          # [B, 2]

        anchor_traj_norm, noisy_anchor_traj, anchor_desc = self._build_anchor_inputs(
            B=B,
            device=ego_neighbor_encoding.device,
            dtype=ego_neighbor_encoding.dtype,
        )  # [B, K, M, T, 4], [B, K, M, T, 4], [B, K, M, 8]

        B0, K, M, T, D = anchor_traj_norm.shape
        C = K * M

        anchor_flat = anchor_traj_norm.reshape(B0 * C, T, D)
        noisy_flat = noisy_anchor_traj.reshape(B0 * C, T, D)
        anchor_desc_flat = anchor_desc.reshape(B0 * C, -1)

        enc_rep = ego_neighbor_encoding.repeat_interleave(C, dim=0)
        route_rep = route_lanes.repeat_interleave(C, dim=0)
        ego_rep = ego_v.repeat_interleave(C, dim=0)

        pred_stage1_flat, pred_stage2_flat, sample_feat_flat = self.drift_net(
            noisy_anchor_traj=noisy_flat,
            anchor_traj_norm=anchor_flat,
            anchor_desc=anchor_desc_flat,
            cross_c=enc_rep,
            route_lanes=route_rep,
            ego_current_states=ego_rep,
        )

        pred_stage1_all = pred_stage1_flat.reshape(B0, K, M, T, D)
        pred_stage2_all = pred_stage2_flat.reshape(B0, K, M, T, D)
        sample_feat_all = sample_feat_flat.reshape(B0, K, M, -1)

        anchor_logits = self._compute_anchor_logits(
            ego_neighbor_encoding=ego_neighbor_encoding,
            route_lanes=route_lanes,
        )  # [B, K]

        sample_scores = self._compute_sample_scores(
            sample_feat_all=sample_feat_all,
            ego_neighbor_encoding=ego_neighbor_encoding,
        )  # [B, K, M]

        pred_top1_norm, joint_score, best_flat_idx = self._select_top1(
            pred_all=pred_stage2_all,
            anchor_logits=anchor_logits,
            sample_scores=sample_scores,
        )

        if self.training:
            gt_traj = inputs["sampled_trajectories"]   # [B, T, 4]
            loss_dict = self._compute_train_loss(
                pred_stage1_all=pred_stage1_all,
                pred_stage2_all=pred_stage2_all,
                anchor_logits=anchor_logits,
                sample_scores=sample_scores,
                gt_traj=gt_traj,
            )

            return {
                "prediction": pred_top1_norm,          # top1 normalized
                "prediction_all": pred_stage2_all,     # [B, K, M, T, 4]
                "prediction_stage1_all": pred_stage1_all,
                "anchor_logits": anchor_logits,        # [B, K]
                "sample_scores": sample_scores,        # [B, K, M]
                "joint_scores": joint_score,           # [B, K, M]
                "best_idx": best_flat_idx,
                "target": gt_traj,
                **loss_dict,
            }

        pred_top1_world = self._postprocess_prediction(pred_top1_norm)

        return {
            "prediction": pred_top1_world,
            "prediction_norm": pred_top1_norm,
            "prediction_all_norm": pred_stage2_all,
            "anchor_logits": anchor_logits,
            "sample_scores": sample_scores,
            "joint_scores": joint_score,
            "best_idx": best_flat_idx,
        }