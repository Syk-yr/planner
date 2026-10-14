import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import Mlp

from typing import List, Tuple, Optional,Sequence, Any,Dict
import math

from hdp_nuplan.utils.normalizer import ObservationNormalizer, StateNormalizer
from hdp_nuplan.model.module.dit import DiTBlock, FinalLayer, DriftSegJointBlock, PostFusion, RouteEncoder
from hdp_nuplan.model.drift_utils.drift import *
from hdp_nuplan.model.module.utils import *
from hdp_nuplan.model.drift_utils.draw import *
from hdp_nuplan.model.module.dit import *
from hdp_nuplan.model.module.drift_transformer import *
from hdp_nuplan.model.score_head import AnchorScorerCrossAttn, AnchorScorerJACrossAttn, ModeARMReconstructionHead


class BaseDecoder(nn.Module):

    def __init__(self, config):
        super().__init__()
        self._future_len = config.future_len
        self._state_normalizer = config.state_normalizer
        self._observation_normalizer = config.observation_normalizer
        self.idx = 0
        self.epoch = 1

        self.drift_temp = float(getattr(config, "drift_temp", 0.05))
        self.rec_weight = float(getattr(config, "rec_weight", 1.0))
        self.drift_weight = float(getattr(config, "drift_weight", 0.2))
        self.use_feature_drift = bool(getattr(config, "use_feature_drift", False))
        self.drift_rec_ratio = getattr(config, "drift_rec_ratio", None)

        temperatures = getattr(config, "temperatures", [0.02, 0.05, 0.2])
        if not isinstance(temperatures, (list, tuple)):
            temperatures = [float(temperatures)]
        self.temperatures = tuple(float(t) for t in temperatures)

        # feature drift encoder: only build when needed
        if self.use_feature_drift:
            self.traj_feature_encoder = TrajectoryFeatureEncoder(
                future_len=config.future_len,
                input_dim=4,
                hidden_dim=getattr(config, "drift_feature_hidden_dim", 256),
                out_dim=getattr(config, "drift_feature_dim", 256),
            )
        else:
            self.traj_feature_encoder = None

        # -------------------------------------------------
        # 3) shared multi-sample / reconstruction configs
        #    used by Decoder / ModeDecoder / SegDecoder2
        self.gen_per_label = int(getattr(config, "gen_per_label", 8))
        self.soft_bog_tau = float(getattr(config, "soft_bog_tau", 0.2))
        self.multi_rec_mode = getattr(config, "multi_rec_mode", "soft_bog")
        
        self.enable_attn_dist = bool(getattr(config, "enable_attn_dist", False))
        self.attn_dist_scale = float(getattr(config, "attn_dist_scale", 20.0))
        self.attn_dist_clip = float(getattr(config, "attn_dist_clip", 5.0))
        # -------------------------------------------------
        # 4) anchor-bank related configs
        self.use_anchor_drift = bool(getattr(config, "use_anchor_drift", False))
        self.is_mode_decoder = bool(getattr(config, "is_mode_decoder", False))
        self.need_anchor_bank = self.is_mode_decoder or self.use_anchor_drift

        if self.need_anchor_bank:
            self.mode_path = getattr(config, "anchor_path", None)
            self.full_num_modes = getattr(config, "num_modes", None)
            self.active_num_modes = int(self.gen_per_label)

        # extra configs only used when anchor drift is enabled
        if self.use_anchor_drift:
            self.drift_pos_topk = int(getattr(config, "drift_pos_topk", 4))
            self.drift_neg_topk = int(getattr(config, "drift_neg_topk", 8))
            self.drift_gt_pos_weight = float(getattr(config, "drift_gt_pos_weight", 2.0))
            self.drift_pos_tau = float(getattr(config, "drift_pos_tau", 0.2))
            self.drift_neg_tau = float(getattr(config, "drift_neg_tau", 0.2))

        # -------------------------------------------------
        # 5) ModeDecoder-only configs
        if self.is_mode_decoder:
            self.residual_drift_loss = bool(getattr(config, "residual_drift_loss", False))
            self.mode_cls_weight = float(getattr(config, "mode_cls_weight", 0.02))
            self.mode_refine_tau = float(getattr(config, "mode_refine_tau", 0.2))
            self.mode_uniform_weight = float(getattr(config, "mode_uniform_weight", 0.4))
            self.mode_infer_cls_weight = float(getattr(config, "mode_infer_cls_weight", 0.25))
            self.res_reg_weight = float(getattr(config, "res_reg_weight", 0.05))
            self.feasibility_weight = float(getattr(config, "feasibility_weight", 0.05))
            self.feasibility_smooth_weight = float(getattr(config, "feasibility_smooth_weight", 1.0))
            self.feasibility_forward_weight = float(getattr(config, "feasibility_forward_weight", 2.0))
            self.feasibility_forward_margin = float(getattr(config, "feasibility_forward_margin", 0.0))
            self.train_cls = bool(getattr(config, "train_cls", False))

            # keep original config name for compatibility
            self.use_scence = bool(getattr(config, "use_scence", True))
            self.detach_dit_for_score = bool(getattr(config, "detach_dit_for_score", False))
            self.noise_std = float(getattr(config, "noise_std", 0.1))

        # -------------------------------------------------
        # 6) SegDecoder2-only configs
        self.is_seg_decoder = bool(getattr(config, "is_seg_decoder", False))
        if self.is_seg_decoder:
            self.action_len = int(getattr(config, "action_len", 20))
            self.action_overlap = int(getattr(config, "action_overlap", 10))
            self.consistency_weight = float(getattr(config, "consistency_weight", 0.1))
            self.assemble_method = getattr(config, "assemble_method", "linear")
            self.use_ego_cond = bool(getattr(config, "use_ego_cond", False))
        
    
    def _expand_mode_bank_full(self, batch_size: int, world: bool = False) -> torch.Tensor:
        bank = self.mode_bank_world_full if world else self.mode_bank_full
        return bank[None].expand(batch_size, -1, -1, -1)
    
    def add_epoch(self):
        self.epoch += 1
    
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
    

    def _select_active_idx_from_gt(
        self,
        mode_full: torch.Tensor,
        gt_traj: torch.Tensor,
    ) -> torch.Tensor:
        B, M_full = mode_full.shape[:2]
        G = min(int(self.gen_per_label), M_full)

        if not self.use_anchor_drift or G == M_full:
            return torch.arange(M_full, device=mode_full.device)[None].expand(B, M_full)

        gt_expand = gt_traj[:, None].expand_as(mode_full)
        mode_dist_full = self._rec_matrix(mode_full, gt_expand)   # [B, M_full]

        return mode_dist_full.topk(k=G, dim=1, largest=False).indices


    def _expand_mode_bank_segments_full(self, batch_size: int) -> torch.Tensor:
        return self.mode_bank_segments_full[None].expand(batch_size, -1, -1, -1, -1)


    @staticmethod
    def _batched_gather_bank(bank: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """
        bank: [B, M, ...]
        idx:  [B, K]
        out:  [B, K, ...]
        """
        B, M = bank.shape[:2]
        K = idx.shape[1]

        view_shape = [B, K] + [1] * (bank.dim() - 2)
        expand_shape = [B, K] + list(bank.shape[2:])

        idx_expanded = idx.view(*view_shape).expand(*expand_shape)
        return torch.gather(bank, dim=1, index=idx_expanded)


    def _select_active_idx_from_logits(self, mode_logits_full: torch.Tensor) -> torch.Tensor:
        B, M_full = mode_logits_full.shape
        G = min(int(self.gen_per_label), M_full)

        if not self.use_anchor_drift or G == M_full:
            return torch.arange(M_full, device=mode_logits_full.device)[None].expand(B, M_full)

        return mode_logits_full.topk(k=G, dim=1).indices


    def _gather_active_mode_bank(self, batch_size: int, idx: torch.Tensor, world: bool = False) -> torch.Tensor:
        full_bank = self._expand_mode_bank_full(batch_size, world=world)
        return self._batched_gather_bank(full_bank, idx)


    def _gather_active_mode_segments(self, batch_size: int, idx: torch.Tensor) -> torch.Tensor:
        full_bank_seg = self._expand_mode_bank_segments_full(batch_size)
        return self._batched_gather_bank(full_bank_seg, idx)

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

    
    def _load_anchor_payload(self, anchor_path: Optional[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        if anchor_path is None:
            raise ValueError("anchor_path is required when use_anchor=True")

        raw = torch.load(anchor_path, map_location="cpu",weights_only=True)

        if torch.is_tensor(raw):
            anchor_bank = raw.float()
            if anchor_bank.ndim != 3 or anchor_bank.shape[-1] != 4:
                raise ValueError(f"Expected anchor bank shape [K, T, 4], got {tuple(anchor_bank.shape)}")
            anchor_bank_world = self._postprocess_prediction(anchor_bank)
            return anchor_bank, anchor_bank_world

        if not isinstance(raw, dict):
            raise ValueError(f"Unsupported anchor payload type: {type(raw)}")

        candidate_keys = ["anchors", "anchor_bank", "cluster_centers", "centers", "kmeans"]
        anchor_bank = None
        for k in candidate_keys:
            if k in raw and torch.is_tensor(raw[k]):
                anchor_bank = raw[k].float()
                break

        if anchor_bank is None:
            raise ValueError(f"Cannot parse anchor bank from dict keys: {list(raw.keys())}")

        if anchor_bank.ndim != 3 or anchor_bank.shape[-1] != 4:
            raise ValueError(f"Expected anchor bank shape [K, T, 4], got {tuple(anchor_bank.shape)}")

        if "anchors_xy_cum" in raw and torch.is_tensor(raw["anchors_xy_cum"]):
            anchor_xy_cum = raw["anchors_xy_cum"].float()
            if anchor_xy_cum.ndim != 3 or anchor_xy_cum.shape[-1] != 2:
                raise ValueError(f"Expected anchors_xy_cum shape [K, T, 2], got {tuple(anchor_xy_cum.shape)}")
            if anchor_xy_cum.shape[:2] != anchor_bank.shape[:2]:
                raise ValueError(
                    f"anchors_xy_cum shape {tuple(anchor_xy_cum.shape)} "
                    f"does not match anchors shape {tuple(anchor_bank.shape)}"
                )
            anchor_bank_world = torch.cat([anchor_xy_cum, anchor_bank[..., 2:]], dim=-1)
        else:
            anchor_bank_world = self._postprocess_prediction(anchor_bank)

        return anchor_bank.contiguous(), anchor_bank_world.contiguous()

    
    def _load_mode_bank(self, is_seg_decoder: bool = False):
        mode_bank_full, mode_bank_world_full = self._load_anchor_payload(
            anchor_path=self.mode_path
        )
        mode_bank_full = mode_bank_full[:, :self._future_len]
        mode_bank_world_full = mode_bank_world_full[:, :self._future_len]

        # optional bank truncation for single-/few-mode ablations
        if self.full_num_modes is not None and mode_bank_full.shape[0] != int(self.full_num_modes):
            requested_modes = int(self.full_num_modes)
            if 0 < requested_modes <= mode_bank_full.shape[0]:
                mode_bank_full = mode_bank_full[:requested_modes]
                mode_bank_world_full = mode_bank_world_full[:requested_modes]
            else:
                raise ValueError(
                    f"Full mode bank size mismatch: got {mode_bank_full.shape[0]}, expected {self.full_num_modes}"
                )

        self.full_num_modes = int(mode_bank_full.shape[0])

        self.register_buffer("mode_bank_full", mode_bank_full.contiguous(), persistent=False)
        self.register_buffer("mode_bank_world_full", mode_bank_world_full.contiguous(), persistent=False)

        if is_seg_decoder:
            mode_bank_segments_full, _ = segmentize_trajectory(
                mode_bank_full,
                self.action_len,
                self.action_overlap,
            )  # [M_full, P, L, 4]

            if mode_bank_segments_full.shape[1] != self.num_segments:
                raise ValueError(
                    f"Mode segment count mismatch: got {mode_bank_segments_full.shape[1]}, expected {self.num_segments}"
                )

            self.register_buffer(
                "mode_bank_segments_full",
                mode_bank_segments_full.contiguous(),
                persistent=False,
            )
    
    def _build_drift_pos_neg_from_modes(self, mode_full: torch.Tensor, gt_full: torch.Tensor,):
        B, M, T, D = mode_full.shape
        S = T * D
        device = mode_full.device

        gt_expand = gt_full[:, None].expand_as(mode_full)   # [B, M, T, D]
        dist_all = self._rec_matrix(mode_full, gt_expand)   # [B, M]

        # -------------------------
        # positives: top-k nearest anchors
        # -------------------------
        k_pos = min(max(self.drift_pos_topk, 0), M)
        if k_pos > 0:
            pos_idx = dist_all.topk(k=k_pos, dim=1, largest=False).indices   # [B, k_pos]
            pos_modes = batched_gather_traj_bank(mode_full, pos_idx)     # [B, k_pos, T, D]
            pos_dist = dist_all.gather(1, pos_idx)                            # [B, k_pos]
        else:
            pos_idx = torch.empty(B, 0, dtype=torch.long, device=device)
            pos_modes = mode_full.new_zeros(B, 0, T, D)
            pos_dist = mode_full.new_zeros(B, 0)

        # GT itself as strongest positive
        gt_pos = gt_full[:, None]                                             # [B, 1, T, D]
        fixed_pos_traj = torch.cat([gt_pos, pos_modes], dim=1)                # [B, 1+k_pos, T, D]

        # positive weights
        if k_pos > 0:
            pos_w = torch.exp(-(pos_dist - pos_dist[:, :1]) / max(self.drift_pos_tau, 1e-6))
            pos_w = pos_w / pos_w.mean(dim=1, keepdim=True).clamp_min(1e-6)
        else:
            pos_w = mode_full.new_zeros(B, 0)

        gt_w = mode_full.new_full((B, 1), float(self.drift_gt_pos_weight))
        weight_pos = torch.cat([gt_w, pos_w], dim=1)                          # [B, 1+k_pos]

        # -------------------------
        # negatives: nearest non-positive anchors (hard negatives)
        # -------------------------
        k_neg = min(max(self.drift_neg_topk, 0), max(M - k_pos, 0))
        if k_neg > 0:
            neg_dist_all = dist_all.clone()

            if k_pos > 0:
                neg_dist_all.scatter_(1, pos_idx, float("inf"))

            neg_idx = neg_dist_all.topk(k=k_neg, dim=1, largest=False).indices
            neg_modes = batched_gather_traj_bank(mode_full, neg_idx)     # [B, k_neg, T, D]
            neg_dist = dist_all.gather(1, neg_idx)                            # [B, k_neg]

            neg_w = torch.exp(-(neg_dist - neg_dist[:, :1]) / max(self.drift_neg_tau, 1e-6))
            neg_w = neg_w / neg_w.mean(dim=1, keepdim=True).clamp_min(1e-6)

            fixed_neg = neg_modes.reshape(B, k_neg, S) # [B, C_n, S]
            weight_neg = neg_w # [B, C_n]
        else:
            neg_idx = torch.empty(B, 0, dtype=torch.long, device=device)
            fixed_neg = None
            weight_neg = None

        fixed_pos = fixed_pos_traj.reshape(B, 1 + k_pos, S) # [B, C_p, S]

        aux_info = {
            "pos_dist_mean": pos_dist.mean() if pos_dist.numel() > 0 else torch.tensor(0.0, device=device),
            "neg_dist_mean": neg_dist.mean() if k_neg > 0 else torch.tensor(0.0, device=device),
            "num_pos": torch.tensor(float(1 + k_pos), device=device),
            "num_neg": torch.tensor(float(k_neg), device=device),
        }

        return fixed_pos, fixed_neg, weight_pos, weight_neg, aux_info

    @staticmethod
    def _extract_common_inputs(encoder_outputs, inputs):
        ego_neighbor_encoding = encoder_outputs["encoding"]   # [B, N, D]
        route_lanes = inputs["route_lanes"]                   # [B, P, V, D]
        ego_v = inputs["ego_current_state"][:, 4:6]          # [B, 2]
        return ego_neighbor_encoding, route_lanes, ego_v

    def _postprocess_prediction(self, pred_norm: torch.Tensor) -> torch.Tensor:
        """
        pred_norm: [..., T, 4], normalized incremental state
        return:    [..., T, 4], accumulated xy + heading features
        """
        original_shape = pred_norm.shape
        pred_norm_flat = pred_norm.reshape(-1, original_shape[-2], 4)

        x0 = self._state_normalizer.inverse(pred_norm_flat)
        x0 = torch.cat(
            [
                torch.cumsum(x0[..., :2], dim=-2),  # cumulative xy
                x0[..., 2:],                        # cos, sin
            ],
            dim=-1,
        )

        return x0.reshape(*original_shape[:-2], original_shape[-2], 4)

    
    def _rec_scalar(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred/target: [..., T, 4]
        return:      scalar
        """
        assert pred.shape == target.shape
        return (pred - target).abs().mean()


    def _rec_matrix(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred/target: [B, G, T, 4]
        return:      [B, G]
        """
        assert pred.shape == target.shape
        return (pred - target).abs().mean(dim=(2, 3))

    def _get_multi_rec_weights(self, rec_all: torch.Tensor) -> torch.Tensor:
        if self.multi_rec_mode == "soft_bog":
            tau = max(float(self.soft_bog_tau), 1e-6)
            rec_logits = -rec_all / tau
            rec_weights = torch.softmax(rec_logits, dim=1).detach()
        else:
            rec_weights = torch.zeros_like(rec_all)
            rec_weights[:, 0] = 1.0
        return rec_weights

    # ------------------------------------------------------------------
    # drift loss
    # ------------------------------------------------------------------
    def _compute_drift_loss(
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
        pred_G: torch.Tensor,
        gt_full: torch.Tensor, # [B, T, D] 
        loss_ego_rec: torch.Tensor,
        mode_full: Optional[torch.Tensor] = None, # [B, M, T, D]   raw mode anchors used to build positives/negatives
    ):
        B, G, T, D = pred_G.shape
        S = T * D
        gen = pred_G.reshape(B, G, S)
        drift_extra_info = {}

        if self.use_anchor_drift and mode_full is not None:
            fixed_pos, fixed_neg, weight_pos, weight_neg, aux_info = \
                self._build_drift_pos_neg_from_modes(mode_full=mode_full, gt_full=gt_full)
            drift_extra_info.update(aux_info)
        else:
            fixed_pos = gt_full.reshape(B, 1, S)
            fixed_neg = None
            weight_pos = None
            weight_neg = None

        loss_drift_vec, drift_info = official_drift_loss(
            gen=gen,
            fixed_pos=fixed_pos,
            fixed_neg=fixed_neg,
            weight_gen=None,
            weight_pos=weight_pos,
            weight_neg=weight_neg,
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

        # merge logs
        if isinstance(drift_info, dict):
            drift_info.update(drift_extra_info)
        else:
            drift_info = drift_extra_info

        return loss_drift, drift_weight, drift_info

    def _build_candidate_other_negatives(
        self,
        x: torch.Tensor,   # [B, G, S]
    ) -> Optional[torch.Tensor]:
        """
        Build explicit negatives for each candidate from the other candidates
        in the same scene.

        Return:
            [B, G, G-1, S] or None if G <= 1
        """
        B, G, S = x.shape
        if G <= 1:
            return None

        device = x.device
        other_idx = torch.arange(G, device=device).repeat(G, 1)   # [G, G]
        eye = torch.eye(G, device=device, dtype=torch.bool)
        other_idx = other_idx[~eye].view(G, G - 1)                # [G, G-1]

        src = x[:, None, :, :].expand(B, G, G, S)                 # [B, G, G, S]
        gather_idx = other_idx[None, :, :, None].expand(B, G, G - 1, S)
        neg = torch.gather(src, dim=2, index=gather_idx)          # [B, G, G-1, S]
        return neg

    def _behavior_descriptor(self, traj_world: torch.Tensor) -> torch.Tensor:
        # traj: [B, G, T, 4] in ego-centric accumulated xy
        xy = traj_world[..., :2]   # [B, G, T, 2]
        step = xy[:, :, 1:] - xy[:, :, :-1]                # [B, G, T-1, 2]

        dx = step[..., 0]
        dy = step[..., 1]
        speed = step.norm(dim=-1).clamp_min(1e-4)
        direction = step / speed.unsqueeze(-1)

        turn_cos = (direction[:, :, 1:] * direction[:, :, :-1]).sum(dim=-1)

        feat = torch.stack([
            xy[..., -1, 0],                 # end progress
            xy[..., -1, 1],                 # end lateral offset
            dx.mean(dim=-1),                # avg forward motion
            dy.abs().mean(dim=-1),          # lateral activity
            (1.0 - turn_cos).mean(dim=-1),  # turning intensity
        ], dim=-1)                          # [B, G, 5]

        feat = (feat - feat.mean(dim=1, keepdim=True)) / (feat.std(dim=1, keepdim=True) + 1e-6)
        return feat
    
    def _build_behavior_aware_negatives(
        self,
        residual_gen: torch.Tensor,   # [B, G, S]
        traj_world: torch.Tensor,  # [B, G, T, 4]
        topk: int = 2,
        tau_same: float = 0.6,
    ):
        B, G, S = residual_gen.shape
        feat = self._behavior_descriptor(traj_world).detach()   # [B, G, F]
        dist = torch.cdist(feat, feat)                                 # [B, G, G]

        eye = torch.eye(G, device=dist.device, dtype=torch.bool)[None]
        dist = dist.masked_fill(eye, -1.0)

        # behavior-similar candidates are NOT negatives
        dist = dist.masked_fill(dist < tau_same, -1.0)

        k = min(topk, G - 1)
        neg_idx = dist.topk(k=k, dim=-1).indices                       # [B, G, k]

        batch_idx = torch.arange(B, device=residual_gen.device)[:, None, None].expand(B, G, k)
        neg = residual_gen[batch_idx, neg_idx]                         # [B, G, k, S]
        return neg

    def _compute_candidate_residual_drift_loss(
        self,
        pred_G: torch.Tensor,
        mode_G: torch.Tensor,
        gt_full: torch.Tensor,
        loss_ego_rec: torch.Tensor,
        drift_cand_w: Optional[torch.Tensor] = None,
        pred_world_G = None,
        mode_rec_all: Optional[torch.Tensor] = None,
    ):
        """
        Candidate-wise residual drifting:
        residual_gen_i = pred_i - anchor_i
        residual_pos_i = gt - anchor_i

        Each candidate gets its own residual-space positive target,
        while the other candidates' residuals serve as explicit negatives.
        """
        B, G, T, D = pred_G.shape
        S = T * D

        # residual space
        residual_gen = (pred_G - mode_G).reshape(B, G, S)             # [B, G, S]
        residual_pos = (gt_full[:, None] - mode_G).reshape(B, G, S)          # [B, G, S]

        # explicit negatives: other candidates' residuals
        # residual_neg = self._build_candidate_other_negatives(residual_gen)      # [B, G, G-1, S]
        if pred_world_G is not None and G > 1:
            residual_neg = self._build_behavior_aware_negatives(
                residual_gen=residual_gen,
                traj_world=pred_world_G.detach(),
                topk=2,
                tau_same=0.6,
            )
        else:
            residual_neg = None

        # flatten candidates into batch items
        gen = residual_gen.reshape(B * G, 1, S)                                 # [B*G, 1, S]
        fixed_pos = residual_pos.reshape(B * G, 1, S)                           # [B*G, 1, S]
        fixed_neg = residual_neg.reshape(B * G, residual_neg.shape[2], S) if residual_neg is not None else None

        loss_drift_vec, drift_info = official_drift_loss(
            gen=gen,
            fixed_pos=fixed_pos,
            fixed_neg=fixed_neg,
            weight_gen=None,
            weight_pos=None,
            weight_neg=None,
            R_list=self.temperatures,
        )  # [B*G]

        loss_drift_mat = loss_drift_vec.view(B, G)                              # [B, G]

        if drift_cand_w is None:
            if mode_rec_all is not None:
                tau = max(float(self.mode_refine_tau), 1e-6)
                near_w = torch.softmax(-mode_rec_all.detach() / tau, dim=1)
                uniform_w = torch.full_like(near_w, 1.0 / G)
                drift_near_weight = float(getattr(self, "drift_near_weight", 0.7))

                drift_cand_w = drift_near_weight * near_w + (1-drift_near_weight) * uniform_w
            else:
                drift_cand_w = torch.full_like(loss_drift_mat, 1.0 / G)

        w = drift_cand_w.detach()
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        raw_drift = (loss_drift_mat * w).sum(dim=1).mean()

        if self.drift_rec_ratio is None:
            drift_weight = self.drift_weight
            loss_drift = raw_drift * drift_weight  
        else:
            target_ratio = float(self.drift_rec_ratio)
            base_weight = float(self.drift_weight)


            dynamic_weight = target_ratio * (
                loss_ego_rec.detach() / (raw_drift.detach() + 1e-8)
            )
            drift_weight = max(min(base_weight, float(dynamic_weight)), 0.002)
            loss_drift = raw_drift * drift_weight

        # extra_info = {
        #     "candidate_residual_raw": raw_drift.detach(),
        #     "candidate_residual_gen_norm": residual_gen.norm(dim=-1).mean().detach(),
        #     "candidate_residual_pos_norm": residual_pos.norm(dim=-1).mean().detach(),
        #     "candidate_residual_gap": (residual_pos - residual_gen).abs().mean().detach(),
        #     "candidate_residual_weight_max": w.max(dim=1)[0].mean().detach(),
        #     "candidate_residual_weight_min": w.min(dim=1)[0].mean().detach(),
        # }

        # if mode_rec_all is not None:
        #     best_anchor_idx = mode_rec_all.argmin(dim=1)
        #     extra_info["candidate_residual_best_anchor_weight"] = (
        #         w.gather(1, best_anchor_idx[:, None]).mean().detach()
        #     )

        # if isinstance(drift_info, dict):
        #     drift_info.update(extra_info)
        # else:
        #     drift_info = extra_info

        return loss_drift, drift_weight, drift_info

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
    
    def _compute_feasibility_loss(
        self,
        pred_world: torch.Tensor,     # [B, G, T, 4]
        cand_w: Optional[torch.Tensor] = None,   # [B, G]
    ):
        pred_xy = pred_world[..., :2]                              # [B, G, T, 2]
        pred_step = pred_xy[:, :, 1:] - pred_xy[:, :, :-1]        # [B, G, T-1, 2]

        eps = 1e-4
        step_len = pred_step.norm(dim=-1)                          # [B, G, T-1]
        pred_dir = pred_step / step_len.unsqueeze(-1).clamp_min(eps)

        # 1) no sharp turning
        turn_cos = (pred_dir[:, :, 1:] * pred_dir[:, :, :-1]).sum(dim=-1)   # [B, G, T-2]

        max_turn_deg = float(getattr(self, "feasibility_max_turn_deg", 35.0))
        cos_th = math.cos(math.radians(max_turn_deg))

        valid = (step_len > 1e-3).float()
        valid_turn = valid[:, :, 1:] * valid[:, :, :-1]

        turn_violation = F.relu(cos_th - turn_cos) * valid_turn
        loss_turn_each = turn_violation.sum(dim=-1) / valid_turn.sum(dim=-1).clamp_min(1.0)

        # 2) no backward motion
        dx = pred_step[..., 0]                                    # [B, G, T-1]
        margin = float(getattr(self, "feasibility_forward_margin", 0.0))
        forward_violation = F.relu(margin - dx) * valid
        loss_forward_each = forward_violation.sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)

        # candidate weights
        B, G = loss_turn_each.shape
        if cand_w is None:
            cand_w = pred_world.new_full((B, G), 1.0 / G)
        else:
            cand_w = cand_w.detach()
            cand_w = cand_w / cand_w.sum(dim=1, keepdim=True).clamp_min(1e-6)

        loss_turn = (cand_w * loss_turn_each).sum(dim=1).mean()
        loss_forward = (cand_w * loss_forward_each).sum(dim=1).mean()

        turn_w = float(getattr(self, "feasibility_smooth_weight", 1.0))
        forward_w = float(getattr(self, "feasibility_forward_weight", 2.0))

        loss_feas = self.feasibility_weight * (
            turn_w * loss_turn + forward_w * loss_forward
        )
        logs = {
            "loss_feasibility": loss_feas,
            "loss_feas_turn": loss_turn,
            "loss_feas_forward": loss_forward,
            "feas_turn_cos_mean": turn_cos.mean().detach(),
            "feas_dx_mean": dx.mean().detach(),
            "feas_dx_min": dx.min().detach(),
        }
        return loss_feas, logs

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

        if self.use_anchor_drift:
            self._load_mode_bank(is_seg_decoder=False)

    def _compute_train_loss(self, pred_norm: torch.Tensor, gt_norm: torch.Tensor) -> dict:
        loss_ego_rec = self._rec_scalar(pred_norm, gt_norm) * self.rec_weight
        loss_drift = self._compute_drift_loss(pred_norm, gt_norm)
        loss = loss_ego_rec + loss_drift

        return {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
            "loss_drift": loss_drift,
        }

    def _compute_train_loss_multi(self, pred_all: torch.Tensor, gt_norm: torch.Tensor, mode_all=None) -> dict:
        gt_expand = gt_norm[:, None].expand_as(pred_all)

        rec_all = self._rec_matrix(pred_all, gt_expand)   # [B, G]
        rec_weights = self._get_multi_rec_weights(rec_all)
        loss_ego_rec = (rec_weights * rec_all).sum(dim=1).mean() * self.rec_weight

        loss_drift, drift_weight, drift_info = self._compute_multi_drift_loss(
            pred_G=pred_all,
            gt_full=gt_norm,
            loss_ego_rec=loss_ego_rec,
            mode_full=mode_all,   # use raw mode anchors to build GT + top-k positives + hard negatives
        )

        best_rec = rec_all.min(dim=1)[0]
        first_rec = rec_all[:, 0]
        loss = loss_ego_rec + loss_drift

        out = {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
            "loss_drift": loss_drift,
            "drift_weight": torch.tensor(drift_weight, device=gt_norm.device),
            "rec_best_mean": best_rec.mean(),
            "rec_first_mean": first_rec.mean(),
            "rec_gap_mean": (first_rec - best_rec).mean(),
        }
        out = self._append_drift_info(out, drift_info, device=gt_norm.device)
        return out

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, encoder_outputs, inputs):
        ego_neighbor_encoding, route_lanes, ego_v = self._extract_common_inputs(encoder_outputs, inputs)

        B = ego_neighbor_encoding.shape[0]
        G = self.gen_per_label
        device = ego_neighbor_encoding.device
        dtype = ego_neighbor_encoding.dtype
        if G > 1:
            z = torch.randn(B * G, self._future_len, 4, device=device, dtype=dtype)

            enc_rep = repeat_condition(ego_neighbor_encoding, G)
            route_rep = repeat_condition(route_lanes, G)
            ego_v_rep = repeat_condition(ego_v, G)

            pred_all = self.drift_net(
                z,
                enc_rep,
                route_rep,
                ego_v_rep,
            ).reshape(B, G, self._future_len, 4)

            z = torch.randn(B * G, self._future_len, 4, device=device, dtype=dtype)
        else:
            z = torch.randn(B, self._future_len, 4, device=device, dtype=dtype)
            pred_traj = self.drift_net(
                z,
                ego_neighbor_encoding,
                route_lanes,
                ego_v,
            ).reshape(B, -1, 4)


        # ==============================================================
        # TRAIN
        # ==============================================================
        if self.training:
            gt_traj = inputs["sampled_trajectories"][:,:self._future_len]

            # 2) random multi-sample path
            if G > 1:
                mode_all = self._expand_mode_bank_full(B, world=False) if self.use_anchor_drift else None
                loss_dict = self._compute_train_loss_multi(pred_all, gt_traj, mode_all)

                return {
                    "prediction": pred_all[:, 0],
                    "prediction_all": pred_all,
                    "target": gt_traj,
                    **loss_dict,
                }

            loss_dict = self._compute_train_loss(pred_traj, gt_traj)

            return {
                "prediction": pred_traj,
                "target": gt_traj,
                **loss_dict,
            }

        # ==============================================================
        # INFERENCE
        # ==============================================================
        else:
            # 2) random multi-sample path
            if G > 1:
                pred_world_all = self._postprocess_prediction(pred_all)

                scores, score_dict = rerank_candidates_pdm(pred_world_all, inputs)
                best_idx = scores.argmin(dim=1)

                batch_idx = torch.arange(B, device=best_idx.device)
                pred_best = pred_world_all[batch_idx, best_idx]

                outputs = {
                    "prediction": pred_best,
                    "prediction_all": pred_world_all,
                    "candidate_scores": scores,
                    "best_idx": best_idx,
                    **score_dict,
                }
                return outputs

            # 3) single-branch path
            pred_world = self._postprocess_prediction(pred_traj)

            return {
                "prediction": pred_world
            }

class ModeDecoder(BaseDecoder):
    """
    16-mode drift head:
    - fixed global mode bank [M, T, 4]
    - all modes are refined in parallel
    - mode logits are predicted for classification / reranking
    """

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

        self._load_mode_bank(is_seg_decoder=False)

    # ------------------------------------------------------------------
    # mode classification loss
    # ------------------------------------------------------------------
    def _compute_mode_cls_loss(
        self,
        mode_logits: torch.Tensor,
        mode_dist_all: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        mode_logits:   [B, M]
        mode_dist_all: [B, M]
        """
        tau = max(float(self.mode_refine_tau), 1e-6)

        target_prob = torch.softmax(-mode_dist_all.detach() / tau, dim=1)
        log_prob = F.log_softmax(mode_logits, dim=1)

        loss_mode_cls_raw = -(target_prob * log_prob).sum(dim=1).mean()
        loss_mode_cls = loss_mode_cls_raw * self.mode_cls_weight

        hard_idx = mode_dist_all.argmin(dim=1)
        pred_idx = mode_logits.argmax(dim=1)
        top1_acc = (pred_idx == hard_idx).float().mean()

        logs = {
            "mode_cls_loss_raw": loss_mode_cls_raw,
            "mode_top1_acc": top1_acc,
            "mode_gt_dist_mean": mode_dist_all.gather(1, hard_idx[:, None]).mean(),
        }
        return loss_mode_cls, logs

    # ------------------------------------------------------------------
    # train loss
    # ------------------------------------------------------------------
    def _compute_train_loss_multi(
        self,
        mode_full: torch.Tensor,     # [B, M_full, T, 4]
        mode_logits_full: torch.Tensor,  # [B, M_full]
        active_idx: torch.Tensor,        # [B, G]
        mode_G: torch.Tensor,          # [B, G, T, 4]
        delta_G: torch.Tensor,         # [B, G, T, 4]
        gt_norm: torch.Tensor,
    ) -> dict:
        B, G, T, D = mode_G.shape
        batch_idx = torch.arange(B, device=gt_norm.device)

        # refined active predictions
        gt_expand_active = gt_norm[:, None].expand_as(mode_G)
        pred_G = mode_G + delta_G
        pred_world_G = self._postprocess_prediction(pred_G)
        # full-bank rec for mode classification
        gt_expand_full = gt_norm[:, None].expand_as(mode_full)
        mode_rec_full = self._rec_matrix(mode_full, gt_expand_full)   # [B, M_full]

        loss_mode_cls, cls_logs = self._compute_mode_cls_loss(
            mode_logits=mode_logits_full,
            mode_dist_all=mode_rec_full,
        )

        # active-bank rec for refinement
        mode_rec_all = mode_rec_full.gather(1, active_idx)                # [B, G]
        pred_rec_all = self._rec_matrix(pred_G, gt_expand_active)       # [B, G]

        tau = max(float(self.mode_refine_tau), 1e-6)
        soft_w = torch.softmax(-mode_rec_all.detach() / tau, dim=1)       # [B, G]
        uni_w = torch.full_like(soft_w, 1.0 / G)

        rec_w = self.mode_uniform_weight * uni_w + (1.0 - self.mode_uniform_weight) * soft_w
        rec_w = rec_w / rec_w.sum(dim=1, keepdim=True).clamp_min(1e-6)

        loss_ego_rec = (rec_w * pred_rec_all).sum(dim=1).mean() * self.rec_weight

        # tau = max(float(self.mode_refine_tau), 1e-6)
        # soft_w = torch.softmax(-pred_rec_all.detach() / tau, dim=1)
        # loss_ego_rec = (soft_w * pred_rec_all).sum(dim=1).mean() * self.rec_weight

        drift_cand_w = 1.0 - rec_w.detach()
        drift_cand_w = drift_cand_w.clamp_min(1e-6)
        drift_cand_w = drift_cand_w / drift_cand_w.sum(dim=1, keepdim=True).clamp_min(1e-6)

        # drift always uses FULL bank
        if not self.residual_drift_loss:
            loss_drift, drift_weight, drift_info = self._compute_multi_drift_loss(
                pred_G=pred_G,
                gt_full=gt_norm,
                loss_ego_rec=loss_ego_rec,
                mode_full=mode_full,
            )
        else:
            # from viztracer import VizTracer
            # with VizTracer(output_file="my_report.json"):
            loss_drift, drift_weight, drift_info = self._compute_candidate_residual_drift_loss(
                pred_G=pred_G,
                mode_G=mode_G,
                gt_full=gt_norm,
                loss_ego_rec=loss_ego_rec,
                drift_cand_w=drift_cand_w,
                pred_world_G=pred_world_G.detach(),
            )
        delta_mag = delta_G.abs().mean(dim=(2, 3))  # [B, G]
        reg_w = soft_w.detach()
        reg_w = reg_w / reg_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        loss_res_reg = (reg_w * delta_mag).sum(dim=1).mean() * self.res_reg_weight

        # 对所有候选统一约束可行性，避免只有GT附近mode被约束
        feas_cand_w = torch.full_like(soft_w, 1.0 / G)

        loss_feas, feas_logs = self._compute_feasibility_loss(
            pred_world=pred_world_G,
            cand_w=feas_cand_w,
        )

        best_idx = pred_rec_all.argmin(dim=1)
        pred_best = pred_G[batch_idx, best_idx]

        best_mode_rec = mode_rec_all.min(dim=1)[0]
        best_pred_rec = pred_rec_all.min(dim=1)[0]

        loss = loss_ego_rec + loss_drift + loss_res_reg + loss_feas + loss_mode_cls 

        out = {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
            "loss_drift": loss_drift,
            "loss_res_reg": loss_res_reg,
            "loss_feas": loss_feas,
            "loss_mode_cls": loss_mode_cls,
            "drift_weight": torch.tensor(drift_weight, device=gt_norm.device),

            "mode_rec_mean": mode_rec_all.mean(),
            "pred_rec_mean": pred_rec_all.mean(),
            "best_mode_rec_mean": best_mode_rec.mean(),
            "best_pred_rec_mean": best_pred_rec.mean(),
            "mean_refine_improve": (mode_rec_all - pred_rec_all).mean(),
            "best_refine_improve": (best_mode_rec - best_pred_rec).mean(),

            "best_idx": best_idx,
            "prediction_best": pred_best,
            "prediction_all": pred_G,
            "mode_all": mode_G,
            "delta_all": delta_G,
            "active_idx": active_idx,
        }

        out.update(cls_logs)
        out = self._append_drift_info(out, drift_info, device=gt_norm.device)
        return out

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, encoder_outputs, inputs):
        ego_neighbor_encoding, route_lanes, _ = self._extract_common_inputs(
            encoder_outputs, inputs
        )
        self.epoch = inputs['epoch'] if 'epoch' in inputs else 0
        B = ego_neighbor_encoding.shape[0]
        G = self.gen_per_label if self.use_anchor_drift else self.full_num_modes
        T = self._future_len
        # -------------------------
        # full-bank scoring needs M_full repeats
        # -------------------------   
        mode_full = self._expand_mode_bank_full(B, world=False)             # [B, M_full, T, 4]
        route_ctx = self.drift_net.route_encoder(route_lanes)
        mode_logits_full, score_aux_full = self.mode_scorer(
            anchor_traj=mode_full,
            fused_tokens=ego_neighbor_encoding.detach(),
            route_ctx=route_ctx.detach(),
        )           

        if self.training: 
            gt_traj = inputs["sampled_trajectories"][:, :self._future_len]
            active_idx = self._select_active_idx_from_gt(mode_full, gt_traj)
        else:
            active_idx = self._select_active_idx_from_logits(mode_logits_full)

        mode_G = self._gather_active_mode_bank(B, active_idx, world=False)    # [B, G, T, 4]

        if self.use_anchor_drift:
            # active generation needs G repeats
            enc_rep = repeat_condition(ego_neighbor_encoding, G) 
            route_rep = repeat_condition(route_lanes, G)

        noise = self.noise_std * torch.randn_like(mode_G)
        z_noisy = (mode_G + noise).reshape(B * G, T, 4)

        delta_G = self.drift_net(
            z_noisy,
            enc_rep,
            route_rep,
        ).reshape(B, G, T, 4)

        # -------------------------
        # TRAIN
        # -------------------------
        if self.training:
            
            loss_dict = self._compute_train_loss_multi(
                mode_full=mode_full,
                mode_logits_full=mode_logits_full,
                active_idx=active_idx,
                mode_G=mode_G,
                delta_G=delta_G,
                gt_norm=gt_traj,
            )

            pred_best = loss_dict.pop("prediction_best")

            return {
                "prediction": pred_best,
                "prediction_all": loss_dict["prediction_all"],
                "mode_all": loss_dict["mode_all"],
                "delta_all": loss_dict["delta_all"],
                "mode_logits_full": mode_logits_full,
                "mode_feat_full": score_aux_full["mode_feat_full"],
                "active_idx": active_idx,
                "target": gt_traj,
                **loss_dict,
            }

        # -------------------------
        # INFERENCE
        # -------------------------
        else:
            # mode_world_all = self._gather_active_mode_bank(B, active_idx, world=True)
            pred_all = mode_G + delta_G
            pred_world_all = self._postprocess_prediction(pred_all)

            # planner_scores, score_dict = rerank_candidates_pdm(pred_world_all, inputs)
            # cls_cost = -F.log_softmax(active_logits, dim=1)
            # total_scores = planner_scores # planner_scores # + self.mode_infer_cls_weight * cls_cost

            # best_idx = total_scores.argmin(dim=1)
            batch_idx = torch.arange(B, device=delta_G.device)
            pred_best = pred_world_all[batch_idx, 0]
            outputs = {
                "prediction": pred_best,
                "prediction_all": pred_world_all,
                # "mode_prediction_all": mode_world_all,
                # "mode_logits": active_logits,
                "mode_logits_full": mode_logits_full,
                "mode_feat_full": score_aux_full["mode_feat_full"],
                "active_idx": active_idx,
                # "candidate_scores": planner_scores,
                # "best_idx": best_idx,
                # "cls_cost": cls_cost,
                # "total_scores": total_scores,
                # **score_dict,
            }

            # self.idx = draw(inputs,outputs,self.idx)

            return outputs