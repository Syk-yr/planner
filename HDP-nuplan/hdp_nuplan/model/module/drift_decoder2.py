import torch
import torch.nn.functional as F
from hdp_nuplan.model.drift_utils.drift import official_drift_loss, official_drift_target
from hdp_nuplan.model.module.utils import rerank_candidates_pdm, segment_starts, segmentize_full_modes, assemble_segments
from hdp_nuplan.model.module.drift_transformer import DriftTransformer, DriftTransformerSegMode
from hdp_nuplan.model.score_head import ModeARMReconstructionHead
from hdp_nuplan.model.module.drift_decoder import ModeDecoder
from hdp_nuplan.model.module.prediction_head import PredictionNeighborHead

class ModeDecoder23(ModeDecoder):
    """
    16-mode drift head:
    - fixed global mode bank [M, T, 4]
    - all modes are refined in parallel
    - mode logits are predicted for classification / reranking
    """

    def __init__(self, config):
        super().__init__(config)
        self.use_cfg_cond = bool(getattr(config, "use_cfg_cond", False))
        self.cfg_weight = float(getattr(config, "cfg_weight", 1.0))
        self.enable_attn_dist = bool(getattr(config, "enable_attn_dist", False))
        self.enable_anchor_dist = bool(getattr(config, "enable_anchor_dist", False))
        self.attn_dist_source = str(getattr(config, "attn_dist_source", "anchor"))
        self.scene_token_num = (int(config.agent_num) + int(config.static_objects_num) + int(config.lane_num))
        # distance normalization
        self.attn_dist_scale = float(getattr(config, "attn_dist_scale", 20.0))
        self.attn_dist_clip = float(getattr(config, "attn_dist_clip", 5.0))
        self.use_drift_obj = bool(getattr(config, "use_drift_obj", True))
        self.abs_drift_gate_strength = float(getattr(config, "abs_drift_gate_strength", 0.25))
        # -------------------------------------------------
        # Bridge residual drifting configs
        # -------------------------------------------------
        self.use_bridge_prior = bool(getattr(config, "use_bridge_prior", False))
        self.bridge_lambda_min = float(getattr(config, "bridge_lambda_min", 0.6))
        self.bridge_lambda_max = float(getattr(config, "bridge_lambda_max", 1.0))
        self.bridge_noise_scale = float(getattr(config, "bridge_noise_scale", 0.3))
        self.bridge_warmup_epoch = int(getattr(config, "bridge_warmup_epoch", 0))
        self.res_reg_weight = float(getattr(config, "res_reg_weight", 0.0))
        # -------------------------------------------------
        # Anchor prior type for ablation
        # -------------------------------------------------
        self.prior_type = str(getattr(config, "prior_type", "anchor_gaussian")).lower()

        # Backward-compatible bool switch
        if bool(getattr(config, "fixed_anchor_prior", False)):
            self.prior_type = "fixed_anchor"


        self.drift_net = DriftTransformer(
            route_encoder=self.build_route_encoder(config),
            depth=config.decoder_depth,
            output_dim=4,
            hidden_dim=config.hidden_dim,
            heads=config.num_heads,
            dropout=config.decoder_drop_path_rate,
            future_length=config.future_len,
            latent_dim=4,
            use_cfg_embedding=self.use_cfg_cond,
            enable_attn_dist=self.enable_attn_dist,
            attn_key_token_num=self.scene_token_num,
            enable_anchor_dist=self.enable_anchor_dist,
        )

        self._load_mode_bank(is_seg_decoder=False)
        self._init_anchor_gaussian_std()
        self.use_top_supervision = bool(getattr(config, "use_top_supervision", False))
        self.arm_rec_weight = float(getattr(config, "arm_rec_weight", 0.1))
        self.use_arm_head = (bool(getattr(config, "ARM", False)) and self.arm_rec_weight > 0)
        if self.use_arm_head:
            self.arm_head = ModeARMReconstructionHead(
                future_len=self._future_len,
                state_dim=4,
                hidden_dim=config.hidden_dim,
                num_heads=max(1, config.num_heads // 2),
                num_proposals=self.full_num_modes,
                dropout=getattr(config, "decoder_drop_path_rate", 0.0),
                num_layers=int(getattr(config, "arm_num_layers", 3)),
            )    

        self.mode_scorer = None
        self.pred_neighbor_weight = float(getattr(config, "pred_neighbor_weight", 0.05))
        self.use_pred_neighbor = bool(getattr(config, "use_pred_neighbor", False))
        if self.use_pred_neighbor:
            self.pred_neighbor_head = PredictionNeighborHead(
                hidden_dim=config.hidden_dim,
                future_len=config.future_len,
                state_dim=4,
                max_front_neighbors=6,
                ego_state_dim=10,
                num_heads=max(1, int(config.num_heads // 2)),
                dropout=float(getattr(config, "decoder_drop_path_rate", 0.0)),
            )
        
        self.is_basic_regression = self.prior_type == "learned_query"
        self.is_random_z_prior = self.prior_type == "random_z"
        if self.is_random_z_prior:
            self.use_bridge_prior = False
            self.use_drift_obj = False
            self.use_cfg_cond = False
            self.enable_anchor_dist = False

        if self.is_basic_regression:
            self.use_bridge_prior = False
            self.use_drift_obj = False
            self.use_cfg_cond = False
            self.basic_mode_query = torch.nn.Parameter(
                torch.randn(self.full_num_modes, self._future_len, 4) * 0.02
            )
        else:
            self.basic_mode_query = None

    
    def _sample_learned_query_prior(self, batch_size: int, device, dtype):
        if self.basic_mode_query is None:
            raise RuntimeError("basic_mode_query is None. ""Set prior_type='learned_query' for Basic Multi-Mode Regression.")
        query_all = self.basic_mode_query[None].expand(batch_size, -1, -1, -1).to(device=device, dtype=dtype)
        return query_all
        

    def _gather_candidates(self, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        B, M = x.shape[:2]
        K = index.shape[1]

        view_shape = [B, K] + [1] * (x.dim() - 2)
        expand_shape = [B, K] + list(x.shape[2:])

        index_expanded = index.view(*view_shape).expand(*expand_shape)
        return torch.gather(x, dim=1, index=index_expanded)
    
    def _compute_top_residual_drift_loss(
        self,
        pred_all: torch.Tensor,      # [B, M, T, 4]
        prior_all: torch.Tensor,     # [B, M, T, 4]
        gt_norm: torch.Tensor,       # [B, T, 4]
        mode_rec_all: torch.Tensor,  # [B, M], clean anchor-to-GT distance
        loss_ego_rec: torch.Tensor,
    ):
        B, M, T, D = pred_all.shape
        S = T * D

        # Keep top-1 responsible mode for reconstruction, but run official
        # drifting on a local top-K candidate set to preserve distribution forces.
        topk = min(max(2, len(self.temperatures) + 1), M)
        topk_idx = mode_rec_all.detach().topk(topk, dim=1, largest=False).indices
        top1_idx = topk_idx[:, :1]

        pred_k = self._gather_candidates(pred_all, topk_idx)      # [B, K, T, 4]
        prior_k = self._gather_candidates(prior_all, topk_idx)    # [B, K, T, 4]

        residual_gen = (pred_k - prior_k).reshape(B, topk, S)     # [B, K, S]
        residual_pos = (gt_norm[:, None] - prior_k).reshape(B, topk, S)
        topk_dist = mode_rec_all.gather(1, topk_idx)
        tau = max(float(self.mode_refine_tau), 1e-6)
        weight_pos = torch.softmax(-topk_dist.detach() / tau, dim=1)

        loss_drift_vec, drift_info = official_drift_loss(
            gen=residual_gen,
            fixed_pos=residual_pos,
            fixed_neg=None,
            weight_gen=None,
            weight_pos=weight_pos,
            weight_neg=None,
            R_list=self.temperatures,
        )

        raw_drift = loss_drift_vec.mean()

        if self.drift_rec_ratio is None:
            drift_weight = self.drift_weight
        else:
            target_ratio = float(self.drift_rec_ratio)
            base_weight = float(self.drift_weight)
            dynamic_weight = target_ratio * (
                loss_ego_rec.detach() / (raw_drift.detach() + 1e-8)
            )
            drift_weight = max(min(base_weight, float(dynamic_weight.item())), 0.002)

        loss_drift = raw_drift * drift_weight

        if isinstance(drift_info, dict):
            top1_mode_rec = mode_rec_all.gather(1, top1_idx).mean()
            drift_info.update(
                {
                    "meanfuser_topk_raw": raw_drift.detach(),
                    "meanfuser_topk": torch.tensor(float(topk), device=pred_all.device),
                    "meanfuser_top1_mode_rec": top1_mode_rec.detach(),
                    "meanfuser_topk_gen_norm": residual_gen.norm(dim=-1).mean().detach(),
                    "meanfuser_topk_pos_norm": residual_pos.norm(dim=-1).mean().detach(),
                    "meanfuser_topk_gap": (residual_gen - residual_pos).abs().mean().detach(),
                    "meanfuser_topk_pos_entropy": (
                        -(weight_pos * weight_pos.clamp_min(1e-8).log()).sum(dim=1).mean()
                    ).detach(),
                }
            )

        return loss_drift, drift_weight, drift_info, top1_idx
    
    def _compute_train_loss_top(
        self,
        mode_all: torch.Tensor,      # [B, M, T, 4], clean anchor
        prior_all: torch.Tensor,     # [B, M, T, 4], noisy prior / net prior
        pred_all: torch.Tensor,      # [B, M, T, 4]
        gt_norm: torch.Tensor,       # [B, T, 4]
        pred_segments=None,          # [B, M, P, L, 4] for SegModeDecoder23, otherwise None
        pred_arm=None,               # [B, T, 4] or None
        pred_neighbor_dict=None,     # auxiliary neighbor loss dict
        anchor_prior_all: torch.Tensor = None,  # original anchor-gaussian prior before bridge, optional
    ) -> dict:
        if pred_neighbor_dict is None:
            pred_neighbor_dict = {}

        B, M, T, D = mode_all.shape
        device = gt_norm.device
        dtype = gt_norm.dtype
        batch_idx = torch.arange(B, device=device)

        gt_expand = gt_norm[:, None].expand_as(mode_all)

        mode_rec_all = self._rec_matrix(mode_all, gt_expand)      # [B, M]
        prior_rec_all = self._rec_matrix(prior_all, gt_expand)    # [B, M]
        pred_rec_all = self._rec_matrix(pred_all, gt_expand)      # [B, M]
        if getattr(self, "is_random_z_prior", False):
            resp_rec_all = prior_rec_all
        else:
            resp_rec_all = mode_rec_all

        topk = min(max(2, len(self.temperatures) + 1), M)
        topk_idx = resp_rec_all.detach().topk(topk, dim=1, largest=False).indices  # [B, K]
        top1_idx = topk_idx[:, :1]  # [B, 1]

        pred_rec_top1 = pred_rec_all.gather(1, top1_idx).squeeze(1)  # [B]

        # Weak topK reconstruction.
        # Use detached responsibility distance as soft weight.
        pred_rec_topk = pred_rec_all.gather(1, topk_idx)             # [B, K]
        resp_rec_topk = resp_rec_all.gather(1, topk_idx)             # [B, K]

        tau = max(float(self.mode_refine_tau), 1e-6)
        topk_w = torch.softmax(-resp_rec_topk.detach() / tau, dim=1) # [B, K]

        loss_top1_rec = pred_rec_top1.mean() * self.rec_weight
        loss_topk_rec = (topk_w * pred_rec_topk).sum(dim=1).mean() * self.rec_weight

        # Fixed weak coefficient; no config change required.
        # 0.2 is weak enough to avoid pulling all candidates to GT.
        topk_rec_alpha = 0.2
        loss_ego_rec = loss_top1_rec + topk_rec_alpha * loss_topk_rec

        mode_rec_top1 = mode_rec_all.gather(1, top1_idx).squeeze(1)
        prior_rec_top1 = prior_rec_all.gather(1, top1_idx).squeeze(1)

        loss_drift = torch.tensor(0.0, device=device, dtype=dtype)
        drift_weight = float(self.drift_weight)
        drift_info = {}

        if self.use_drift_obj:
            if self.residual_drift_loss:
                loss_drift, drift_weight, drift_info, top1_idx = (
                    self._compute_top_residual_drift_loss(
                        pred_all=pred_all,
                        prior_all=prior_all,
                        gt_norm=gt_norm,
                        mode_rec_all=resp_rec_all,
                        loss_ego_rec=loss_ego_rec,
                    )
                )
            else:
                pred_1 = self._gather_candidates(pred_all, top1_idx)  # [B, 1, T, 4]
                loss_drift, drift_weight, drift_info = (
                    self._compute_absolute_joint_drift_loss(
                        pred_all=pred_1,
                        gt_norm=gt_norm,
                        loss_ego_rec=loss_ego_rec,
                    )
                )

        loss_consistency = torch.tensor(0.0, device=device, dtype=dtype)

        if pred_segments is not None:
            pred_segments_topk = self._gather_candidates(pred_segments, topk_idx)
            cons_mat = self._segment_consistency_matrix(pred_segments_topk)
            loss_consistency = self.consistency_weight * cons_mat.mean()
        
        loss_nonpos_delta_reg = torch.tensor(0.0, device=device, dtype=dtype)

        res_reg_weight = float(getattr(self, "res_reg_weight", 0.0))
        if res_reg_weight > 0 and M > 1:
            nonpos_mask = torch.ones_like(pred_rec_all, dtype=dtype)  # [B, M]
            if self.use_drift_obj and self.residual_drift_loss:
                topk = min(max(2, len(self.temperatures) + 1), M)
                topk_idx = resp_rec_all.detach().topk(topk, dim=1, largest=False).indices
                nonpos_mask.scatter_(dim=1, index=topk_idx, value=0.0)
            else:
                nonpos_mask.scatter_(dim=1, index=top1_idx, value=0.0)

            delta_mag = (pred_all - prior_all).abs().mean(dim=(2, 3))  # [B, M]

            denom = nonpos_mask.sum().clamp_min(1.0)
            loss_nonpos_delta_reg = (
                (delta_mag * nonpos_mask).sum() / denom
            ) * res_reg_weight

        # -------------------------------------------------
        # 7) Prediction candidates for logging / return
        # -------------------------------------------------
        pred_top1 = self._gather_candidates(pred_all, top1_idx).squeeze(1)  # [B, T, 4]

        # Oracle best is only for logging / diagnosis.
        # Do not use this at inference because it depends on GT.
        best_idx = pred_rec_all.argmin(dim=1)  # [B]
        pred_oracle_best = pred_all[batch_idx, best_idx]

        best_mode_rec = mode_rec_all.min(dim=1).values
        best_prior_rec = prior_rec_all.min(dim=1).values
        best_pred_rec = pred_rec_all.min(dim=1).values

        prediction_best = pred_top1

        loss_arm_rec = torch.tensor(0.0, device=device, dtype=dtype)

        if pred_arm is not None:
            loss_arm_rec = (self._rec_scalar(pred_arm, gt_norm) * self.rec_weight * float(self.arm_rec_weight))
            prediction_best = pred_arm

        pred_neighbor_loss = torch.tensor(0.0, device=device, dtype=dtype)

        if pred_neighbor_dict:
            pred_neighbor_loss = pred_neighbor_dict.get("pred_neighbor_loss",pred_neighbor_loss,)

        # -------------------------------------------------
        # 10) Total loss
        # -------------------------------------------------
        loss = (
            loss_ego_rec
            + loss_drift
            + loss_consistency
            + loss_arm_rec
            + pred_neighbor_loss
            + loss_nonpos_delta_reg
        )

        # -------------------------------------------------
        # 11) Output dict
        # -------------------------------------------------
        out = {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
            "loss_drift": loss_drift,
            "loss_consistency": loss_consistency,
            "loss_arm_rec": loss_arm_rec,
            "drift_weight": torch.tensor(drift_weight, device=device, dtype=dtype),
            "loss_nonpos_delta_reg": loss_nonpos_delta_reg,

            # all-candidate diagnostics
            "mode_rec_mean": mode_rec_all.mean(),
            "prior_rec_mean": prior_rec_all.mean(),
            "pred_rec_mean": pred_rec_all.mean(),

            # top-1 positive-mode diagnostics
            "top1_mode_rec_mean": mode_rec_top1.mean(),
            "top1_prior_rec_mean": prior_rec_top1.mean(),
            "top1_pred_rec_mean": pred_rec_top1.mean(),
            "top1_refine_improve_from_prior": (prior_rec_top1 - pred_rec_top1).mean(),
            "top1_idx_mean": top1_idx.float().mean(),

            # oracle diagnostics
            "best_mode_rec_mean": best_mode_rec.mean(),
            "best_prior_rec_mean": best_prior_rec.mean(),
            "best_pred_rec_mean": best_pred_rec.mean(),
            "oracle_refine_improve_from_prior": (best_prior_rec - best_pred_rec).mean(),

            # indices
            "best_idx": best_idx,
            "top1_idx": top1_idx.squeeze(1),

            # predictions
            "prediction_best": prediction_best,
            "prediction_candidate_top1": pred_top1,
            "prediction_candidate_best": pred_oracle_best,

            # all candidates
            "prediction_all": pred_all,
            "mode_all": mode_all,
            "prior_all": prior_all,
        }

        if anchor_prior_all is not None:
            anchor_prior_rec_all = self._rec_matrix(anchor_prior_all, gt_expand)
            out["anchor_prior_rec_mean"] = anchor_prior_rec_all.mean()
            out["best_anchor_prior_rec_mean"] = anchor_prior_rec_all.min(dim=1).values.mean()
            out["best_refine_improve_from_anchor_prior"] = (
                anchor_prior_rec_all.min(dim=1).values - best_pred_rec
            ).mean()

        # -------------------------------------------------
        # 13) Merge auxiliary logs
        # -------------------------------------------------
        out.update(pred_neighbor_dict)

        if self.use_drift_obj:
            out = self._append_drift_info(out, drift_info, device=device)

        return out

    def _compute_joint_residual_drift_loss(
        self,
        pred_all: torch.Tensor,      # [B, M, T, 4]
        prior_all: torch.Tensor,     # [B, M, T, 4]
        gt_norm: torch.Tensor,       # [B, T, 4]
        loss_ego_rec: torch.Tensor,
    ):
        """
        Joint residual drifting for Anchor-Gaussian prior.

        residual_gen_i = pred_i - prior_i
        residual_pos_i = GT     - prior_i

        Important:
            gen is [B, M, S], not [B*M, 1, S].
            This makes all M candidates in one scene form q_theta.
        """
        B, M, T, D = pred_all.shape
        S = T * D

        residual_gen = (pred_all - prior_all).reshape(B, M, S)          # [B, M, S]
        residual_pos = (gt_norm[:, None] - prior_all).reshape(B, M, S)  # [B, M, S]

        loss_drift_vec, drift_info = official_drift_loss(
            gen=residual_gen,
            fixed_pos=residual_pos,
            fixed_neg=None,
            weight_gen=None,
            weight_pos=None,
            weight_neg=None,
            R_list=self.temperatures,
        )

        raw_drift = loss_drift_vec.mean()

        if self.drift_rec_ratio is None:
            drift_weight = self.drift_weight
        else:
            target_ratio = float(self.drift_rec_ratio)
            base_weight = float(self.drift_weight)
            dynamic_weight = target_ratio * (
                loss_ego_rec.detach() / (raw_drift.detach() + 1e-8)
            )
            drift_weight = max(min(base_weight, float(dynamic_weight.item())), 0.002)

        loss_drift = raw_drift * drift_weight

        if isinstance(drift_info, dict):
            drift_info.update(
                {
                    "joint_residual_raw": raw_drift.detach(),
                    "joint_residual_gen_norm": residual_gen.norm(dim=-1).mean().detach(),
                    "joint_residual_pos_norm": residual_pos.norm(dim=-1).mean().detach(),
                    "joint_residual_gap": (residual_gen - residual_pos).abs().mean().detach(),
                }
            )

        return loss_drift, drift_weight, drift_info


    def _compute_absolute_joint_drift_loss(
        self,
        pred_all: torch.Tensor,      # [B, M, T, 4], final predicted trajectories
        gt_norm: torch.Tensor,       # [B, T, 4]
        loss_ego_rec: torch.Tensor,
        mode_weight: torch.Tensor = None,  # [B, M], detached GT responsibility
    ):
        """Official drifting field in prediction space, with soft gradient gating.

        All M modes remain in the attraction-repulsion field. Only the
        *per-mode regression toward the frozen drift target* is reweighted.
        This prevents one GT from supervising unrelated modes equally.
        """
        B, M, T, D = pred_all.shape
        S = T * D
        gen = pred_all.reshape(B, M, S)
        fixed_pos = gt_norm[:, None].reshape(B, 1, S)

        # Keep the original official force and stop-gradient target unchanged.
        target, scale_inputs, drift_info = official_drift_target(
            gen=gen,
            fixed_pos=fixed_pos,
            fixed_neg=None,
            weight_gen=None,
            weight_pos=None,
            weight_neg=None,
            R_list=self.temperatures,
        )
        scale_inputs = scale_inputs.detach()
        per_mode_loss = (gen.float() / scale_inputs - (target / scale_inputs).detach()).square().mean(dim=-1)  # [B, M]

        # Default: identical to official_drift_loss() under uniform weights.
        weight = torch.full_like(per_mode_loss, 1.0 / M)
        if mode_weight is not None:
            if mode_weight.shape != (B, M):
                raise ValueError(f"mode_weight must be [B={B}, M={M}], got {tuple(mode_weight.shape)}")
            responsibility = mode_weight.detach().float().clamp_min(0.0)
            responsibility = responsibility / responsibility.sum(dim=1, keepdim=True).clamp_min(1e-8)
            gate = self.abs_drift_gate_strength
            if not (0.0 <= gate <= 1.0):
                raise ValueError("abs_drift_gate_strength must be within [0, 1]")
            # 75% uniform + 25% responsibility by default; all modes retain
            # a nonzero gradient, limiting single-GT mode collapse pressure.
            weight = (1.0 - gate) * weight + gate * responsibility

        raw_drift = (per_mode_loss * weight).sum(dim=1).mean()

        if self.drift_rec_ratio is None:
            drift_weight = self.drift_weight
        else:
            dynamic_weight = float(self.drift_rec_ratio) * (loss_ego_rec.detach() / (raw_drift.detach() + 1e-8))
            drift_weight = max(min(float(self.drift_weight), float(dynamic_weight.item())), 0.002)
        loss_drift = raw_drift * drift_weight

        if isinstance(drift_info, dict):
            drift_info.update({
                "absolute_joint_raw": raw_drift.detach(),
                "absolute_gen_norm": gen.detach().norm(dim=-1).mean(),
                "absolute_gate_max": weight.max(dim=1).values.mean().detach(),
                "absolute_gate_neff": (1.0 / weight.square().sum(dim=1)).mean().detach(),
            })
        return loss_drift, drift_weight, drift_info

    def _init_anchor_gaussian_std(self):
        std = None

        try:
            raw = torch.load(self.mode_path, map_location="cpu", weights_only=True)
        except TypeError:
            raw = torch.load(self.mode_path, map_location="cpu")
        except Exception:
            raw = None

        if isinstance(raw, dict):
            for key in ["anchor_std", "residual_std", "center_std", "cluster_std","gaussian_std", "std",]:
                if key in raw and torch.is_tensor(raw[key]):
                    std = raw[key].float()
                    break

        M = int(self.full_num_modes)
        T = int(self._future_len)
        D = 4

        if std is None:
            std = torch.full((M, T, D), float(self.noise_std), dtype=self.mode_bank_full.dtype)

        else:
            std = std.float()

            if std.ndim == 0:
                std = torch.full((M, T, D), float(std.item()), dtype=torch.float32)

            elif std.ndim == 1:
                if std.shape[0] == M:
                    std = std[:, None, None].expand(M, T, D).contiguous()
                elif std.shape[0] == D:
                    std = std[None, None, :].expand(M, T, D).contiguous()
                else:
                    raise ValueError(f"Unsupported std shape: {tuple(std.shape)}")

            elif std.ndim == 2:
                if std.shape == (M, D):
                    std = std[:, None, :].expand(M, T, D).contiguous()
                elif std.shape == (T, D):
                    std = std[None, :, :].expand(M, T, D).contiguous()
                else:
                    raise ValueError(f"Unsupported std shape: {tuple(std.shape)}")

            elif std.ndim == 3:
                if std.shape[0] != M and std.shape[0] >= M:
                    std = std[:M]

                if std.shape[0] != M or std.shape[-1] != D:
                    raise ValueError(
                        f"std shape mismatch: got {tuple(std.shape)}, "
                        f"expected [M={M}, T, 4] or [M={M}, 1, 4]"
                    )

                if std.shape[1] == 1:
                    std = std.expand(M, T, D).contiguous()
                elif std.shape[1] >= T:
                    std = std[:, :T, :].contiguous()
                else:
                    raise ValueError(f"std temporal length too short: got {std.shape[1]}, expected >= {T}")
            else:
                raise ValueError(f"Unsupported std shape: {tuple(std.shape)}")

        std = std.to(dtype=self.mode_bank_full.dtype).clamp_min(1e-6)
        self.register_buffer("mode_bank_std_full", std.contiguous(), persistent=False)


    def _expand_mode_bank_std_full(self, batch_size: int) -> torch.Tensor:
        return self.mode_bank_std_full[None].expand(batch_size, -1, -1, -1)

    def _sample_bridge_lowfreq_noise(self, ref, sigma):
        """Low-frequency Gaussian Bridge noise on incremental states [B, M, T, 4].

        XY increments have zero temporal sum, preventing a random terminal
        position drift. Bound the expected cumulative-position variance at
        every time step by that of the original iid Gaussian noise.
        """
        B, M, T, D = ref.shape
        calc_dtype = torch.float32 if ref.dtype in (torch.float16, torch.bfloat16) else ref.dtype
        std = torch.as_tensor(sigma, device=ref.device, dtype=calc_dtype).expand(B, M, T, D)

        raw_std = std

        # Preserve the original 11-frame smoothing of the variance envelope.
        window = min(11, T if T % 2 else T - 1)
        if window > 1:
            half = window // 2
            power = std.square().permute(0, 1, 3, 2).reshape(B * M * D, 1, T)
            power = F.avg_pool1d(
                F.pad(power, (half, half), mode="replicate"),
                kernel_size=window,
                stride=1,
            )
            std = power.sqrt().reshape(B, M, D, T).permute(0, 1, 3, 2)

        K = min(3, T)
        t = torch.arange(T, device=ref.device, dtype=calc_dtype)
        k = torch.arange(K, device=ref.device, dtype=calc_dtype)
        basis = torch.cos(torch.pi * k[:, None] * (t[None, :] + 0.5) / T)
        basis = basis / basis.square().sum(dim=0, keepdim=True).sqrt().clamp_min(1e-6)
        eps = torch.randn(B, M, D, K, device=ref.device, dtype=calc_dtype)
        z = torch.einsum("bmdk,kt->bmtd", eps, basis)
        noise = z * std

        # XY: eliminate the DC component *after* multiplying by sigma(t).
        # This guarantees sum_t noise_xy(t) == 0 up to floating-point error.
        noise_xy = noise[..., :2] - noise[..., :2].mean(dim=2, keepdim=True)

        # Control position-space covariance, since XY represents increments.
        # A[t,k] is the linear mapping from Gaussian coefficients to a
        # zero-mean temporal increment sequence.
        A = std[..., :2].unsqueeze(-1) * basis.T[None, None, :, None, :]
        A = A - A.mean(dim=2, keepdim=True)

        # Expected squared position deviation after integrating the new noise.
        # For original iid Gaussian increments it equals cumsum_t sigma(t)^2.
        colored_position_var = A.cumsum(dim=2).square().sum(dim=-1)
        iid_position_var = raw_std[..., :2].square().cumsum(dim=2)

        # Single deterministic scale per candidate and coordinate. Choose the
        # largest gain that never exceeds the iid position variance at *any*
        # time. This bounds intermediate drift, rather than the endpoint only.
        max_colored_var = colored_position_var.amax(dim=2)
        gain = (iid_position_var / colored_position_var.clamp_min(1e-12)).amin(dim=2).sqrt()
        gain = torch.where(max_colored_var > 1e-12, gain, torch.zeros_like(gain))
        noise_xy = noise_xy * gain[:, :, None, :]

        # Keep the original low-frequency heading noise. Bridge renormalizes
        # (cos, sin) after interpolation in _build_bridge_prior().
        noise = torch.cat((noise_xy, noise[..., 2:]), dim=-1)
        return noise.to(ref.dtype)

    def _sample_anchor_gaussian_prior(
        self,
        mode_all: torch.Tensor,       # [B, M, T, 4]
        is_cfg_pair: bool = False,
    ):
        B = mode_all.shape[0]

        sigma_all = self._expand_mode_bank_std_full(B).to(
            device=mode_all.device,
            dtype=mode_all.dtype,
        )

        def _sample_scaled_noise():
            if is_cfg_pair:
                B0 = B // 2
                eps_base = torch.randn_like(mode_all[:B0])
                noise_base = eps_base * sigma_all[:B0]
                return torch.cat([noise_base, noise_base], dim=0)
            else:
                return torch.randn_like(mode_all) * sigma_all

        if self.prior_type == "fixed_anchor":
            noise_all = torch.zeros_like(mode_all)
            prior_all = mode_all.clone()
        elif self.prior_type == "anchor_gaussian":
            noise_all = _sample_scaled_noise()
            prior_all = mode_all + noise_all
        elif self.prior_type == "anchor_gaussian2":
            # Hybrid low-frequency prior: a common multiplicative speed factor
            # plus a smooth additive residual for unrepresented directions.
            # In particular, a zero-displacement anchor can now move.
            _, M, T, _ = mode_all.shape
            calc_dtype = torch.float32 if mode_all.dtype in (torch.float16, torch.bfloat16) else mode_all.dtype
            anchor_xy = mode_all[..., :2].to(calc_dtype)
            sigma_xy = sigma_all[..., :2].to(calc_dtype).clamp_min(0.0)

            K = min(3, T)
            t = torch.arange(T, device=mode_all.device, dtype=calc_dtype)
            k = torch.arange(K, device=mode_all.device, dtype=calc_dtype)
            basis = torch.cos(torch.pi * k[:, None] * (t[None, :] + 0.5) / T)
            basis = basis / basis.square().sum(dim=0, keepdim=True).sqrt().clamp_min(1e-6)

            # Independent low-frequency coefficients: 1 multiplicative field
            # shared by x/y, and 2 additive fields (one per XY coordinate).
            B0 = B // 2 if is_cfg_pair else B
            eps = torch.randn(B0, M, 3, K, device=mode_all.device, dtype=calc_dtype)
            if is_cfg_pair:
                eps = torch.cat((eps, eps), dim=0)
            z = torch.einsum("bmdk,kt->bmtd", eps, basis)
            z_mul, z_add = z[..., 0], z[..., 1:3]

            # Per-coordinate variance budget. Keep multiplicative variance
            # <= sigma_xy^2 on *both* axes, leaving a nonnegative remainder.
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

            # Positive speed scaling. At q<=0.25, truncation requires |z|>3;
            # this causes only a small marginal-variance calibration error.
            scale = (1.0 + q * z_mul).clamp(0.25, 1.75)
            delta_xy = anchor_xy * (scale[..., None] - 1.0) + add_std_xy * z_add
            prior_all = mode_all.clone()
            prior_all[..., :2] = (anchor_xy + delta_xy).to(mode_all.dtype)
            noise_all = prior_all - mode_all
        elif self.prior_type == "random_z":
            noise_all = _sample_scaled_noise()
            prior_all = noise_all

        else:
            raise ValueError(f"Unsupported prior_type={self.prior_type}")

        cs = F.normalize(prior_all[..., 2:4], dim=-1, eps=1e-6)
        prior_all = torch.cat([prior_all[..., :2], cs], dim=-1)

        return prior_all, noise_all, sigma_all
    
    def _get_cfg_flags(self, inputs, B: int, device):
        # Return cfg_flags with shape [B]. 1: conditioned 0: unconditioned
        cfg_flags = inputs.get("cfg_flags", None)
        if cfg_flags is None:
            cfg_flags = torch.ones(B, device=device, dtype=torch.long)
        else:
            cfg_flags = cfg_flags.view(-1).to(device=device, dtype=torch.long)
        return cfg_flags

    def _is_cfg_inference_pair(self, cfg_flags: torch.Tensor, B: int) -> bool:
        """
        判断当前 batch 是否是 CFG 推理结构:
            [cond batch, uncond batch]
            cfg_flags = [1...1, 0...0]
        """
        if self.training or not self.use_cfg_cond or cfg_flags is None or B % 2 != 0 or cfg_flags.numel() != B:
            return False

        B0 = B // 2
        is_cond_first = torch.all(cfg_flags[:B0] == 1).item()
        is_uncond_second = torch.all(cfg_flags[B0:] == 0).item()

        return bool(is_cond_first and is_uncond_second)


    def _slice_inputs_for_cfg_score(self, inputs: dict, B0: int) -> dict:
        # CFG 推理时 inputs 已经被扩展成 2B.PDM 评分应该只用前 B 个 conditioned inputs。
        out = {}
        for k, v in inputs.items():
            if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 2 * B0:
                out[k] = v[:B0]
            else:
                out[k] = v

        if "cfg_flags" in out and torch.is_tensor(out["cfg_flags"]):
            out["cfg_flags"] = torch.ones(
                B0,
                device=out["cfg_flags"].device,
                dtype=out["cfg_flags"].dtype,
            )

        return out

    def _build_candidate_cross_attn_dist(
        self,
        traj: torch.Tensor,              # [B, M, T, 4], same coordinate frame as scene_loc
        scene_loc: torch.Tensor,         # [B, N_scene, 2]
        scene_mask: torch.Tensor = None, # [B, N_scene], True means invalid
    ) -> torch.Tensor:
        """
        Build candidate-specific distance from each mode trajectory to each scene token.
        Return:
            [B, M, N_scene] if reduce over time
            or [B, M, T', N_scene] if cand_attn_dist_reduce == "none"
        Recommended first version:
            reduce = "min"
            source = "anchor"
        """
        traj = traj.detach()
        scene_loc = scene_loc.detach()

        B, M, T, D = traj.shape
        _, N_scene, _ = scene_loc.shape

        traj_xy = traj[..., :2]  # [B, M, T, 2]

        # Optional temporal downsample to reduce memory.
        traj_xy = traj_xy[:, :, ::2, :]  # [B, M, T', 2]
        T_sub = traj_xy.shape[2]

        dist = torch.cdist(traj_xy.reshape(B, M * T_sub, 2), scene_loc,p=2,)# [B, M*T', N_scene]
        dist = dist.view(B, M, T_sub, N_scene)# [B, M, T', N_scene]

        # Normalize and clip.
        if self.attn_dist_scale > 0:
            dist = dist / self.attn_dist_scale

        if self.attn_dist_clip > 0:
            dist = dist.clamp(max=self.attn_dist_clip)

        if scene_mask is not None:
            scene_mask = scene_mask.bool()
            dist = dist.masked_fill(scene_mask[:, None, None, :],self.attn_dist_clip,)

        reduce_mode = "min"
        if reduce_mode == "min":
            # A scene token is important if it is close to any point of this candidate trajectory.
            dist = dist.min(dim=2).values  # [B, M, N_scene]
        elif reduce_mode == "mean":
            dist = dist.mean(dim=2)        # [B, M, N_scene]
        elif reduce_mode == "last":
            dist = dist[:, :, -1, :]       # [B, M, N_scene]
        return dist


    def _compute_pred_neighbor_loss(self, inputs, encoder_outputs, route_ctx):
        loss_dict={}
        if self.use_pred_neighbor and "neighbors_future_gt" in inputs:
            aux_loss, aux_logs = self.pred_neighbor_head.compute_loss(
                encoder_outputs=encoder_outputs,
                inputs=inputs,
                route_ctx=route_ctx,
                cfg_flags=inputs.get("cfg_flags", None),
            )
            loss_dict["pred_neighbor_loss"] = self.pred_neighbor_weight * aux_loss
            for k, v in aux_logs.items():
                loss_dict[k] = v
            
        return loss_dict

    def _compute_train_loss(
        self,
        mode_all: torch.Tensor,      # [B, M, T, 4]
        prior_all: torch.Tensor,      # [B, M, T, 4]
        pred_all: torch.Tensor,     # [B, M, T, 4]
        gt_norm: torch.Tensor,       # [B, T, 4]
        pred_segments=None,
        pred_arm = None,
        pred_neighbor_dict=None,
        anchor_prior_all: torch.Tensor = None
    ) -> dict:       
       
        if self.use_top_supervision:
            return self._compute_train_loss_top(
                mode_all=mode_all,
                prior_all=prior_all,
                pred_all=pred_all,
                gt_norm=gt_norm,
                pred_segments=pred_segments,
                pred_arm=pred_arm,
                pred_neighbor_dict=pred_neighbor_dict,
                anchor_prior_all=anchor_prior_all,
            )
        if pred_neighbor_dict is None:
            pred_neighbor_dict = {}     
        B, M, T, D = mode_all.shape
        batch_idx = torch.arange(B, device=gt_norm.device)

        gt_expand = gt_norm[:, None].expand_as(mode_all)

        # -------------------------------------------------
        # 2) Responsibility / reconstruction
        # -------------------------------------------------
        mode_rec_all = self._rec_matrix(mode_all, gt_expand)
        prior_rec_all = self._rec_matrix(prior_all, gt_expand)
        pred_rec_all = self._rec_matrix(pred_all, gt_expand)
        if getattr(self, "is_random_z_prior", False):
            resp_rec_all = prior_rec_all
        else:
            resp_rec_all = mode_rec_all

        
        tau = max(float(self.mode_refine_tau), 1e-6)
        soft_w = torch.softmax(-resp_rec_all.detach() / tau, dim=1)
        uni_w = torch.full_like(soft_w, 1.0 / M)

        rec_w = self.mode_uniform_weight * uni_w + (1.0 - self.mode_uniform_weight) * soft_w
        rec_w = rec_w / rec_w.sum(dim=1, keepdim=True).clamp_min(1e-6)

        loss_ego_rec = (rec_w * pred_rec_all).sum(dim=1).mean() * self.rec_weight

        # -------------------------------------------------
        # 3) Drift loss
        # -------------------------------------------------
        loss_drift = torch.tensor(0.0, device=gt_norm.device, dtype=gt_norm.dtype,)
        drift_weight = float(self.drift_weight)

        if self.use_drift_obj:
            if self.residual_drift_loss:
                loss_drift, drift_weight, drift_info = self._compute_joint_residual_drift_loss(
                    pred_all=pred_all,
                    prior_all=prior_all,
                    gt_norm=gt_norm,
                    loss_ego_rec=loss_ego_rec,
                )    
            else:
                loss_drift, drift_weight, drift_info = self._compute_absolute_joint_drift_loss(
                    pred_all=pred_all,
                    gt_norm=gt_norm,
                    loss_ego_rec=loss_ego_rec,
                    mode_weight=rec_w if self.prior_type == "anchor_gaussian2" else None,
                )

        # 6) Segment consistency, only for SegModeDecoder3
        loss_consistency = torch.tensor(0.0, device=gt_norm.device, dtype=gt_norm.dtype,)

        if pred_segments is not None:
            # pred_segments must be prior_seg_all + delta_seg.
            cons_mat = self._segment_consistency_matrix(pred_segments)  # [B, M]
            loss_consistency = self.consistency_weight * cons_mat.mean()


        best_idx = pred_rec_all.argmin(dim=1)
        pred_best = pred_all[batch_idx, best_idx]

        best_mode_rec = mode_rec_all.min(dim=1).values
        best_prior_rec = prior_rec_all.min(dim=1).values
        best_pred_rec = pred_rec_all.min(dim=1).values

        prediction_best = pred_best
        loss_arm_rec = torch.tensor(0.0, device=gt_norm.device, dtype=gt_norm.dtype,)
        if pred_arm is not None:
            loss_arm_rec = self._rec_scalar(pred_arm, gt_norm) * self.rec_weight * float(self.arm_rec_weight)
            prediction_best = pred_arm
        
        pred_neighbor_loss = torch.tensor(0.0, device=gt_norm.device, dtype=gt_norm.dtype,)
        if pred_neighbor_dict:
            pred_neighbor_loss = pred_neighbor_dict['pred_neighbor_loss']

        loss = (loss_ego_rec + loss_drift + loss_consistency + loss_arm_rec + pred_neighbor_loss) # + loss_res_reg + loss_feas )

        out = {
            "loss": loss,
            "loss_ego_rec": loss_ego_rec,
            "loss_drift": loss_drift,
            # "loss_res_reg": loss_res_reg,
            # "loss_feas": loss_feas,
            "loss_consistency": loss_consistency,
            "loss_arm_rec": loss_arm_rec,
            "drift_weight": torch.tensor(drift_weight, device=gt_norm.device),

            "mode_rec_mean": mode_rec_all.mean(),
            "prior_rec_mean": prior_rec_all.mean(),
            "pred_rec_mean": pred_rec_all.mean(),

            "best_mode_rec_mean": best_mode_rec.mean(),
            "best_prior_rec_mean": best_prior_rec.mean(),
            "best_pred_rec_mean": best_pred_rec.mean(),

            "mean_refine_improve_from_prior": (prior_rec_all - pred_rec_all).mean(),
            "best_refine_improve_from_prior": (best_prior_rec - best_pred_rec).mean(),

            "best_idx": best_idx,
            "prediction_best": prediction_best,
            "prediction_candidate_best": pred_best,

            "prediction_all": pred_all,
            "mode_all": mode_all,
            "prior_all": prior_all,
            # "delta_all": delta_all,
        }
        if anchor_prior_all is not None:
            anchor_prior_rec_all = self._rec_matrix(anchor_prior_all, gt_expand)
            out["anchor_prior_rec_mean"] = anchor_prior_rec_all.mean()
            out["best_anchor_prior_rec_mean"] = anchor_prior_rec_all.min(dim=1).values.mean()
            out["best_refine_improve_from_anchor_prior"] = (
                anchor_prior_rec_all.min(dim=1).values - best_pred_rec
            ).mean()
        out.update(pred_neighbor_dict)
        if self.use_drift_obj:
            out = self._append_drift_info(out, drift_info, device=gt_norm.device)
        return out
    
    def _build_bridge_prior(
        self,
        prior_all: torch.Tensor,       # [B, M, T, 4]
        gt_norm: torch.Tensor = None,  # [B, T, 4]
        sigma_all: torch.Tensor = None, # [B, M, T, 4] or [M, T, 4]
        mode_all: torch.Tensor = None,  # [B, M, T, 4], clean anchor for top-K selection
    ):
        """
        One-step Anchor-Gaussian Bridge Prior.

        Training:
            x_bridge = lambda * prior + (1 - lambda) * GT + c(lambda) * eps

        Inference:
            return original prior.

        lambda = 1   -> original anchor-Gaussian prior
        lambda = 0   -> GT
        """

        if ((not self.training) or (not self.use_bridge_prior) or gt_norm is None or int(getattr(self, "epoch", 0)) < int(self.bridge_warmup_epoch)):
            logs = {"bridge_enabled": torch.tensor(0.0, device=prior_all.device, dtype=prior_all.dtype)}
            return prior_all, logs

        B, M, T, D = prior_all.shape
        device = prior_all.device
        dtype = prior_all.dtype

        if self.use_top_supervision and self.use_drift_obj and self.residual_drift_loss and mode_all is not None:
            gt_expand = gt_norm[:, None].expand_as(mode_all)
            mode_rec_all = self._rec_matrix(mode_all, gt_expand)
            topk = min(max(2, len(self.temperatures) + 1), M)
            topk_idx = mode_rec_all.detach().topk(topk, dim=1, largest=False).indices

            lmin = float(self.bridge_lambda_min)
            lmax = float(self.bridge_lambda_max)
            lmin = max(0.0, min(1.0, lmin))
            lmax = max(lmin, min(1.0, lmax))

            lam = torch.empty(B, 1, 1, 1, device=device, dtype=dtype).uniform_(lmin, lmax)
            bridge_scale = torch.sqrt((lam * (1.0 - lam)).clamp_min(0.0))

            prior_k = self._gather_candidates(prior_all, topk_idx)
            gt_k = gt_norm[:, None].expand_as(prior_k)

            if sigma_all is None:
                sigma_k = float(getattr(self, "noise_std", 0.1))
                if self.prior_type == "anchor_gaussian2":
                    noise_k = self._sample_bridge_lowfreq_noise(prior_k, sigma_k)
                else:
                    noise_k = torch.randn_like(prior_k) * sigma_k
            else:
                sigma = sigma_all.to(device=device, dtype=dtype)
                if sigma.dim() == 3:
                    sigma = sigma[None].expand_as(prior_all)
                sigma_k = self._gather_candidates(sigma, topk_idx)
                if self.prior_type == "anchor_gaussian2":
                    noise_k = self._sample_bridge_lowfreq_noise(prior_k, sigma_k)
                else:
                    noise_k = torch.randn_like(prior_k) * sigma_k
                

            bridge_k = lam * prior_k + (1.0 - lam) * gt_k
            bridge_k = bridge_k + float(self.bridge_noise_scale) * bridge_scale * noise_k

            bridge_prior = prior_all.clone()
            topk_index = topk_idx[:, :, None, None].expand(-1, -1, T, D)
            bridge_prior.scatter_(dim=1, index=topk_index, src=bridge_k)

            if bridge_prior.shape[-1] >= 4:
                bridge_prior = bridge_prior.clone()
                bridge_prior[..., 2:4] = F.normalize(
                    bridge_prior[..., 2:4],
                    p=2,
                    dim=-1,
                    eps=1e-6,
                )

            top1_idx = topk_idx[:, :1]
            logs = {
                "bridge_enabled": torch.tensor(1.0, device=device, dtype=dtype),
                "bridge_local_topk": torch.tensor(float(topk), device=device, dtype=dtype),
                "bridge_lambda_mean": lam.mean().detach(),
                "bridge_lambda_min": lam.min().detach(),
                "bridge_lambda_max": lam.max().detach(),
                "bridge_noise_scale": torch.tensor(float(self.bridge_noise_scale), device=device, dtype=dtype),
                "bridge_top1_mode_rec": mode_rec_all.gather(1, top1_idx).mean().detach(),
            }

            return bridge_prior, logs

        if self.use_top_supervision:
            logs = {
                "bridge_enabled": torch.tensor(0.0, device=device, dtype=dtype),
                "bridge_local_topk": torch.tensor(0.0, device=device, dtype=dtype),
            }
            return prior_all, logs

        lmin = float(self.bridge_lambda_min)
        lmax = float(self.bridge_lambda_max)
        lmin = max(0.0, min(1.0, lmin))
        lmax = max(lmin, min(1.0, lmax))

        lam = torch.empty(B, 1, 1, 1, device=device, dtype=dtype).uniform_(lmin, lmax)
        gt_expand = gt_norm[:, None].expand_as(prior_all)

        # Bridge noise: zero at endpoints, largest near lambda=0.5.
        bridge_scale = torch.sqrt((lam * (1.0 - lam)).clamp_min(0.0))

        if sigma_all is None:
            sigma = float(getattr(self, "noise_std", 0.1))
            if self.prior_type == "anchor_gaussian2":
                noise = self._sample_bridge_lowfreq_noise(prior_all, sigma)
            else:
                noise = torch.randn_like(prior_all) * sigma
        else:
            sigma = sigma_all.to(device=device, dtype=dtype)
            if sigma.dim() == 3:
                sigma = sigma[None].expand_as(prior_all)
            if self.prior_type == "anchor_gaussian2":
                noise = self._sample_bridge_lowfreq_noise(prior_all, sigma)
            else:
                noise = torch.randn_like(prior_all) * sigma

        bridge_prior = lam * prior_all + (1.0 - lam) * gt_expand
        bridge_prior = bridge_prior + float(self.bridge_noise_scale) * bridge_scale * noise

        # Important: cos/sin should remain normalized.
        if bridge_prior.shape[-1] >= 4:
            bridge_prior = bridge_prior.clone()
            bridge_prior[..., 2:4] = F.normalize(bridge_prior[..., 2:4], p=2, dim=-1, eps=1e-6,)

        logs = {
            "bridge_enabled": torch.tensor(1.0, device=device, dtype=dtype),
            "bridge_lambda_mean": lam.mean().detach(),
            "bridge_lambda_min": lam.min().detach(),
            "bridge_lambda_max": lam.max().detach(),
            "bridge_noise_scale": torch.tensor(float(self.bridge_noise_scale), device=device, dtype=dtype),
        }

        return bridge_prior, logs
    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, encoder_outputs, inputs):
        ego_neighbor_encoding, route_lanes, _ = self._extract_common_inputs(encoder_outputs, inputs)
        cond_padding_mask = encoder_outputs.get("encoding_mask", None)
        cross_attn_dist = encoder_outputs.get("cross_attn_dist", None)
        scene_loc = encoder_outputs.get("scene_loc", None)
        self.epoch = inputs["epoch"] if "epoch" in inputs else 0

        B = ego_neighbor_encoding.shape[0]
        T = self._future_len
        M = self.full_num_modes
        device = ego_neighbor_encoding.device

        cfg_flags = self._get_cfg_flags(inputs, B=B, device=device)
        is_cfg_pair = self._is_cfg_inference_pair(cfg_flags, B)

        if self.is_basic_regression:
            mode_all = self.basic_mode_query[None].expand(B, -1, -1, -1).to(
                device=device,
                dtype=ego_neighbor_encoding.dtype,
            ).detach()
        else:
            mode_all = self._expand_mode_bank_full(B, world=False)   # [B, M, T, 4]
        route_ctx = self.drift_net.route_encoder(route_lanes)

        # -------------------------------------------------
        # 1) Anchor-Gaussian prior
        # -------------------------------------------------
        gt_traj = None
        bridge_logs = {}

        if self.is_basic_regression:
            net_prior_all = self._sample_learned_query_prior(
                batch_size=B,
                device=device,
                dtype=ego_neighbor_encoding.dtype,
            )
            prior_all = net_prior_all
            sigma_all = torch.zeros_like(net_prior_all)

        else:
            prior_all, noise_all, sigma_all = self._sample_anchor_gaussian_prior(
                mode_all=mode_all,
                is_cfg_pair=is_cfg_pair,
            )
            net_prior_all = prior_all

            if self.training:
                gt_traj = inputs["sampled_trajectories"][:, :self._future_len]
                net_prior_all, bridge_logs = self._build_bridge_prior(
                    prior_all=prior_all,
                    gt_norm=gt_traj,
                    sigma_all=sigma_all,
                    mode_all=mode_all,
                )

        # -------------------------------------------------
        # 2) Candidate-specific distance bias
        # Must use cumulative/world xy, not normalized incremental.
        # -------------------------------------------------
        if (self.enable_attn_dist and self.enable_anchor_dist and scene_loc is not None):
            if self.attn_dist_source == "anchor":
                dist_traj = self._expand_mode_bank_full(B, world=True)
            else:
                dist_traj = self._postprocess_prediction(prior_all)

            cross_attn_dist = self._build_candidate_cross_attn_dist(
                traj=dist_traj,
                scene_loc=scene_loc,
                scene_mask=cond_padding_mask,
            )

        # -------------------------------------------------
        # 3) prior -> delta -> pred
        # -------------------------------------------------
        decoder_out = self.drift_net.forward_modes(
            z=net_prior_all,
            cross_c=ego_neighbor_encoding,
            route_encoding=route_ctx,
            cond_padding_mask=cond_padding_mask,
            cfg_flags=cfg_flags if self.use_cfg_cond else None,
            cross_attn_dist=cross_attn_dist,
        ).reshape(B, M, T, 4)
        if self.is_basic_regression:
            xy = decoder_out[..., :2]
            cs = F.normalize(decoder_out[..., 2:4], dim=-1, eps=1e-6)
            pred_all = torch.cat([xy, cs], dim=-1)
            delta_all = pred_all
        else:
            delta_all = decoder_out
            pred_all = net_prior_all + delta_all
        
        pred_arm, arm_aux = (self.arm_head(pred_cand=pred_all.detach(), scene_tokens=ego_neighbor_encoding, scene_mask=cond_padding_mask,
        )) if self.use_arm_head else (None,{})
        # -------------------------------------------------
        # Train
        # -------------------------------------------------
        if self.training:
            gt_traj = inputs["sampled_trajectories"][:, :self._future_len]
            
            pred_neighbor_dict = self._compute_pred_neighbor_loss(inputs, encoder_outputs, route_ctx)
            if self.is_basic_regression:
                mode_all = pred_all.detach()
                net_prior_all = pred_all.detach()
                prior_all = pred_all.detach()

            if self.is_random_z_prior:
                mode_all = torch.zeros_like(mode_all)
                prior_all = None

            loss_dict = self._compute_train_loss(
                mode_all=mode_all,
                prior_all=net_prior_all,
                pred_all=pred_all,
                gt_norm=gt_traj,
                pred_arm=pred_arm,
                pred_neighbor_dict=pred_neighbor_dict,
                anchor_prior_all=prior_all
            )
            loss_dict.update(bridge_logs)
            pred_best = loss_dict.pop("prediction_best")
            anchor_prior_world = (None if prior_all is None else self._postprocess_prediction(prior_all))

            return {
                "prediction": pred_best,
                "pred_all": pred_all,
                "prediction_all": loss_dict["prediction_all"],
                "mode_all": loss_dict["mode_all"],
                "prior_all": loss_dict["prior_all"],
                "anchor_prior_all": anchor_prior_world,
                "delta_all": delta_all,
                "target": gt_traj,
                "cfg_flags": cfg_flags,
                **loss_dict,
            }

        # -------------------------------------------------
        # Inference
        # -------------------------------------------------
        score_inputs = inputs
        if is_cfg_pair:
            B0 = B // 2

            mode_cond = mode_all[:B0]
            prior_cond = prior_all[:B0]
            delta_cond = delta_all[:B0]
            delta_uncond = delta_all[B0:]

            cfg_weight = float(inputs.get("cfg_weight", self.cfg_weight))
            delta_guided = delta_uncond + cfg_weight * (delta_cond - delta_uncond)

            mode_all = mode_cond
            prior_all = prior_cond
            delta_all = delta_guided
            B = B0
            pred_all = prior_all + delta_all

            ego_neighbor_encoding = ego_neighbor_encoding[:B0]
            cond_padding_mask = cond_padding_mask[:B0] if cond_padding_mask is not None else None

            score_inputs = self._slice_inputs_for_cfg_score(inputs, B0)

        pred_world_all = self._postprocess_prediction(pred_all)

        if self.is_basic_regression:
            mode_all = pred_all.detach()
            prior_all = pred_all.detach()
        if self.is_random_z_prior:
            mode_all = torch.zeros_like(prior_all)

        outputs = {
            "pred_all": pred_all,
            "prediction_all": pred_world_all,
            "mode_all": self._postprocess_prediction(mode_all),
            "prior_all": self._postprocess_prediction(prior_all),
            "delta_all": delta_all,
            "candidate_scores": None,
            "best_idx": None,
            "prediction_rerank": None,
            "cfg_used": torch.tensor(is_cfg_pair, device=pred_world_all.device),
            "cfg_weight": torch.tensor(self.cfg_weight, device=pred_world_all.device),
            "scorer_scene_tokens": ego_neighbor_encoding.detach(),
            "scorer_route_ctx": route_ctx.detach() if route_ctx is not None else None,
            # **score_dict,
        }

        if self.use_arm_head:
            pred_arm_world = self._postprocess_prediction(pred_arm)
            outputs["prediction"] = pred_arm_world
            outputs["prediction_arm"] = pred_arm_world
            for k, v in arm_aux.items():
                outputs[k] = v
        else:
            outputs["prediction"] = pred_world_all[:, 0]

        return outputs

class SegModeDecoder23(ModeDecoder23):

    def __init__(self, config):
        super().__init__(config)
        stride = self.action_len - self.action_overlap
        future_len = int(config.future_len)
        self.num_segments = (future_len - self.action_len) // stride + 1
        
        self.drift_net = DriftTransformerSegMode(
            route_encoder=self.build_route_encoder(config),
            depth=config.decoder_depth,
            action_len=self.action_len,
            action_overlap=self.action_overlap,
            num_segments=self.num_segments,
            state_dim=4,
            hidden_dim=config.hidden_dim,
            heads=config.num_heads,
            dropout=config.decoder_drop_path_rate,
            mlp_ratio=getattr(config, "mlp_ratio", 4.0),
            use_ego_cond=False,
            enable_attn_dist=self.enable_attn_dist,
            attn_key_token_num=self.scene_token_num,
            enable_anchor_dist=self.enable_anchor_dist,
        )

        self.segment_starts = segment_starts(future_len, self.action_len, self.action_overlap)

        mode_bank_segments_full = segmentize_full_modes(
            self.mode_bank_full,
            self.segment_starts,
            self.action_len
        )  # [M, P, L, 4]

        self.register_buffer(
            "mode_bank_segments_full",
            mode_bank_segments_full.contiguous(),
            persistent=False,
        )
        mode_bank_world_segments_full = segmentize_full_modes(
            self.mode_bank_world_full,
            self.segment_starts,
            self.action_len,
        )  # [M, P, L, 4], cumulative meter xy

        self.register_buffer(
            "mode_bank_world_segments_full",
            mode_bank_world_segments_full.contiguous(),
            persistent=False,
        )
    
    def _expand_mode_bank_world_segments_full(self, batch_size: int) -> torch.Tensor:
        return self.mode_bank_world_segments_full[None].expand(
            batch_size, -1, -1, -1, -1
        )

    def _build_candidate_segment_cross_attn_dist(
        self,
        traj_seg: torch.Tensor,           # [B, M, P, L, 4]
        scene_loc: torch.Tensor,          # [B, N_scene, 2]
        scene_mask: torch.Tensor = None,  # [B, N_scene], True means invalid
    ) -> torch.Tensor:
        """
        Build segment-specific candidate-to-scene distance.
        Compared with ModeDecoder3:
            old: [B, M, T, 4]    -> [B, M, N]
            new: [B, M, P, L, 4] -> [B, M, P, N]
        Return: [B, M, P, N_scene]
        """
        traj_seg = traj_seg.detach()
        scene_loc = scene_loc.detach()

        B, M, P, L, D = traj_seg.shape
        B2, N_scene, C = scene_loc.shape

        if B2 != B or C != 2:
            raise ValueError(f"scene_loc shape mismatch: got {scene_loc.shape}, "f"expected [B={B}, N_scene, 2]")
        traj_xy = traj_seg[..., :2]  # [B, M, P, L, 2]
        dist_list = []
        for p in range(P):
            seg_xy = traj_xy[:, :, p, :, :].contiguous() # [B, M, L, 2]
            # Optional but consistent with ModeDecoder3 temporal downsampling.
            seg_xy = seg_xy[:, :, ::2, :].contiguous()
            L_sub = seg_xy.shape[2]
            # [B, M*L_sub, 2] x [B, N_scene, 2] -> [B, M*L_sub, N_scene]
            dist_p = torch.cdist(seg_xy.reshape(B, M * L_sub, 2), scene_loc, p=2,)
            # [B, M, L_sub, N_scene] -> [B, M, N_scene]
            dist_p = dist_p.view(B, M, L_sub, N_scene).min(dim=2).values
            dist_list.append(dist_p)

        # [B, M, P, N_scene]
        dist = torch.stack(dist_list, dim=2)

        # Normalize and clip: reuse existing ModeDecoder3 config
        if self.attn_dist_scale > 0:
            dist = dist / self.attn_dist_scale

        if self.attn_dist_clip > 0:
            dist = dist.clamp(max=self.attn_dist_clip)

        if scene_mask is not None:
            scene_mask = scene_mask.bool()
            dist = dist.masked_fill(scene_mask[:, None, None, :], self.attn_dist_clip,)

        return dist

    def forward(self, encoder_outputs, inputs):
        ego_neighbor_encoding, route_lanes, _ = self._extract_common_inputs(
            encoder_outputs, inputs
        )
        cond_padding_mask = encoder_outputs.get("encoding_mask", None)
        cross_attn_dist = encoder_outputs.get("cross_attn_dist", None)
        scene_loc = encoder_outputs.get("scene_loc", None)

        self.epoch = inputs["epoch"] if "epoch" in inputs else 0

        B = ego_neighbor_encoding.shape[0]
        T = self._future_len
        M = self.full_num_modes

        mode_all = self._expand_mode_bank_full(B, world=False)               # [B, M, T, 4]
        mode_world_seg_all = self._expand_mode_bank_world_segments_full(B)   # [B, M, P, L, 4]

        route_ctx = self.drift_net.route_encoder(route_lanes)

        # -------------------------------------------------
        # 1) Sample full-trajectory Gaussian prior
        # -------------------------------------------------
        prior_all, noise_all, sigma_all = self._sample_anchor_gaussian_prior(
            mode_all=mode_all,
            is_cfg_pair=False,
        )
        gt_traj = None
        bridge_logs = {}
        net_prior_all = prior_all

        if self.training:
            gt_traj = inputs["sampled_trajectories"][:, :self._future_len]
            net_prior_all, bridge_logs = self._build_bridge_prior(
                prior_all=prior_all,
                gt_norm=gt_traj,
                sigma_all=sigma_all,
                mode_all=mode_all,
            )

        prior_seg_all = segmentize_full_modes(
            net_prior_all,
            self.segment_starts,
            self.action_len,
        )  # [B, M, P, L, 4]

        # -------------------------------------------------
        # 2) Segment-level distance bias
        # Must use cumulative/world xy.
        # -------------------------------------------------
        if (self.enable_attn_dist and self.enable_anchor_dist and scene_loc is not None):
            if self.attn_dist_source == "anchor":
                dist_seg = mode_world_seg_all
            else:
                prior_world = self._postprocess_prediction(prior_all)
                dist_seg = segmentize_full_modes(
                    prior_world,
                    self.segment_starts,
                    self.action_len,
                )

            cross_attn_dist = self._build_candidate_segment_cross_attn_dist(
                traj_seg=dist_seg,
                scene_loc=scene_loc,
                scene_mask=cond_padding_mask,
            )

        # -------------------------------------------------
        # 3) Segment generation: prior_seg -> delta_seg
        # -------------------------------------------------
        delta_seg = self.drift_net.forward_modes(
            z_seg=prior_seg_all,
            cross_c=ego_neighbor_encoding,
            route_encoding=route_ctx,
            cond_padding_mask=cond_padding_mask,
            cross_attn_dist=cross_attn_dist,
        )  # [B, M, P, L, 4]

        # Segment prediction for consistency.
        pred_seg_all = prior_seg_all + delta_seg

        # Assemble segment residuals, then add to full prior.
        delta_all = assemble_segments(
            delta_seg,
            future_len=T,
            action_len=self.action_len,
            action_overlap=self.action_overlap,
            method=self.assemble_method,
        ).reshape(B, M, T, 4)

        pred_all = net_prior_all + delta_all

        pred_arm, arm_aux = (self.arm_head(pred_cand=pred_all.detach(), scene_tokens=ego_neighbor_encoding, scene_mask=cond_padding_mask,
        )) if self.use_arm_head else (None,{})

        # -------------------------------------------------
        # Train
        # -------------------------------------------------
        if self.training:
            gt_traj = inputs["sampled_trajectories"][:, :self._future_len]

            pred_neighbor_dict = self._compute_pred_neighbor_loss(inputs, encoder_outputs, route_ctx)

            loss_dict = self._compute_train_loss(
                mode_all=mode_all,
                prior_all=net_prior_all,
                pred_all=pred_all,
                gt_norm=gt_traj,
                pred_segments=pred_seg_all,
                pred_arm=pred_arm,
                pred_neighbor_dict=pred_neighbor_dict,
                anchor_prior_all=prior_all
            )

            loss_dict.update(bridge_logs)

            pred_best = loss_dict.pop("prediction_best")

            return {
                "prediction": pred_best,
                "pred_all": pred_all,
                "prediction_all": loss_dict["prediction_all"],
                "mode_all": loss_dict["mode_all"],
                "prior_all": loss_dict["prior_all"],
                "anchor_prior_all": self._postprocess_prediction(prior_all),
                "delta_all": delta_all,
                "delta_seg": delta_seg,
                "pred_segments": pred_seg_all,
                "target": gt_traj,
                **loss_dict,
            }

        # -------------------------------------------------
        # Inference
        # -------------------------------------------------
        pred_world_all = self._postprocess_prediction(pred_all)

        # planner_scores, score_dict = rerank_candidates_pdm(
        #     pred_world_all,
        #     inputs,
        # )

        # best_idx = planner_scores.argmin(dim=1)
        # batch_idx = torch.arange(B, device=pred_world_all.device)
        # pred_best = pred_world_all[batch_idx, best_idx]

        outputs = {
            "pred_all": pred_all,
            "prediction_all": pred_world_all,
            "mode_all": self._postprocess_prediction(mode_all),
            "prior_all": self._postprocess_prediction(prior_all),
            "delta_all": delta_all,
            "candidate_scores": None, #planner_scores,
            "best_idx": None, #best_idx,
            "prediction_rerank": None,
            "delta_seg": delta_seg,
            "pred_segments": pred_seg_all,
            "scorer_scene_tokens": ego_neighbor_encoding.detach(),
            "scorer_route_ctx": route_ctx.detach() if route_ctx is not None else None,
            # **score_dict,
        }

        if self.use_arm_head:
            pred_arm_world = self._postprocess_prediction(pred_arm)

            outputs["prediction"] = pred_arm_world
            outputs["prediction_arm"] = pred_arm_world

            for k, v in arm_aux.items():
                outputs[k] = v
        else:
            outputs["prediction"] = None # pred_best

        return outputs


class TimeSegModeDecoder23(SegModeDecoder23):
    """
    Segment decoder with time-step tokenization.
    Same segment slicing/assembly as SegModeDecoder23, but each point inside
    each segment is treated as a token.

    Vectorized SegModeDecoder23:
        [B, M, P, L, 4] -> [B, M, P, H]

    Time-serialized version:
        [B, M, P, L, 4] -> [B, M, P*L, H]
    """

    def __init__(self, config):
        super().__init__(config)

        # Replace vectorized segment transformer with ModeDecoder-style
        # time-token transformer.
        self.drift_net = DriftTransformer(
            route_encoder=self.build_route_encoder(config),
            depth=config.decoder_depth,
            output_dim=4,
            hidden_dim=config.hidden_dim,
            heads=config.num_heads,
            dropout=config.decoder_drop_path_rate,
            future_length=self.num_segments * self.action_len,
            latent_dim=4,
            use_cfg_embedding=self.use_cfg_cond,
            enable_attn_dist=self.enable_attn_dist,
            attn_key_token_num=self.scene_token_num,
            enable_anchor_dist=self.enable_anchor_dist,
        )
    
    def forward(self, encoder_outputs, inputs):
        ego_neighbor_encoding, route_lanes, _ = self._extract_common_inputs(
            encoder_outputs, inputs
        )
        cond_padding_mask = encoder_outputs.get("encoding_mask", None)
        cross_attn_dist = encoder_outputs.get("cross_attn_dist", None)
        scene_loc = encoder_outputs.get("scene_loc", None)

        self.epoch = inputs["epoch"] if "epoch" in inputs else 0

        B = ego_neighbor_encoding.shape[0]
        T = self._future_len
        M = self.full_num_modes

        mode_all = self._expand_mode_bank_full(B, world=False)               # [B, M, T, 4]
        mode_world_seg_all = self._expand_mode_bank_world_segments_full(B)   # [B, M, P, L, 4]

        route_ctx = self.drift_net.route_encoder(route_lanes)

        # -------------------------------------------------
        # 1) Sample full-trajectory Gaussian prior
        # -------------------------------------------------
        prior_all, noise_all, sigma_all = self._sample_anchor_gaussian_prior(
            mode_all=mode_all,
            is_cfg_pair=False,
        )
        gt_traj = None
        bridge_logs = {}
        net_prior_all = prior_all

        if self.training:
            gt_traj = inputs["sampled_trajectories"][:, :self._future_len]
            net_prior_all, bridge_logs = self._build_bridge_prior(
                prior_all=prior_all,
                gt_norm=gt_traj,
                sigma_all=sigma_all,
                mode_all=mode_all,
            )

        prior_seg_all = segmentize_full_modes(
            net_prior_all,
            self.segment_starts,
            self.action_len,
        )  # [B, M, P, L, 4]

        # -------------------------------------------------
        # 2) Segment-level distance bias
        # Must use cumulative/world xy.
        # -------------------------------------------------
        if (self.enable_attn_dist and self.enable_anchor_dist and scene_loc is not None):
            if self.attn_dist_source == "anchor":
                dist_seg = mode_world_seg_all
            else:
                prior_world = self._postprocess_prediction(prior_all)
                dist_seg = segmentize_full_modes(
                    prior_world,
                    self.segment_starts,
                    self.action_len,
                )

            cross_attn_dist = self._build_candidate_segment_cross_attn_dist(
                traj_seg=dist_seg,
                scene_loc=scene_loc,
                scene_mask=cond_padding_mask,
            )

        # -------------------------------------------------
        # 3) Segment generation: prior_seg -> delta_seg
        # -------------------------------------------------
        B, M, P, L, D = prior_seg_all.shape

        z_seq = prior_seg_all.reshape(B, M, P * L, D)

        if cross_attn_dist is not None and cross_attn_dist.dim() == 4:
            # [B, M, P, N] -> [B, M, P*L, N]
            cross_attn_dist = (
                cross_attn_dist[:, :, :, None, :]
                .expand(B, M, P, L, cross_attn_dist.shape[-1])
                .reshape(B, M, P * L, cross_attn_dist.shape[-1])
            )

        delta_seq = self.drift_net.forward_modes(
            z=z_seq,
            cross_c=ego_neighbor_encoding,
            route_encoding=route_ctx,
            cond_padding_mask=cond_padding_mask,
            cfg_flags=None,
            cross_attn_dist=cross_attn_dist,
        )

        delta_seg = delta_seq.reshape(B, M, P, L, D)

        # Segment prediction for consistency.
        pred_seg_all = prior_seg_all + delta_seg

        # Assemble segment residuals, then add to full prior.
        delta_all = assemble_segments(
            delta_seg,
            future_len=T,
            action_len=self.action_len,
            action_overlap=self.action_overlap,
            method=self.assemble_method,
        ).reshape(B, M, T, 4)

        pred_all = net_prior_all + delta_all

        pred_arm, arm_aux = (self.arm_head(pred_cand=pred_all.detach(), scene_tokens=ego_neighbor_encoding, scene_mask=cond_padding_mask,
        )) if self.use_arm_head else (None,{})

        # -------------------------------------------------
        # Train
        # -------------------------------------------------
        if self.training:
            gt_traj = inputs["sampled_trajectories"][:, :self._future_len]

            pred_neighbor_dict = self._compute_pred_neighbor_loss(inputs, encoder_outputs, route_ctx)

            loss_dict = self._compute_train_loss(
                mode_all=mode_all,
                prior_all=net_prior_all,
                pred_all=pred_all,
                gt_norm=gt_traj,
                pred_segments=pred_seg_all,
                pred_arm=pred_arm,
                pred_neighbor_dict=pred_neighbor_dict,
                anchor_prior_all=prior_all
            )

            loss_dict.update(bridge_logs)

            pred_best = loss_dict.pop("prediction_best")

            return {
                "prediction": pred_best,
                "pred_all": pred_all,
                "prediction_all": loss_dict["prediction_all"],
                "mode_all": loss_dict["mode_all"],
                "prior_all": loss_dict["prior_all"],
                "anchor_prior_all": self._postprocess_prediction(prior_all),
                "delta_all": delta_all,
                "delta_seg": delta_seg,
                "pred_segments": pred_seg_all,
                "target": gt_traj,
                **loss_dict,
            }

        # -------------------------------------------------
        # Inference
        # -------------------------------------------------
        pred_world_all = self._postprocess_prediction(pred_all)

        outputs = {
            "pred_all": pred_all,
            "prediction_all": pred_world_all,
            "mode_all": self._postprocess_prediction(mode_all),
            "prior_all": self._postprocess_prediction(prior_all),
            "delta_all": delta_all,
            "candidate_scores": None, #planner_scores,
            "best_idx": None, #best_idx,
            "prediction_rerank": None,
            "delta_seg": delta_seg,
            "pred_segments": pred_seg_all,
            "scorer_scene_tokens": ego_neighbor_encoding.detach(),
            "scorer_route_ctx": route_ctx.detach() if route_ctx is not None else None,
            # **score_dict,
        }

        if self.use_arm_head:
            pred_arm_world = self._postprocess_prediction(pred_arm)

            outputs["prediction"] = pred_arm_world
            outputs["prediction_arm"] = pred_arm_world

            for k, v in arm_aux.items():
                outputs[k] = v
        else:
            outputs["prediction"] = None # pred_best

        return outputs
