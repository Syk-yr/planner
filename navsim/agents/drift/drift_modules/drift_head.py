"""HDP ModeDecoder23/SegModeDecoder23 with shared matched losses and bridge prior."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.drift.drift_loss import drift_features_to_trajectory,matched_trajectory_loss
from navsim.agents.drift.drift_selection import TrajectorySelectionHead, trajectory_selection_loss
from navsim.agents.drift.drift_modules.drift_blocks import (
    RouteEncoder,
    assemble_segments,
    make_output_indices,
    segment_starts,
    segmentize_full_modes,
    subsample_poses,
    xycs_to_xyh,
)
from navsim.agents.drift.drift_modules.drift_transformer import DriftTransformer, DriftTransformerSegMode


def _load_anchor_payload(anchor_path: str) -> Dict:
    """Load the anchor bank payload (plain tensor or the Drift anchor dict)."""
    try:
        payload = torch.load(anchor_path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 2.0
        payload = torch.load(anchor_path, map_location="cpu")
    if not isinstance(payload, dict):
        payload = {"anchors": payload}
    if not torch.is_tensor(payload.get("anchors")):
        raise ValueError(f"{anchor_path} does not contain an 'anchors' tensor")
    return payload


class DriftDecoderBase(nn.Module):
    """Shared state and losses of the two Drift decoders."""

    def __init__(self, config):
        super().__init__()
        self._config = config
        self._future_len = int(config.future_len)
        self._num_modes = int(config.num_modes)
        self.selection_head = TrajectorySelectionHead(config.hidden_dim)
        self.selection_weight = float(config.trajectory_cls_weight) * float(config.trajectory_weight)

        self.rec_weight = float(config.rec_weight)
        self.drift_weight = float(config.drift_weight)
        self.use_drift_obj = bool(config.use_drift_obj)
        self.temperatures = tuple(float(t) for t in config.temperatures)
        self.consistency_weight = float(config.consistency_weight)
        self.use_refine = config.use_refine
        self.use_bridge_prior = config.use_bridge_prior
        self.prior_type = config.prior_type

        self.register_buffer("state_mean", torch.tensor(config.state_mean, dtype=torch.float32))
        self.register_buffer("state_std", torch.tensor(config.state_std, dtype=torch.float32))

        payload = _load_anchor_payload(config.anchor_path)
        for name in ("state_mean", "state_std"):
            if name in payload and not torch.allclose(torch.as_tensor(payload[name]).float(), getattr(self, name)):
                raise ValueError(f"Anchor {name} differs from DriftConfig")
        self._load_mode_bank(payload)
        self._load_anchor_std(payload, float(config.noise_std))
        # Reproducible evaluation without resetting or consuming the global RNG.
        noise = torch.randn(1, self._num_modes, 3, min(3, self._future_len), generator=torch.Generator().manual_seed(0))
        self.register_buffer("eval_noise", noise, persistent=False)

        # 10 Hz Drift trajectory -> 2 Hz NAVSIM trajectory.
        output_indices, _ = make_output_indices(
            int(config.trajectory_sampling.num_poses),
            float(config.trajectory_sampling.interval_length),
            float(config.drift_dt),
        )
        self.register_buffer("output_indices", output_indices, persistent=False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for name in ('mode_bank', 'mode_bank_std', 'state_mean', 'state_std'):
            value = state_dict.get(prefix + name)
            expected = getattr(self, name)
            if value is not None and (value.shape != expected.shape or
                    not torch.equal(value.detach().cpu().float(), expected.detach().cpu().float())):
                error_msgs.append(f'{prefix}{name} differs from configured anchor/normalizer')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    # ------------------------------------------------------------------
    # anchor / prior
    # ------------------------------------------------------------------
    def _load_mode_bank(self, payload: Dict) -> None:
        anchors = payload["anchors"].float()
        if anchors.dim() != 3 or anchors.shape[-1] != 4:
            raise ValueError(f"Expected anchors [K, T, 4], got {tuple(anchors.shape)}")
        if anchors.shape[0] < self._num_modes:
            raise ValueError(f"Anchor bank has {anchors.shape[0]} modes, config requests {self._num_modes}")
        if anchors.shape[1] < self._future_len:
            raise ValueError(f"Anchor bank has {anchors.shape[1]} steps, config requests {self._future_len}")

        anchors = anchors[: self._num_modes, : self._future_len].contiguous()
        self.full_num_modes = int(anchors.shape[0])
        if not torch.isfinite(anchors).all():
            raise ValueError("Anchor bank contains non-finite values")
        self.register_buffer("mode_bank", anchors)

    def _load_anchor_std(self, payload: Dict, noise_std: float) -> None:
        std = payload.get("anchor_std")
        if std is None:
            std = torch.full((self.full_num_modes, self._future_len, 4), noise_std, dtype=torch.float32)
        elif not torch.is_tensor(std) or std.dim() != 3 or std.shape[-1] != 4:
            raise ValueError("anchor_std must be a [K, T, 4] tensor")
        else:
            std = std.float()[: self.full_num_modes, : self._future_len]
        if std.shape != (self.full_num_modes, self._future_len, 4):
            raise ValueError(f"anchor_std shape {tuple(std.shape)} does not match the anchor bank")
        if not torch.isfinite(std).all() or (std < 0).any():
            raise ValueError("anchor_std must be finite and non-negative")
        self.register_buffer("mode_bank_std", std.clamp_min(1e-6).contiguous())

    def _expand_mode_bank(self, batch_size: int) -> torch.Tensor:
        return self.mode_bank[None].expand(batch_size, -1, -1, -1)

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

    def _build_bridge_prior(self, prior_all, gt_norm):
        if not self.training or not self.use_bridge_prior:
            return prior_all
        # HDP defaults are algorithm constants, not additional tuning knobs.
        lam = prior_all.new_empty(prior_all.shape[0], 1, 1, 1).uniform_(0.6, 1.0)
        noise = self._sample_bridge_lowfreq_noise(prior_all, self.mode_bank_std[None])
        prior = lam * prior_all + (1.0 - lam) * gt_norm[:, None]
        prior = prior + 0.3 * (lam * (1.0 - lam)).sqrt() * noise
        prior = torch.cat([prior[..., :2], F.normalize(prior[..., 2:4], dim=-1, eps=1e-6)], dim=-1)
        use_bridge = (torch.rand(prior_all.shape[0], 1, 1, 1, device=prior_all.device) < 0.2)
        return torch.where(use_bridge, prior, prior_all)

    # ------------------------------------------------------------------
    # representation / metrics
    # ------------------------------------------------------------------
    def _postprocess_prediction(self, pred_norm: torch.Tensor) -> torch.Tensor:
        """Normalized increments -> accumulated ego-frame ``(x, y, cos, sin)``."""
        return drift_features_to_trajectory(pred_norm, self.state_mean, self.state_std)

    @staticmethod
    def _rec_matrix(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """``[B, G, T, 4]`` -> ``[B, G]`` mean absolute reconstruction error."""
        if pred.shape != target.shape:
            raise ValueError(f"rec shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
        return (pred - target).abs().mean(dim=(2, 3))

    def _subsample(self, xyh: torch.Tensor) -> torch.Tensor:
        return subsample_poses(xyh, self.output_indices)

    # ------------------------------------------------------------------
    # losses
    # ------------------------------------------------------------------
    def _drift_positive_bank(
        self,
        gt_norm: torch.Tensor,
        refined_norm: torch.Tensor = None,
        refined_valid_mask: torch.Tensor = None,
    ):
        B, T, D = gt_norm.shape
        if not bool(getattr(self, "use_refine", False)):
            return gt_norm[:, None], None, {}
        if refined_norm is None or refined_valid_mask is None:
            return gt_norm[:, None], None, {}
        if refined_norm.ndim != 4 or refined_norm.shape[0] != B or refined_norm.shape[2:] != (T, D):
            raise ValueError(
                f"refined_trajectories_norm must be [B,R,{T},{D}], "
                f"got {tuple(refined_norm.shape)}"
            )
        R = refined_norm.shape[1]
        if refined_valid_mask.shape != (B, R):
            raise ValueError(f"refined_valid_mask must be [B,R]={B,R}, got {tuple(refined_valid_mask.shape)}")
        if R == 0:
            return gt_norm[:, None], None, {}

        refined_norm = refined_norm.to(device=gt_norm.device, dtype=gt_norm.dtype).detach()
        valid = refined_valid_mask.to(device=gt_norm.device, dtype=torch.bool)
        if not torch.isfinite(refined_norm[valid]).all():
            raise ValueError('Non-finite valid refined supervision')
        # Even a completely invalid slot must never contaminate the transport
        # field through NaNs: replace it by GT, but give it ZERO weight.
        refined_norm = torch.where(valid[:, :, None, None], refined_norm, gt_norm[:, None])
        n_valid = valid.sum(dim=1)

        if not bool(valid.any().item()):
            return gt_norm[:, None], None, {
                "refine_valid_count": n_valid.float().mean().detach(),
                "refine_active_fraction": valid.any(dim=1).float().mean().detach(),
            }

        gt_majority_mass = 0.6
        has_refined = n_valid > 0
        gt_mass = torch.where(
            has_refined,
            torch.full_like(n_valid, gt_majority_mass, dtype=gt_norm.dtype),
            torch.ones_like(n_valid, dtype=gt_norm.dtype),
        )
        refine_mass_per_slot = (
            (1.0 - gt_majority_mass) / n_valid.clamp_min(1).to(gt_norm.dtype)
        )[:, None] * valid.to(gt_norm.dtype)
        weights = torch.cat([gt_mass[:, None], refine_mass_per_slot], dim=1)
        positives = torch.cat([gt_norm[:, None], refined_norm], dim=1)
        stats = {
            "refine_valid_count": n_valid.float().mean().detach(),
            "refine_active_fraction": valid.any(dim=1).float().mean().detach(),
            "refine_gt_mass": gt_mass.mean().detach(),
            "refine_total_mass": refine_mass_per_slot.sum(dim=1).mean().detach(),
        }
        return positives, weights, stats

    def _compute_matched_loss(self, pred_all, gt_norm, refined_norm=None, refined_valid_mask=None, *, gt_idx):

        positives, weights, info = self._drift_positive_bank(gt_norm, refined_norm, refined_valid_mask)
        if weights is None:
            weights = positives.new_ones(positives.shape[:2])
        rec, drift, diagnostics, gt_idx = matched_trajectory_loss(
            pred_all, positives, weights, self._rec_matrix,
            rec_weight=self.rec_weight,
            drift_weight=self.drift_weight if self.use_drift_obj else 0.0,
            temperatures=self.temperatures,
            gt_idx=gt_idx, state_mean=self.state_mean, state_std=self.state_std,
        )
        info.update(diagnostics)
        return rec, drift, info, gt_idx

    def _compute_train_loss(self, mode_all, pred_all, gt_norm, pred_segments=None,
                            positive_norm=None, positive_mask=None, *, gt_idx=None):
        if gt_idx is None:
            # Direct loss callers use the same fixed 2 Hz anchor rule. The main
            # training path passes the label computed from the original 2 Hz GT.
            with torch.no_grad():
                anchors_xy = self._subsample(xycs_to_xyh(self._postprocess_prediction(mode_all)))[..., :2]
                gt_xy = self._subsample(xycs_to_xyh(self._postprocess_prediction(gt_norm)))[..., :2]
                gt_idx = (anchors_xy - gt_xy[:, None]).norm(dim=-1).mean(-1).argmin(1)
        refined = mask = None
        if positive_norm is not None:
            if positive_mask is None or positive_mask.shape != positive_norm.shape[:2]:
                raise ValueError('positive_mask must match the GT-first positive bank')
            if not positive_mask[:, 0].all():
                raise ValueError('GT must be a valid positive')
            refined, mask = positive_norm[:, 1:], positive_mask[:, 1:]
        with torch.autocast(device_type=pred_all.device.type, enabled=False):
            pred_all, gt_norm = pred_all.float(), gt_norm.float()
            rec, drift, info, gt_idx = self._compute_matched_loss(pred_all, gt_norm, refined, mask, gt_idx=gt_idx)
            consistency = pred_all.new_zeros(())
            if pred_segments is not None:
                consistency = self.consistency_weight * self._segment_consistency_matrix(pred_segments.float()).mean()
            loss = rec + drift + consistency
            if not torch.isfinite(loss):
                raise ValueError('Non-finite Drift training loss')
        with torch.no_grad():
            pred_xy = self._postprocess_prediction(pred_all)[..., :2]
            gt_xy = self._postprocess_prediction(gt_norm)[..., :2]
            ade = (pred_xy - gt_xy[:, None]).norm(dim=-1).mean(-1)
        return {
            'loss': loss, 'loss_ego_rec': rec.detach(), 'loss_drift': drift.detach(),
            'loss_consistency': consistency.detach(), 'matched_gt_idx': gt_idx,
            'prediction_for_hybrid': pred_all,
            'oracle_ade': ade.min(1).values.mean(), 'all_mode_ade': ade.mean(),
            'worst_mode_ade': ade.max(1).values.mean(),
            'raw_drift': info['raw'], 'drift_scale_inputs': info['scale_inputs'],
            'drift_weight': info['effective_weight'], **info,
        }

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

    # ------------------------------------------------------------------
    # outputs
    # ------------------------------------------------------------------
    def _train_outputs(
        self,
        mode_all: torch.Tensor,
        pred_all: torch.Tensor,
        gt_norm: torch.Tensor,
        pred_segments: Optional[torch.Tensor] = None,
        positive_norm: Optional[torch.Tensor] = None,
        positive_mask: Optional[torch.Tensor] = None,
        mode_features: Optional[torch.Tensor] = None,
        target_poses: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        outputs = self._candidate_outputs(pred_all, mode_features)
        if target_poses is None:
            target_poses = self._subsample(xycs_to_xyh(self._postprocess_prediction(gt_norm)))
        anchors_xy = self._subsample(xycs_to_xyh(self._postprocess_prediction(mode_all)))[..., :2]
        cls_loss, label_idx = trajectory_selection_loss(outputs['mode_logits'], anchors_xy, target_poses)
        loss_dict = self._compute_train_loss(
            mode_all=mode_all,
            pred_all=pred_all,
            gt_norm=gt_norm,
            pred_segments=pred_segments,
            positive_norm=positive_norm,
            positive_mask=positive_mask,
            gt_idx=label_idx,
        )
        weighted_cls = self.selection_weight * cls_loss
        with torch.no_grad():
            candidate_ade = (outputs['trajectory_candidates'][..., :2] - target_poses[:, None, :, :2]).norm(dim=-1).mean(-1)
            oracle_idx = candidate_ade.argmin(1)
            loss_dict.update({
                'selection_focal_loss': cls_loss.detach(),
                'loss_selection_cls': weighted_cls.detach(),
                'selection_anchor_oracle_agreement': (label_idx == oracle_idx).float().mean(),
                'selection_label_oracle_agreement': (label_idx == oracle_idx).float().mean(),
                'selection_label_accuracy': (outputs['mode_logits'].argmax(1) == label_idx).float().mean(),
                'selection_label_ade': candidate_ade.gather(1, label_idx[:, None]).mean(),
                'selection_label_oracle_ade_gap': (candidate_ade.gather(1, label_idx[:, None]).squeeze(1) - candidate_ade.min(1).values).mean(),
            })
        loss_dict['loss'] = loss_dict['loss'] + weighted_cls
        if not torch.isfinite(loss_dict['loss']):
            raise ValueError('Non-finite selection or Drift training loss')
        return {**outputs, **loss_dict}

    def _candidate_outputs(self, pred_all: torch.Tensor, mode_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return all candidates and the trajectory selected by learned logits."""
        if not torch.isfinite(pred_all).all():
            raise ValueError("Non-finite Drift candidates")
        pred_world_all = self._postprocess_prediction(pred_all)
        candidates = self._subsample(xycs_to_xyh(pred_world_all))
        logits = self.selection_head(mode_features)
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite Drift selection logits")
        index = logits.argmax(dim=1)
        return {
            "trajectory_candidates": candidates,
            "prediction_all": pred_world_all,
            "mode_logits": logits,
            "trajectory": candidates[torch.arange(len(index), device=index.device), index],
        }


class ModeDecoder23(DriftDecoderBase):
    """Multi-mode drift head with one token per (mode, future time step)."""

    def __init__(self, config):
        super().__init__(config)
        self.drift_net = self._build_drift_net(config)

    def _route_encoder(self, config) -> nn.Module:
        return RouteEncoder(
            config.route_num,
            config.lane_len,
            drop_path_rate=config.encoder_drop_path_rate,
            hidden_dim=config.hidden_dim,
        )

    def _build_drift_net(self, config) -> nn.Module:
        return DriftTransformer(
            route_encoder=self._route_encoder(config),
            depth=config.decoder_depth,
            output_dim=4,
            hidden_dim=config.hidden_dim,
            heads=config.num_heads,
            dropout=config.decoder_drop_path_rate,
            future_length=self._future_len,
            latent_dim=4,
        )

    def forward(
        self,
        scene_tokens: torch.Tensor,
        route_lanes: torch.Tensor,
        gt_norm: Optional[torch.Tensor] = None,
        positive_norm: Optional[torch.Tensor] = None,
        positive_mask: Optional[torch.Tensor] = None,
        target_poses: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """``scene_tokens``: [B, N, H], ``route_lanes``: [B, P, V, 4]."""
        B, M, T = scene_tokens.shape[0], self.full_num_modes, self._future_len
        mode_all = self._expand_mode_bank(B)
        route_ctx = self.drift_net.route_encoder(route_lanes)

        prior_all = self._sample_anchor_gaussian_prior(mode_all)
        if self.training:
            if gt_norm is None:
                raise ValueError('Training requires normalized GT')
            prior_all = self._build_bridge_prior(prior_all, gt_norm)
        delta_all, mode_features = self.drift_net.forward_modes(
            z=prior_all, cross_c=scene_tokens, route_encoding=route_ctx, return_features=True
        )
        delta_all = delta_all.reshape(B, M, T, 4)
        pred_all = prior_all + delta_all

        if self.training:
            if gt_norm is None:
                raise ValueError("Training forward requires the normalized GT trajectory")
            return self._train_outputs(mode_all, pred_all, gt_norm, positive_norm=positive_norm, positive_mask=positive_mask,
                                       mode_features=mode_features, target_poses=target_poses)
        return self._candidate_outputs(pred_all, mode_features)


class SegModeDecoder23(ModeDecoder23):
    """Multi-mode drift head with one token per (mode, segment)."""

    def __init__(self, config):
        self.action_len = int(config.action_len)
        self.action_overlap = int(config.action_overlap)
        self.assemble_method = str(config.assemble_method)
        super().__init__(config)

        self.segment_starts = segment_starts(self._future_len, self.action_len, self.action_overlap)
        if len(self.segment_starts) != self.num_segments:
            raise ValueError(
                f"Segment count mismatch: {len(self.segment_starts)} vs {self.num_segments}. "
                "Check action_len / action_overlap / future_len."
            )

    def _build_drift_net(self, config) -> nn.Module:
        num_segments = (self._future_len - self.action_len) // (self.action_len - self.action_overlap) + 1
        self.num_segments = num_segments
        return DriftTransformerSegMode(
            route_encoder=self._route_encoder(config),
            depth=config.decoder_depth,
            action_len=self.action_len,
            action_overlap=self.action_overlap,
            num_segments=num_segments,
            state_dim=4,
            hidden_dim=config.hidden_dim,
            heads=config.num_heads,
            dropout=config.decoder_drop_path_rate,
            mlp_ratio=4.0,
        )

    def forward(
        self,
        scene_tokens: torch.Tensor,
        route_lanes: torch.Tensor,
        gt_norm: Optional[torch.Tensor] = None,
        positive_norm: Optional[torch.Tensor] = None,
        positive_mask: Optional[torch.Tensor] = None,
        target_poses: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, M, T = scene_tokens.shape[0], self.full_num_modes, self._future_len
        mode_all = self._expand_mode_bank(B)
        route_ctx = self.drift_net.route_encoder(route_lanes)

        prior_all = self._sample_anchor_gaussian_prior(mode_all)
        if self.training:
            if gt_norm is None:
                raise ValueError('Training requires normalized GT')
            prior_all = self._build_bridge_prior(prior_all, gt_norm)
        prior_seg_all = segmentize_full_modes(prior_all, self.segment_starts, self.action_len)

        delta_seg, mode_features = self.drift_net.forward_modes(
            z_seg=prior_seg_all, cross_c=scene_tokens, route_encoding=route_ctx, return_features=True
        )
        pred_seg_all = prior_seg_all + delta_seg

        delta_all = assemble_segments(
            delta_seg, future_len=T, action_len=self.action_len, action_overlap=self.action_overlap, method=self.assemble_method
        ).reshape(B, M, T, 4)
        pred_all = prior_all + delta_all

        if self.training:
            if gt_norm is None:
                raise ValueError("Training forward requires the normalized GT trajectory")
            return self._train_outputs(mode_all, pred_all, gt_norm, pred_segments=pred_seg_all,
                                       positive_norm=positive_norm, positive_mask=positive_mask,
                                       mode_features=mode_features, target_poses=target_poses)
        return self._candidate_outputs(pred_all, mode_features)
