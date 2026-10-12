from __future__ import annotations

import math
from copy import copy
from functools import partial

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from hdp_nuplan.model.module.drift_decoder2 import SegModeDecoder23
from hdp_nuplan.model.module.drift_transformer import DriftTransformerSegMode


def _seg25_flag(config, name: str) -> bool:
    """Old configurations omit these four flags and enable all four components."""
    value = getattr(config, name, True)
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; use the main parser's boolean type")
    return value


def _work(x: Tensor) -> Tensor:
    return x if x.dtype == torch.float64 else x.float()


def _unit_heading(cs: Tensor, fallback: Tensor | None = None) -> Tensor:
    """Project a sampled heading, allowing non-unit/zero anchor means.

    A mean of cos/sin vectors is generally inside the unit circle. Preserve
    that mean for Gaussian sampling, then project the sampled direction. At
    numerical zero use the anchor direction, or ego-forward for a zero anchor.
    """
    norm = torch.linalg.vector_norm(cs, dim=-1, keepdim=True)
    if fallback is None:
        fallback = torch.cat((torch.ones_like(cs[..., :1]),
                              torch.zeros_like(cs[..., :1])), dim=-1)
    return torch.where(norm > 1e-6, cs / norm.clamp_min(1e-6), fallback)


def _pair_weights(probabilities: Tensor, draws: int) -> Tensor:
    """Ordered QQ weights, including independent draws in the same component."""
    if draws < 2:
        raise ValueError("The continuous-mixture estimator requires >= 2 draws")
    b, m = probabilities.shape
    mass = (probabilities[..., None].expand(b, m, draws) / draws).flatten(1)
    group = torch.arange(m, device=probabilities.device).repeat_interleave(draws)
    correction = torch.where(group[:, None] == group[None, :],
                             draws / (draws - 1), 1.).to(probabilities)
    correction.fill_diagonal_(0.)
    return mass[:, :, None] * mass[:, None, :] * correction


def _energy_score(samples: Tensor, target: Tensor, logits: Tensor):
    """Samples [B,M,K,T,4], GT [B,T,4]; scalar score and per-scene terms.

    S(Q,y) = E||X-y|| - 0.5 E||X-X'||. Distances are unsquared.
    K=2 supplies the otherwise missing within-component QQ expectation.
    Gradients flow through both samples and mixture probabilities.
    """
    if samples.ndim != 5 or target.shape != (samples.shape[0], *samples.shape[-2:]):
        raise ValueError("Expected samples [B,M,K,T,4] and target [B,T,4]")
    b, m, k, t, d = samples.shape
    if d != 4 or logits.shape != (b, m):
        raise ValueError("Expected normalized xycs trajectories and M logits")
    with torch.autocast(device_type=samples.device.type, enabled=False):
        x = _work(samples).flatten(-2) / math.sqrt(t * d)
        y = _work(target.detach()).flatten(-2)[:, None] / math.sqrt(t * d)
        pi = _work(logits).softmax(-1)
        flat = x.flatten(1, 2)
        mass = (pi[..., None].expand(b, m, k) / k).flatten(1)
        distance_to_gt = torch.linalg.vector_norm(flat - y, dim=-1)
        distance_between = torch.cdist(flat, flat, p=2,
                                     compute_mode="donot_use_mm_for_euclid_dist")
        attraction = (mass * distance_to_gt).sum(-1)
        repulsion = .5 * (_pair_weights(pi, k) * distance_between).sum((-1, -2))
        return (attraction - repulsion).mean(), attraction, repulsion, pi


def _scene_mask(encoding: Tensor, encoder_outputs: dict, inputs: dict) -> Tensor:
    """Matches the supplied Encoder even when it omits encoding_mask."""
    mask = encoder_outputs.get("encoding_mask")
    if mask is None:
        keys = ("neighbor_agents_past", "static_objects", "lanes")
        if not all(key in inputs for key in keys):
            raise KeyError("Provide encoding_mask or the three original scene input tensors")
        neighbor = inputs[keys[0]][..., :8].eq(0).all(-1).all(-1)
        static = inputs[keys[1]][..., :10].eq(0).all(-1)
        lane = inputs[keys[2]][..., :8].eq(0).all(-1).all(-1)
        mask = torch.cat((neighbor, static, lane), dim=1)
    if mask.shape != encoding.shape[:2]:
        raise ValueError(f"encoding_mask {tuple(mask.shape)} != {tuple(encoding.shape[:2])}")
    return mask.to(device=encoding.device, dtype=torch.bool)


class _EnergySegmentNet(nn.Module):
    """Retains the project's DiT blocks; fuses features before trajectory output."""

    def __init__(self, previous: nn.Module, config, modes: int, starts: list[int]):
        super().__init__()
        h = int(config.hidden_dim)
        self.future_len = int(config.future_len)
        self.action_len = int(config.action_len)
        self.starts = tuple(starts)
        self.overlap_pairs = tuple(
            (p, q, max(left, right), min(left + self.action_len, right + self.action_len))
            for p, left in enumerate(starts)
            for q, right in enumerate(starts)
            if p < q and max(left, right) < min(left + self.action_len, right + self.action_len)
        )
        self.enable_attn_dist = False
        self.use_energy = _seg25_flag(config, "seg25_use_energy")
        self.use_multimode = _seg25_flag(config, "seg25_use_multimode")
        self.use_mass = self.use_multimode and (
            self.use_energy
            or str(getattr(config, "seg25_loss_version", "legacy")).lower()
            == "wta_safety_v2"
        )
        self.route_encoder = previous.route_encoder
        self.preproj = previous.preproj
        self.blocks = previous.blocks
        self.cond_proj = previous.cond_proj
        self.register_buffer("segment_pe", previous.segment_pe.detach().clone(), persistent=False)
        self.mode_embedding = nn.Embedding(modes, h)
        self.ego_projection = nn.Sequential(nn.Linear(10, h), nn.SiLU(), nn.Linear(h, h))
        self.condition = nn.Sequential(nn.LayerNorm(3 * h), nn.Linear(3 * h, h), nn.SiLU())
        self.mass_head = nn.Linear(h, modes)
        self.frame_projection = nn.Linear(4, h)
        self.frame_norm = nn.LayerNorm(h)
        self.frame_head = nn.Linear(h, 3)  # two displacement residuals + one angle

        # Fixed partition of unity. Every frame is predicted once after fusion.
        fusion = torch.zeros(self.future_len, len(starts))
        weight = torch.minimum(torch.arange(1, self.action_len + 1),
                               torch.arange(self.action_len, 0, -1)).float()
        for p, start in enumerate(starts):
            fusion[start:start + self.action_len, p] = weight
        if (fusion.sum(-1) <= 0).any():
            raise ValueError("Segment layout leaves uncovered trajectory frames")
        self.register_buffer("fusion", fusion / fusion.sum(-1, keepdim=True), persistent=False)
        frequency = torch.exp(-math.log(10000.) * torch.arange(0, h, 2).float() / h)
        angle = torch.arange(self.future_len).float()[:, None] * frequency[None]
        frame_pe = torch.zeros(self.future_len, h)
        frame_pe[:, 0::2] = angle.sin()
        frame_pe[:, 1::2] = angle[:, :h // 2].cos()
        self.register_buffer("frame_pe", frame_pe, persistent=False)

        nn.init.normal_(self.mode_embedding.weight, std=.02)
        nn.init.zeros_(self.mass_head.weight)
        nn.init.zeros_(self.mass_head.bias)
        nn.init.normal_(self.frame_head.weight, std=.001)
        nn.init.zeros_(self.frame_head.bias)
        # All generator randomness is explicit latent noise, including in eval.
        # The supplied DiTBlock hardcodes p=.1 despite its dropout argument.
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.
            elif isinstance(module, nn.MultiheadAttention):
                module.dropout = 0.
            elif hasattr(module, "drop_prob"):
                module.drop_prob = 0.

    def _block(self, block, x, memory, condition, mask):
        return DriftTransformerSegMode._forward_block_modes(
            self, block=block, x=x, cond=memory, y=condition,
            cond_padding_mask=mask)

    def _decode_frame_features(self, features, prior, start: int, end: int):
        features = features + self.frame_projection(prior)
        features = features + self.frame_pe[start:end].to(features)[None, None]
        residual = self.frame_head(self.frame_norm(features)).float()
        prior = prior.float()
        xy = prior[..., :2] + residual[..., :2]
        c, s = residual[..., 2].cos(), residual[..., 2].sin()
        pc, ps = prior[..., 2], prior[..., 3]
        return torch.cat((xy, (pc * c - ps * s)[..., None],
                          (ps * c + pc * s)[..., None]), dim=-1)

    def _frames(self, hidden, prior, start: int, end: int):
        fused = torch.einsum("tp,bnph->bnth", self.fusion[start:end].to(hidden), hidden)
        return self._decode_frame_features(fused, prior, start, end)

    def _overlap_pair_error(self, left_hidden, right_hidden, prior, start: int, end: int):
        # Same scene, component, latent draw and GLOBAL time on both sides.
        # Reuse the inference head, with each segment's pre-fusion features.
        length = end - start
        left = self._decode_frame_features(
            left_hidden.unsqueeze(2).expand(-1, -1, length, -1), prior, start, end)
        right = self._decode_frame_features(
            right_hidden.unsqueeze(2).expand(-1, -1, length, -1), prior, start, end)
        with torch.autocast(device_type=prior.device.type, enabled=False):
            return (left.float() - right.float()).square().sum()

    def _overlap_consistency(self, hidden, prior):
        # Average over all valid segment-pair/time/state entries and all M*K
        # draws. No coupling between different modes, scenes or latent draws.
        if not self.overlap_pairs:
            return prior.new_zeros((), dtype=torch.float32)
        total = prior.new_zeros((), dtype=torch.float32)
        for p, q, start, end in self.overlap_pairs:
            fn = partial(self._overlap_pair_error, start=start, end=end)
            args = (hidden[:, :, p], hidden[:, :, q], prior[:, :, start:end])
            if self.training and torch.is_grad_enabled():
                total = total + checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                total = total + fn(*args)
        count = prior.shape[0] * prior.shape[1] * 4 * sum(
            end - start for _, _, start, end in self.overlap_pairs)
        return total / count

    def forward(self, prior: Tensor, scene: Tensor, route: Tensor,
                mask: Tensor, ego: Tensor, compute_consistency: bool = False):
        b, m, k, t, d = prior.shape
        if ego.shape != (b, 10):
            raise ValueError(f"Expected ego_current_state [B,10], got {tuple(ego.shape)}")
        # The supplied RouteEncoder scatters into FP32 buffers. Keep it FP32
        # under AMP without changing that source file or the rest of the decoder.
        with torch.autocast(device_type=route.device.type, enabled=False):
            route_ctx = self.route_encoder(route.float())
        scene = scene.masked_fill(mask[..., None], 0.)
        count = (~mask).sum(1, keepdim=True).clamp_min(1).to(scene)
        pooled = scene.sum(1) / count
        ego_ctx = self.ego_projection(ego.to(scene))
        context = self.condition(torch.cat((pooled, route_ctx.to(pooled), ego_ctx), -1))
        # Keep the original mass_head parameters for checkpoint compatibility.
        # V2 supervises it explicitly; single-mode mass is exactly one.
        logits = (self.mass_head(context) if self.use_mass
                  else context.new_zeros(b, m))
        condition = self.cond_proj(context)
        # An always-valid route token prevents all-masked attention rows.
        memory = torch.cat((scene, route_ctx[:, None].to(scene)), 1)
        memory_mask = torch.cat((mask, torch.zeros((b, 1), device=mask.device, dtype=torch.bool)), 1)
        flat = prior.reshape(b, m * k, t, d)
        segments = torch.stack([flat[:, :, s:s + self.action_len] for s in self.starts], 2)
        hidden = self.preproj(segments.flatten(-2))
        embedding = self.mode_embedding.weight[:m, None].expand(m, k, -1).reshape(m * k, -1)
        hidden = hidden + embedding.to(hidden)[None, :, None]
        hidden = hidden + self.segment_pe.to(hidden)[:, None]
        for block in self.blocks:
            fn = partial(self._block, block)
            if self.training and torch.is_grad_enabled():
                hidden = checkpoint(fn, hidden, memory, condition, memory_mask,
                                    use_reentrant=False, preserve_rng_state=False)
            else:
                hidden = fn(hidden, memory, condition, memory_mask)
        # Fixed-size chunks/checkpointing avoid storing [B,M*K,T,H] activations.
        frames = []
        for start in range(0, t, self.action_len):
            end = min(start + self.action_len, t)
            fn = partial(self._frames, start=start, end=end)
            if self.training and torch.is_grad_enabled():
                frames.append(checkpoint(fn, hidden, flat[:, :, start:end],
                                         use_reentrant=False, preserve_rng_state=False))
            else:
                frames.append(fn(hidden, flat[:, :, start:end]))
        consistency = (self._overlap_consistency(hidden, flat) if compute_consistency
                       else flat.new_zeros((), dtype=torch.float32))
        return torch.cat(frames, 2).reshape(b, m, k, t, 4), logits, route_ctx, consistency


class SegModeDecoder25(SegModeDecoder23):
    """Drop-in class: __init__(config), forward(encoder_outputs, inputs).

    Active path: DECODER2=True, is_seg_decoder=True,
    seg_tokenization='new_vector', prior_type='anchor_gaussian'.  The legacy
    loss is retained byte-for-byte for old configurations/checkpoints.  Set
    seg25_loss_version='wta_safety_v2' to use hard clean-anchor assignment,
    explicit mode classification, non-winner anchor retention, metric-space
    position/kinematic supervision, and collision/route proxies.  V2 keeps the
    same trainable parameter structure and therefore strict-loads legacy
    checkpoints.  At eval its default prior is the clean anchor rather than a
    single fixed random Gaussian draw.
    The existing scorer still receives M candidates, never the internal M*2.
    """
    TRAIN_DRAWS = 2

    def __init__(self, config):
        use_segment = _seg25_flag(config, "seg25_use_segment")
        use_energy = _seg25_flag(config, "seg25_use_energy")
        use_multimode = _seg25_flag(config, "seg25_use_multimode")
        use_anchor_noise = _seg25_flag(config, "seg25_use_anchor_noise")
        if not use_segment:
            # No mutation of args shared by encoder/scorer/main.
            config = copy(config)
            config.action_len = int(config.future_len)
            config.action_overlap = 0
        for flag in ("use_cfg_cond", "use_ja", "ARM", "use_pred_neighbor",
                     "use_feature_drift", "enable_attn_dist", "enable_anchor_dist"):
            if bool(getattr(config, flag, False)):
                raise ValueError(f"SegModeDecoder25 core path requires {flag}=False")
        if str(getattr(config, "prior_type", "anchor_gaussian")) != "anchor_gaussian":
            raise ValueError("SegModeDecoder25 reuses the anchor_gaussian prior")
        if bool(getattr(config, "fixed_anchor_prior", False)):
            raise ValueError("fixed_anchor_prior must be False")
        t, length = int(config.future_len), int(config.action_len)
        overlap = int(config.action_overlap)
        if not (0 <= overlap < length <= t) or (t - length) % (length - overlap):
            raise ValueError("Use a fully covered segment layout; current T=80,L=20,overlap=10 is valid")
        super().__init__(config)
        self.seg25_use_segment = use_segment
        self.seg25_use_energy = use_energy
        self.seg25_use_multimode = use_multimode
        self.seg25_use_anchor_noise = use_anchor_noise
        self.active_num_modes = self.full_num_modes if use_multimode else 1
        self.loss_version = str(getattr(config, "seg25_loss_version", "legacy")).lower()
        if self.loss_version not in {"legacy", "wta_safety_v2"}:
            raise ValueError(
                "seg25_loss_version must be one of {'legacy', 'wta_safety_v2'}"
            )
        # Mandatory base objective, with identical settings across ablations.
        # No reconstruction switch: disabling energy must not change this term.
        self.softk_rec_weight = float(getattr(config, "seg25_softk_rec_weight", 1.))
        self.softk_rec_temperature = float(getattr(config, "seg25_softk_rec_temperature", .1))
        for name, value in (("seg25_softk_rec_weight", self.softk_rec_weight),
                            ("seg25_softk_rec_temperature", self.softk_rec_temperature)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and strictly positive; soft-k rec is mandatory")
        self.consistency_weight = float(getattr(config, "consistency_weight", 0.1))
        if not math.isfinite(self.consistency_weight) or self.consistency_weight < 0:
            raise ValueError("consistency_weight must be finite and nonnegative")
        if not use_segment or overlap == 0:
            self.consistency_weight = 0.

        # V2 deliberately keeps the exact same parameter structure as legacy,
        # so an existing SegModeDecoder25 checkpoint can still be loaded with
        # strict=True and then fine-tuned.  The changes below only alter how
        # candidates are supervised and how the eval prior is sampled.
        self.wta_rec_weight = float(getattr(config, "seg25_wta_rec_weight", 1.0))
        self.mode_cls_weight_v2 = float(getattr(config, "seg25_mode_cls_weight", 0.005))
        self.anchor_keep_weight = float(getattr(config, "seg25_anchor_keep_weight", 0.05))
        self.energy_weight_v2 = float(getattr(config, "seg25_energy_weight", 0.05))
        self.energy_warmup_epochs = int(getattr(config, "seg25_energy_warmup_epochs", 10))
        self.position_weight = float(getattr(config, "seg25_position_weight", 0.10))
        self.heading_weight = float(getattr(config, "seg25_heading_weight", 0.02))
        self.kinematic_weight = float(getattr(config, "seg25_kinematic_weight", 0.02))
        self.collision_weight = float(getattr(config, "seg25_collision_weight", 0.10))
        self.route_weight = float(getattr(config, "seg25_route_weight", 0.01))
        self.label_smoothing = float(getattr(config, "seg25_label_smoothing", 0.05))
        self.collision_margin = float(getattr(config, "seg25_collision_margin", 3.0))
        self.collision_temperature = float(
            getattr(config, "seg25_collision_temperature", 0.5)
        )
        self.route_margin = float(getattr(config, "seg25_route_margin", 3.0))
        self.route_temperature = float(getattr(config, "seg25_route_temperature", 0.5))
        self.kinematic_dt = float(getattr(config, "seg25_kinematic_dt", 0.1))
        default_eval_noise = 0.0 if self.loss_version == "wta_safety_v2" else 1.0
        configured_eval_noise = getattr(config, "seg25_inference_noise_scale", None)
        self.inference_noise_scale = float(
            default_eval_noise if configured_eval_noise is None else configured_eval_noise
        )
        self.training_noise_scale = float(
            getattr(config, "seg25_training_noise_scale", 1.0)
        )
        nonnegative = {
            "seg25_wta_rec_weight": self.wta_rec_weight,
            "seg25_mode_cls_weight": self.mode_cls_weight_v2,
            "seg25_anchor_keep_weight": self.anchor_keep_weight,
            "seg25_energy_weight": self.energy_weight_v2,
            "seg25_position_weight": self.position_weight,
            "seg25_heading_weight": self.heading_weight,
            "seg25_kinematic_weight": self.kinematic_weight,
            "seg25_collision_weight": self.collision_weight,
            "seg25_route_weight": self.route_weight,
            "seg25_inference_noise_scale": self.inference_noise_scale,
            "seg25_training_noise_scale": self.training_noise_scale,
        }
        for name, value in nonnegative.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.energy_warmup_epochs < 0:
            raise ValueError("seg25_energy_warmup_epochs must be nonnegative")
        if not 0 <= self.label_smoothing < 1:
            raise ValueError("seg25_label_smoothing must be in [0, 1)")
        for name, value in (
            ("seg25_collision_margin", self.collision_margin),
            ("seg25_collision_temperature", self.collision_temperature),
            ("seg25_route_margin", self.route_margin),
            ("seg25_route_temperature", self.route_temperature),
            ("seg25_kinematic_dt", self.kinematic_dt),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and strictly positive")
        if self.mode_bank_full.shape != (self.full_num_modes, t, 4):
            raise ValueError("Parent anchor loader must produce mode_bank_full [M,T,4]")
        if not torch.isfinite(self.mode_bank_full).all() or not torch.isfinite(self.mode_bank_std_full).all():
            raise ValueError("Anchor means/std must be finite")
        # Anchor means need not be unit vectors (e.g. averaged cos/sin).
        # Preserve their original scale and std; normalize only sampled priors.

        # Keep parent data/normalizer helpers. Exclude unused inherited heads
        # from optimization/DDP instead of guessing which parent attrs to delete.
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.drift_net = _EnergySegmentNet(self.drift_net, config,
                                            self.full_num_modes, list(self.segment_starts))
        for parameter in self.drift_net.parameters():
            parameter.requires_grad_(True)
        if (not use_multimode or
                (self.loss_version == "legacy" and not use_energy)):
            # Avoid unused trainable parameters in the existing DDP training loop.
            self.drift_net.mass_head.requires_grad_(False)
        self.use_bridge_prior = False
        self.use_top_supervision = False
        self.residual_drift_loss = False
        self.use_drift_obj = use_energy
        # A local CPU generator neither advances global RNG nor resamples eval.
        rng = torch.Generator(device="cpu").manual_seed(int(getattr(config, "seed", 3407)))
        noise = torch.randn(self.full_num_modes, 1, t, 4, generator=rng)
        self.register_buffer("inference_noise", noise, persistent=True)

    def _prior(self, mode: Tensor, draws: int):
        b, m, t, d = mode.shape
        shape = (b, m, draws, t, d)
        if not self.seg25_use_anchor_noise:
            noise = mode.new_zeros(shape)
        elif self.training:
            noise = (torch.randn(shape, device=mode.device, dtype=mode.dtype)
                     * self.training_noise_scale)
        else:
            noise = (self.inference_noise[:m].to(mode)[None].expand(shape)
                     * self.inference_noise_scale)
        # Identical mean/std convention to the existing anchor Gaussian sampler.
        prior = mode[:, :, None] + self.mode_bank_std_full[:m].to(mode)[None, :, None] * noise
        anchor_direction = _unit_heading(mode[..., 2:4])[:, :, None]
        cs = _unit_heading(prior[..., 2:4], fallback=anchor_direction)
        return torch.cat((prior[..., :2], cs), -1)

    def _segments(self, trajectory):
        return torch.stack([trajectory[:, :, s:s + self.action_len]
                            for s in self.segment_starts], dim=2)

    @staticmethod
    def _gather_mode(x: Tensor, index: Tensor) -> Tensor:
        """Gather one mode from [B,M,...] with an index [B]."""
        batch = torch.arange(x.shape[0], device=x.device)
        return x[batch, index]

    def _v2_assignment(self, mode: Tensor, target: Tensor, inputs: dict):
        """Assign GT to the closest clean anchor in metric position/heading space."""
        with torch.no_grad(), torch.autocast(device_type=mode.device.type, enabled=False):
            mode_world = self._postprocess_prediction(_work(mode))
            target_world = inputs.get("ego_future_gt")
            if target_world is None:
                target_world = self._postprocess_prediction(_work(target))
            else:
                target_world = _work(target_world[..., :target.shape[-2], :4])
            pos = F.smooth_l1_loss(
                mode_world[..., :2],
                target_world[:, None, :, :2].expand_as(mode_world[..., :2]),
                reduction="none",
            ).mean((-1, -2))
            mode_heading = _unit_heading(mode_world[..., 2:4])
            gt_heading = _unit_heading(target_world[..., 2:4])[:, None]
            heading = (1.0 - (mode_heading * gt_heading).sum(-1)).mean(-1)
            distance = pos + 0.2 * heading
            return distance.argmin(-1), distance, target_world

    def _v2_anchor_keep(self, samples: Tensor, mode: Tensor, winner: Tensor) -> Tensor:
        """Keep non-responsible modes close to their own clean anchors."""
        if samples.shape[1] <= 1:
            return samples.new_zeros((), dtype=torch.float32)
        with torch.autocast(device_type=samples.device.type, enabled=False):
            clean = _work(mode).clone()
            clean[..., 2:4] = _unit_heading(clean[..., 2:4])
            error = F.smooth_l1_loss(
                _work(samples), clean[:, :, None].expand_as(samples), reduction="none"
            ).mean((-1, -2, -3))
            keep = torch.ones_like(error, dtype=torch.bool)
            keep.scatter_(1, winner[:, None], False)
            return error.masked_select(keep).mean()

    def _v2_kinematic_loss(self, pred_xy: Tensor, target_xy: Tensor) -> Tensor:
        """Acceleration/jerk imitation in metric space, excluding origin artifacts."""
        if pred_xy.shape[-2] < 3:
            return pred_xy.new_zeros((), dtype=torch.float32)
        dt = self.kinematic_dt
        pred_v = torch.diff(pred_xy, dim=-2) / dt
        gt_v = torch.diff(target_xy, dim=-2) / dt
        pred_a = torch.diff(pred_v, dim=-2) / dt
        gt_a = torch.diff(gt_v, dim=-2) / dt
        loss = F.smooth_l1_loss(pred_a / 5.0, gt_a / 5.0)
        if pred_xy.shape[-2] >= 4:
            pred_j = torch.diff(pred_a, dim=-2) / dt
            gt_j = torch.diff(gt_a, dim=-2) / dt
            loss = loss + 0.25 * F.smooth_l1_loss(pred_j / 10.0, gt_j / 10.0)
        return loss

    def _v2_collision_loss(self, pred_world: Tensor, inputs: dict) -> Tensor:
        """All-mode differentiable clearance proxy against future agents."""
        neighbors = inputs.get("neighbors_future_gt")
        invalid = inputs.get("neighbors_future_mask")
        if neighbors is None or invalid is None or neighbors.shape[1] == 0:
            return pred_world.new_zeros((), dtype=torch.float32)
        t = min(pred_world.shape[-2], neighbors.shape[-2], invalid.shape[-1])
        if t == 0:
            return pred_world.new_zeros((), dtype=torch.float32)
        with torch.autocast(device_type=pred_world.device.type, enabled=False):
            pred_xy = _work(pred_world[..., :t, :2])
            neighbor_xy = _work(neighbors[..., :t, :2]).permute(0, 2, 1, 3)
            valid = (~invalid[..., :t].to(torch.bool)).permute(0, 2, 1)
            distance = torch.linalg.vector_norm(
                pred_xy[:, :, :, None] - neighbor_xy[:, None], dim=-1
            )
            distance = distance.masked_fill(~valid[:, None], 1e4)
            nearest = distance.amin(-1)
            valid_time = valid.any(-1)
            penalty = F.softplus(
                (self.collision_margin - nearest) / self.collision_temperature
            ) * self.collision_temperature
            weight = valid_time[:, None].to(penalty)
            denominator = (weight.sum() * pred_world.shape[1]).clamp_min(1.0)
            return (penalty * weight).sum() / denominator

    def _v2_route_loss(self, pred_world: Tensor, inputs: dict) -> Tensor:
        """Lightweight route-corridor proxy; uses raw metric route points when present."""
        raw = inputs.get("raw_inputs_for_pdm")
        route = raw.get("route_lanes") if isinstance(raw, dict) else None
        if route is None or route.ndim != 4:
            return pred_world.new_zeros((), dtype=torch.float32)
        # Decimation bounds memory for the original 1536-sample global batch.
        route = route[:, :, ::4]
        pred_xy = pred_world[:, :, ::4, :2]
        b, m, q, _ = pred_xy.shape
        route_xy = route[..., :2].reshape(b, -1, 2)
        route_valid = route.abs().sum(-1).gt(1e-6).reshape(b, -1)
        if route_xy.shape[1] == 0:
            return pred_world.new_zeros((), dtype=torch.float32)
        with torch.autocast(device_type=pred_world.device.type, enabled=False):
            distance = torch.cdist(
                _work(pred_xy).reshape(b, m * q, 2), _work(route_xy), p=2
            )
            distance = distance.masked_fill(~route_valid[:, None], 1e4)
            nearest = distance.amin(-1).reshape(b, m, q)
            valid_scene = route_valid.any(-1)[:, None, None]
            penalty = F.softplus(
                (nearest - self.route_margin) / self.route_temperature
            ) * self.route_temperature
            weight = valid_scene.to(penalty)
            denominator = (weight.sum() * m * q).clamp_min(1.0)
            return (penalty * weight).sum() / denominator

    def _v2_loss(self, samples: Tensor, logits: Tensor, mode: Tensor,
                 target: Tensor, consistency_raw: Tensor, inputs: dict) -> dict:
        """Winner-takes-all multimodal objective with safety/feasibility proxies."""
        b, m, _, _, _ = samples.shape
        winner, anchor_distance, target_world = self._v2_assignment(mode, target, inputs)
        selected = self._gather_mode(samples, winner)  # [B,K,T,4]
        target_draws = target[:, None].expand_as(selected)
        with torch.autocast(device_type=samples.device.type, enabled=False):
            rec_raw = F.smooth_l1_loss(_work(selected), _work(target_draws))
            cls_raw = F.cross_entropy(
                _work(logits), winner, label_smoothing=self.label_smoothing
            )
            keep_raw = self._v2_anchor_keep(samples, mode, winner)
            selected_world = self._postprocess_prediction(_work(selected))
            target_xy = _work(target_world[:, None, :, :2]).expand_as(
                selected_world[..., :2]
            )
            position_raw = F.smooth_l1_loss(selected_world[..., :2], target_xy)
            pred_heading = _unit_heading(selected_world[..., 2:4])
            gt_heading = _unit_heading(_work(target_world[..., 2:4]))[:, None]
            heading_raw = (1.0 - (pred_heading * gt_heading).sum(-1)).mean()
            kinematic_raw = self._v2_kinematic_loss(selected_world[..., :2], target_xy)
            # The externally visible candidate is draw zero; constrain every
            # such candidate because PDM may select any of them at deployment.
            pred_world = self._postprocess_prediction(_work(samples[:, :, 0]))
            collision_raw = self._v2_collision_loss(pred_world, inputs)
            route_raw = self._v2_route_loss(pred_world, inputs)

        if self.seg25_use_energy and self.energy_weight_v2 > 0:
            # Classification owns mixture mass.  Detaching logits prevents the
            # energy term from hiding weak modes by collapsing their probability.
            energy_raw, attraction, repulsion, _ = _energy_score(
                samples, target, logits.detach()
            )
        else:
            energy_raw = rec_raw.new_zeros(())
            attraction = repulsion = energy_raw
        epoch = int(inputs.get("epoch", 0))
        warmup = (1.0 if self.energy_warmup_epochs == 0 else
                  min(max((epoch + 1) / self.energy_warmup_epochs, 0.0), 1.0))
        energy_weight = self.energy_weight_v2 * warmup

        loss_rec = self.wta_rec_weight * rec_raw
        loss_cls = self.mode_cls_weight_v2 * cls_raw
        loss_keep = self.anchor_keep_weight * keep_raw
        loss_energy = energy_weight * energy_raw
        loss_consistency = self.consistency_weight * consistency_raw
        loss_position = self.position_weight * position_raw
        loss_heading = self.heading_weight * heading_raw
        loss_kinematic = self.kinematic_weight * kinematic_raw
        loss_collision = self.collision_weight * collision_raw
        loss_route = self.route_weight * route_raw
        total = (loss_rec + loss_cls + loss_keep + loss_energy + loss_consistency
                 + loss_position + loss_heading + loss_kinematic
                 + loss_collision + loss_route)

        pred = samples[:, :, 0]
        pred_error = self._rec_matrix(pred, target[:, None].expand_as(pred))
        model_idx = logits.detach().argmax(-1)
        oracle_idx = pred_error.detach().argmin(-1)
        batch = torch.arange(b, device=samples.device)
        model_world = pred_world[batch, model_idx]
        metric_error = torch.linalg.vector_norm(
            model_world[..., :2] - target_world[..., :2], dim=-1
        )
        assignment_hist = F.one_hot(winner, num_classes=m).float().mean(0)
        assignment_entropy = -(
            assignment_hist * assignment_hist.clamp_min(1e-12).log()
        ).sum()
        return {
            "loss": total,
            "loss_ego_rec": loss_rec,
            "loss_drift": loss_energy,
            "loss_consistency": loss_consistency,
            "loss_mode_cls": loss_cls,
            "loss_anchor_keep": loss_keep,
            "loss_position": loss_position,
            "loss_heading": loss_heading,
            "loss_kinematic": loss_kinematic,
            "loss_collision": loss_collision,
            "loss_route": loss_route,
            "wta_rec_loss_raw": rec_raw.detach(),
            "mode_cls_loss_raw": cls_raw.detach(),
            "anchor_keep_loss_raw": keep_raw.detach(),
            "energy_score_raw": energy_raw.detach(),
            "energy_attraction": attraction.detach().mean(),
            "energy_repulsion": repulsion.detach().mean(),
            "energy_weight": total.new_tensor(energy_weight),
            "position_loss_raw": position_raw.detach(),
            "heading_loss_raw": heading_raw.detach(),
            "kinematic_loss_raw": kinematic_raw.detach(),
            "collision_loss_raw": collision_raw.detach(),
            "route_loss_raw": route_raw.detach(),
            "mode_top1_acc": model_idx.eq(winner).float().mean(),
            "mode_gt_dist_mean": anchor_distance.amin(-1).mean(),
            "model_top1_pred_rec_mean": pred_error[batch, model_idx].mean(),
            "model_selection_regret": (
                pred_error[batch, model_idx] - pred_error[batch, oracle_idx]
            ).mean(),
            "model_top1_world_ade": metric_error.mean(),
            "model_top1_world_fde": metric_error[:, -1].mean(),
            "anchor_assignment_entropy": assignment_entropy,
            "winner_idx": winner,
            "model_idx": model_idx,
            "oracle_idx": oracle_idx,
            "pred_world": pred_world,
            "target_world": target_world,
        }

    @staticmethod
    def _reconstruction(samples: Tensor, target: Tensor, anchors: Tensor,
                        temperature: float = .1) -> Tensor:
        """Anchor-conditioned multi-anchor SmoothL1 reconstruction.

        Samples [B,M,K,T,4], clean anchors [B,M,T,4], target [B,T,4] use
        the same normalized xycs coordinates. D is mean SmoothL1 over T,4.

        omega[b,m] = stopgrad(softmax_m(-D(anchors[b,m], target[b]) / tau))
        L = mean_b(sum_m(omega[b,m] * mean_k(D(samples[b,m,k], target[b])))).

        Compute responsibility from the unperturbed anchor means, never from
        predictions, noisy priors or learned mixture probabilities. K denotes
        independent latent draws (2 in training); each draw of one mode shares
        that mode's responsibility. Gradients flow only through predictions.
        M=1 gives ordinary mean SmoothL1; tau -> 0 selects the nearest ANCHOR.
        This is weighted reconstruction, not a prediction-error soft-min.
        """
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Reconstruction temperature must be finite and strictly positive")
        if samples.ndim != 5 or samples.shape[-1] != 4:
            raise ValueError("Expected samples [B,M,K,T,4]")
        if min(samples.shape) < 1 or target.shape != (samples.shape[0], *samples.shape[-2:]):
            raise ValueError("Expected nonempty samples and target [B,T,4]")
        if anchors.shape != (samples.shape[0], samples.shape[1], *samples.shape[-2:]):
            raise ValueError("Expected clean anchors [B,M,T,4] aligned with the sample modes")
        with torch.autocast(device_type=samples.device.type, enabled=False):
            x = _work(samples)
            y = _work(target.detach())
            with torch.no_grad():
                z = _work(anchors.detach())
                anchor_error = F.smooth_l1_loss(
                    z, y[:, None].expand_as(z), reduction="none").mean((-1, -2))
                # Center before scaling so the largest softmax input is zero.
                anchor_error = anchor_error - anchor_error.amin(dim=1, keepdim=True)
                responsibility = (-anchor_error / temperature).softmax(dim=1)
            prediction_error = F.smooth_l1_loss(
                x, y[:, None, None].expand_as(x), reduction="none").mean((-1, -2))
            return (responsibility * prediction_error.mean(dim=2)).sum(dim=1).mean()

    @torch.no_grad()
    def _diagnostics(self, mode, prior, prediction, target):
        gt = target[:, None].expand_as(prediction)
        mode_error = self._rec_matrix(mode, gt)
        prior_error = self._rec_matrix(prior, gt)
        pred_error = self._rec_matrix(prediction.detach(), gt)
        top = mode_error.argmin(-1)
        oracle = pred_error.argmin(-1)
        batch = torch.arange(prediction.shape[0], device=prediction.device)
        result = {"best_idx": oracle, "top1_idx": top,
                  "top1_idx_mean": top.float().mean()}
        for label, error in (("mode", mode_error), ("prior", prior_error), ("pred", pred_error)):
            result[f"{label}_rec_mean"] = error.mean()
            result[f"top1_{label}_rec_mean"] = error[batch, top].mean()
            result[f"best_{label}_rec_mean"] = error.min(-1).values.mean()
        result.update({
            "top1_refine_improve_from_prior": (prior_error[batch, top] - pred_error[batch, top]).mean(),
            "oracle_refine_improve_from_prior": (prior_error.min(-1).values - pred_error.min(-1).values).mean(),
            "mean_refine_improve_from_prior": (prior_error - pred_error).mean(),
            "best_refine_improve_from_prior": (prior_error.min(-1).values - pred_error.min(-1).values).mean(),
            "anchor_prior_rec_mean": prior_error.mean(),
            "best_anchor_prior_rec_mean": prior_error.min(-1).values.mean(),
            "best_refine_improve_from_anchor_prior": (prior_error.min(-1).values - pred_error.min(-1).values).mean(),
        })
        return result

    def forward(self, encoder_outputs, inputs):
        scene, route, _ = self._extract_common_inputs(encoder_outputs, inputs)
        mask = _scene_mask(scene, encoder_outputs, inputs)
        self.epoch = inputs.get("epoch", 0)
        b = scene.shape[0]
        mode = self._expand_mode_bank_full(b, world=False).to(device=scene.device)
        mode = mode[:, :self.active_num_modes]  # Select BEFORE sampling/Transformer.
        draws = self.TRAIN_DRAWS if self.training else 1
        prior_draws = self._prior(mode, draws)
        samples, logits, route_ctx, consistency_raw = self.drift_net(
            prior_draws, scene, route, mask, inputs["ego_current_state"],
            compute_consistency=self.training and self.consistency_weight > 0)
        # First independent draw preserves the original external M-candidate API.
        pred, prior = samples[:, :, 0], prior_draws[:, :, 0]
        delta = pred - prior
        probability = logits.float().softmax(-1)
        outputs = {
            "pred_all": pred, "delta_all": delta,
            "delta_seg": self._segments(delta), "pred_segments": self._segments(pred),
            "mode_logits": logits, "component_probabilities": probability,
            "scorer_scene_tokens": scene.detach().masked_fill(mask[..., None], 0.),
            "scorer_route_ctx": route_ctx.detach(),
            "scorer_scene_padding_mask": mask.detach(),
            "prediction_all_world": self._postprocess_prediction(pred.detach()),
        }
        if self.training:
            target = inputs["sampled_trajectories"][:, :self._future_len]
            if self.loss_version == "wta_safety_v2":
                v2 = self._v2_loss(
                    samples, logits, mode, target, consistency_raw, inputs
                )
                winner = v2.pop("winner_idx")
                model_idx = v2.pop("model_idx")
                v2.pop("oracle_idx")
                v2.pop("pred_world")
                v2.pop("target_world")
                diagnostics = self._diagnostics(mode, prior, pred, target)
                batch = torch.arange(b, device=pred.device)
                pred_top = pred[batch, winner]
                pred_model = pred[batch, model_idx]
                pred_oracle = pred[batch, diagnostics["best_idx"]]
                loss = v2["loss"]
                zero = loss.new_zeros(())
                outputs.update({
                    **v2,
                    "consistency_loss_raw": consistency_raw.detach(),
                    "consistency_weight": loss.new_tensor(self.consistency_weight),
                    "component_entropy": -(
                        probability.detach()
                        * probability.detach().clamp_min(1e-12).log()
                    ).sum(-1).mean(),
                    "drift_samples_per_mode": loss.new_tensor(draws),
                    "drift_sample_count": loss.new_tensor(
                        draws * self.active_num_modes
                    ),
                    "loss_arm_rec": zero,
                    "loss_nonpos_delta_reg": zero,
                    "pred_neighbor_loss": zero,
                    "drift_weight": v2["energy_weight"],
                    # WTA regression and explicit CE teach the generator and
                    # selector separately.  The model-selected candidate is
                    # logged so its deployment regret is visible.
                    "prediction": pred_top,
                    "prediction_candidate_top1": pred_top,
                    "prediction_model_top1": pred_model,
                    "prediction_candidate_best": pred_oracle,
                    "prediction_all": pred,
                    "prior_all": prior,
                    "mode_all": mode,
                    "anchor_prior_all": self._postprocess_prediction(prior),
                    "target": target,
                    **diagnostics,
                    "top1_idx": winner,
                    "top1_idx_mean": winner.float().mean(),
                })
                return outputs

            # Shared base objective in full training and all ablations.
            # Use clean mode means; neither sampled priors nor predictions
            # determine which anchors receive reconstruction supervision.
            softk_rec_raw = self._reconstruction(
                samples, target, anchors=mode, temperature=self.softk_rec_temperature)
            loss_rec = self.softk_rec_weight * softk_rec_raw
            if self.seg25_use_energy:
                loss_drift, attraction, repulsion, probability = _energy_score(samples, target, logits)
            else:
                # Do not execute energy, pair weights or cdist on this path.
                loss_drift = loss_rec.new_zeros(())
                attraction = repulsion = loss_drift
            loss_consistency = self.consistency_weight * consistency_raw
            loss = loss_drift + loss_rec + loss_consistency
            diagnostics = self._diagnostics(mode, prior, pred, target)
            batch = torch.arange(b, device=pred.device)
            top = diagnostics["top1_idx"]
            pred_top = pred[batch, top]
            pred_oracle = pred[batch, diagnostics["best_idx"]]
            zero = loss.new_zeros(())
            outputs.update({
                "loss": loss, "loss_drift": loss_drift,
                "loss_consistency": loss_consistency,
                "consistency_loss_raw": consistency_raw.detach(),
                "consistency_weight": loss.new_tensor(self.consistency_weight),
                "energy_attraction": attraction.detach().mean(),
                "energy_repulsion": repulsion.detach().mean(),
                "component_entropy": -(probability.detach() * probability.detach().clamp_min(1e-12).log()).sum(-1).mean(),
                "drift_samples_per_mode": loss.new_tensor(draws),
                "drift_sample_count": loss.new_tensor(draws * self.active_num_modes),
                "loss_ego_rec": loss_rec, "loss_arm_rec": zero,
                "softk_rec_loss_raw": softk_rec_raw.detach(),
                "softk_rec_weight": loss.new_tensor(self.softk_rec_weight),
                "softk_rec_temperature": loss.new_tensor(self.softk_rec_temperature),
                "loss_nonpos_delta_reg": zero, "pred_neighbor_loss": zero,
                "drift_weight": loss.new_tensor(float(self.seg25_use_energy)),
                "prediction": pred_top, "prediction_candidate_top1": pred_top,
                "prediction_candidate_best": pred_oracle,
                "prediction_all": pred, "prior_all": prior, "mode_all": mode,
                "anchor_prior_all": self._postprocess_prediction(prior), "target": target,
                **diagnostics,
            })
            return outputs

        world = outputs["prediction_all_world"]
        # Do not masquerade mixture mass as the external scorer's safety score.
        # Keep the legacy reranker contract (prediction/best_idx initially None).
        choice = probability.argmax(-1)
        batch = torch.arange(b, device=world.device)
        outputs.update({
            "prediction_all": world,
            "mode_all": self._postprocess_prediction(mode),
            "prior_all": self._postprocess_prediction(prior),
            "candidate_scores": None if self.active_num_modes > 1 else logits.new_zeros(b, 1),
            "best_idx": None if self.active_num_modes > 1 else choice,
            "prediction_rerank": None if self.active_num_modes > 1 else world[:, 0],
            "prediction": None if self.active_num_modes > 1 else world[:, 0],
            "mixture_best_idx": choice, "prediction_mixture_best": world[batch, choice],
        })
        return outputs
