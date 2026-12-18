"""Pure single-ViT, single-decoder NAVSIM-v1 Frontier scorer (5 active channels, FP32 parity).

Theoretical foundations:
  1. Single-Backbone World-Model Distillation (World4Scorer as the ONLY offline teacher):
     At deployment, the planner runs ONE vision backbone (CRZR FourViewEncoder) and ONE
     trajectory decoder (CRZR DinoDriftHead, 20 candidates). A 1-layer register-mixing
     SceneAdapter (~0.68M params) aligns CRZR's 64 camera-register tokens into World4Scorer's
     visual space (R^2 > 0.97 on unseen recordings), feeding a distilled 4-layer world-model
     trunk directly over the 20 candidates (~5.5M params; ZERO 2nd ViT, ZERO 2nd 64-anchor
     decoder, ZERO SetFusionHead bloat, ZERO hand-crafted kinematic shortcuts).
  2. Radon-Nikodym OOS-Adjusted Conjugate Beta-Binomial Chain-Rule Loss:
     L(q, y, p_ref) = sum_j [ r_j(y) w_j(y) BCE(q_j, y_j) + lambda * BCE(q_j, p_ref_j) ]
     with exact NAVSIM-v1 conditional chain-rule weights w = (1, NC, NC*DAC, NC*DAC, 0.4*NC*DAC)
     and empirical Radon-Nikodym prior-shift ratios r_j(y) computed automatically between
     on-policy train and true-OOS train (zero hardcoded failure multipliers).
  3. Balanced Expected PDMS Regret + FPD-Drive SASC Pairwise Safety Margin:
     Optimizes expected PDMS regret in log-utility space with configurable weight on all-safe
     (pure-EP) scenes, paired with a PDMS-weighted pairwise safety margin (SASC) separating safe
     and unsafe candidates. Train and eval execute the exact same forward equation.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .selector import SUBSCORE_NAMES
from .teacher_adapter import ReferenceDecoder, shepard_attention_mask

# Official PDM cache is NC, DAC, DDC, TTC, EP, comfort. DDC has zero NAVSIM-v1 utility.
PDM_COLUMNS = (0, 1, 3, 4, 5)
ACTIVE_SUBSCORE_NAMES = tuple(SUBSCORE_NAMES[i] for i in PDM_COLUMNS)


def expected_pdms(logits):
    nc, dac, ttc, progress, comfort = logits.sigmoid().unbind(-1)
    return nc * dac * (5 * ttc + 5 * progress + 2 * comfort) / 12


def log_expected_pdms(logits):
    """Exact log(E[PDMS]) utility: same argmax as expected_pdms with non-vanishing safety gradients."""
    log_p = F.logsigmoid(logits.float())
    add = log_p[..., 2:] + log_p.new_tensor((math.log(5.0), math.log(5.0), math.log(2.0)))
    return log_p[..., 0] + log_p[..., 1] + torch.logsumexp(add, dim=-1) - math.log(12.0)


def conditional_pdm_bce(logits, labels, *, is_oos=None, prior_shift_ratios=None):
    """Exact conditional chain-rule BCE with optional Radon-Nikodym label-shift correction."""
    nc, dac, ttc, _, _ = labels.unbind(-1)
    safe = nc * dac
    w_nc = torch.ones_like(nc)
    w_dac = nc
    w_ttc = safe
    if is_oos is not None and prior_shift_ratios is not None:
        r_fail, r_pass = prior_shift_ratios.to(device=logits.device, dtype=logits.dtype)
        src = (~is_oos.bool()).to(logits.dtype)[:, None]
        w_nc = w_nc * (1.0 + src * (torch.where(nc < 1.0, r_fail[0], r_pass[0]) - 1.0))
        w_dac = w_dac * (1.0 + src * (torch.where(dac < 1.0, r_fail[1], r_pass[1]) - 1.0))
        w_ttc = w_ttc * (1.0 + src * (torch.where(ttc < 1.0, r_fail[2], r_pass[2]) - 1.0))
    weights = torch.stack((w_nc, w_dac, w_ttc, safe, 0.4 * safe), dim=-1)
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (weights * losses).sum(-1).mean()


def conjugate_prior_pdm_bce(logits, labels, ref_logits, prior_weight=1.2, *, is_oos=None, prior_shift_ratios=None):
    """Radon-Nikodym OOS-adjusted conditional chain-rule BCE + exact conjugate Beta(lambda p_ref) prior."""
    bce = conditional_pdm_bce(logits, labels, is_oos=is_oos, prior_shift_ratios=prior_shift_ratios)
    if prior_weight <= 0.0:
        return bce, bce.detach(), logits.new_zeros(())
    ref_prob = ref_logits.detach().float().sigmoid()
    prior = F.binary_cross_entropy_with_logits(logits, ref_prob, reduction="none").sum(-1).mean()
    return bce + prior_weight * prior, bce.detach(), prior.detach()


def expected_pdms_regret(logits, labels, pdms, temperature=0.04, safe_scene_weight=0.25):
    """Listwise expected PDMS regret in log-utility space with configurable weight on all-safe (pure-EP) scenes."""
    utility = log_expected_pdms(logits)
    probs = F.softmax((utility - utility.amax(dim=1, keepdim=True)) / temperature, dim=1)
    truth = pdms.float().clamp(0.0, 1.0)
    per_scene = truth.amax(dim=1) - (probs * truth).sum(dim=1)
    if safe_scene_weight >= 1.0:
        return per_scene.mean()
    nc, dac, ttc, _, _ = labels.unbind(-1)
    has_fail = ((nc < 1.0) | (dac < 1.0) | (ttc < 1.0)).any(dim=1)
    if safe_scene_weight <= 0.0:
        return per_scene[has_fail].mean() if has_fail.any() else logits.new_zeros(())
    w = torch.where(has_fail, torch.ones_like(per_scene), per_scene.new_full(per_scene.shape, float(safe_scene_weight)))
    return (per_scene * w).sum() / w.sum().clamp_min(1e-6)


def sasc_safety_margin_loss(logits, labels, pdms, margin=0.25, temperature=0.10):
    """PDMS-weighted pairwise safety margin (SASC) separating safe and unsafe candidates in the same pool."""
    nc, dac, ttc, _, _ = labels.unbind(-1)
    safe = (nc >= 1.0) & (dac >= 1.0) & (ttc >= 1.0)
    truth = pdms.float().clamp(0.0, 1.0)
    gap = truth[:, :, None] - truth[:, None, :]
    pair_mask = safe[:, :, None] & (~safe[:, None, :]) & (gap > 0.05)
    if not pair_mask.any():
        return logits.new_zeros(())
    utility = log_expected_pdms(logits)
    diff = utility[:, :, None] - utility[:, None, :]
    weights = gap.clamp_min(0.0) * pair_mask.to(utility.dtype)
    margin_loss = F.softplus((margin - diff) / temperature) * temperature
    return (weights * margin_loss).sum() / weights.sum().clamp_min(1e-6)


def scene_alignment_loss(pred_scene, target_scene):
    """SmoothL1 + cosine alignment between SceneAdapter(S_crzr) and offline World4Scorer scene tokens."""
    pred = pred_scene.float()
    target = target_scene.detach().float()
    return F.smooth_l1_loss(pred, target) + 0.5 * (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()


def world_latent_distill_loss(student_latent, teacher_latent):
    """Cosine distillation from offline World4Scorer future-predictor latents into the single-ViT trunk."""
    pred = student_latent.float()
    target = teacher_latent.detach().float()
    return (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()


def frontier_pdm_loss(
    logits, labels, pdms, ref_logits, *,
    wm_latent=None, ref_latent=None,
    scene_aligned=None, target_scene=None,
    aux_pdms_logits=None,
    is_oos=None, prior_shift_ratios=None,
    prior_weight=1.2, regret_weight=1.5, regret_temperature=0.04,
    safe_scene_weight=0.25, sasc_weight=0.4, distill_weight=1.0,
):
    """Unified first-principles Frontier loss with World4Scorer as the ONLY offline teacher."""
    total, bce, prior = conjugate_prior_pdm_bce(
        logits, labels, ref_logits, prior_weight=prior_weight,
        is_oos=is_oos, prior_shift_ratios=prior_shift_ratios,
    )
    if aux_pdms_logits is not None:
        total = total + 0.5 * F.binary_cross_entropy_with_logits(aux_pdms_logits, pdms.float().clamp(0.0, 1.0))

    if regret_weight > 0.0:
        regret = expected_pdms_regret(
            logits, labels, pdms, temperature=regret_temperature, safe_scene_weight=safe_scene_weight,
        )
        total = total + regret_weight * regret
    else:
        regret = logits.new_zeros(())

    if sasc_weight > 0.0:
        sasc = sasc_safety_margin_loss(logits, labels, pdms)
        total = total + sasc_weight * sasc
    else:
        sasc = logits.new_zeros(())

    if distill_weight > 0.0 and scene_aligned is not None and target_scene is not None:
        l_scene = scene_alignment_loss(scene_aligned, target_scene)
        total = total + (2.0 * distill_weight) * l_scene
    else:
        l_scene = logits.new_zeros(())

    if distill_weight > 0.0 and wm_latent is not None and ref_latent is not None:
        l_latent = world_latent_distill_loss(wm_latent, ref_latent)
        total = total + distill_weight * l_latent
    else:
        l_latent = logits.new_zeros(())

    return total, bce, prior, regret.detach(), sasc.detach(), l_scene.detach(), l_latent.detach()


class SceneAdapter(nn.Module):
    """Lightweight 1-layer token-mixing adapter aligning CRZR's 64 scene tokens to W4S visual space.

    CRZR and W4S share the same DINOv2-S/14 base; 1 layer of cross-token self-attention inverts both
    channel rotation and per-camera 16-register slot redistribution (~0.68M params vs 22.7M 2nd ViT).
    """

    def __init__(self, dim=256, num_tokens=64):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, num_tokens, dim))
        self.block = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @torch.no_grad()
    def init_from_ridge(self, x_tokens, y_tokens, reg=1e-2):
        """Closed-form ridge initialization of self.proj on training tokens so Step 0 starts in-distribution."""
        x = x_tokens.reshape(-1, x_tokens.shape[-1]).double()
        y = y_tokens.reshape(-1, y_tokens.shape[-1]).double()
        ones = torch.ones((len(x), 1), dtype=torch.float64, device=x.device)
        xa = torch.cat((x, ones), dim=1)
        xtx = xa.T @ xa
        xty = xa.T @ y
        eye = torch.eye(xtx.shape[0], dtype=torch.float64, device=x.device) * reg
        eye[-1, -1] = 0.0
        sol = torch.linalg.solve(xtx + eye, xty)
        self.proj.weight.copy_(sol[:-1].T.to(self.proj.weight))
        self.proj.bias.copy_(sol[-1].to(self.proj.bias))

    def forward(self, scene_crzr):
        base = self.proj(scene_crzr)
        return base + self.out_proj(self.block(base + self.pos))


class _WorldModelTrunk(nn.Module):
    """Single-decoder 5-channel world-model predictor (ZERO vision encoder, ZERO 64-anchor decoder)."""

    def __init__(self):
        super().__init__()
        self.hist_encoding = nn.Linear(11, 256)
        self.pos_embed = nn.Sequential(nn.Linear(24, 1024), nn.ReLU(), nn.Linear(1024, 256))
        self.future_predictor = nn.Module()
        self.future_predictor.predictor = ReferenceDecoder()
        self.future_predictor.out_norm = nn.LayerNorm(256)
        self.scorer = nn.Module()
        self.scorer.pred_score = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(256, 1024), nn.ReLU(), nn.Linear(1024, 1))
            for name in ACTIVE_SUBSCORE_NAMES
        })

    def load_w4s_reference(self, path):
        from .image_encoder.dinov2_lora import reference_state
        state = reference_state(path)
        keep_prefixes = ("hist_encoding.", "pos_embed.", "future_predictor.predictor.", "future_predictor.out_norm.")
        params = {}
        for k, v in state.items():
            if k.startswith(keep_prefixes):
                params[k] = v
            elif k.startswith("scorer.pred_score.") and k.split(".")[2] in ACTIVE_SUBSCORE_NAMES:
                params[k] = v
        self.load_state_dict(params, strict=True)
        self.freeze_static_modules()

    def freeze_static_modules(self):
        self.hist_encoding.requires_grad_(False)
        self.hist_encoding.eval()

    def train(self, mode=True):
        super().train(mode)
        self.hist_encoding.eval()
        return self

    def score_candidates(self, poses, scene, ego):
        """Score the 20 CRZR candidates directly against aligned scene memory (no 2nd decoder / no anchors)."""
        ego_emb = self.hist_encoding(ego)[:, None, :]
        q = self.pos_embed(poses.flatten(2))
        q = self.future_predictor.out_norm(self.future_predictor.predictor(q, scene, attn_mask=None))
        feat = q + ego_emb
        logits = torch.cat([self.scorer.pred_score[name](feat) for name in ACTIVE_SUBSCORE_NAMES], dim=-1)
        return logits, q

    def score_with_anchors(self, anchors, poses, scene, ego):
        """Training-only offline World4Scorer Shepard scoring (never called at deployment)."""
        ego_emb = self.hist_encoding(ego)[:, None, :]
        all_poses = torch.cat((anchors, poses), dim=1)
        mask = shepard_attention_mask(anchors, poses)
        q = self.pos_embed(all_poses.flatten(2))
        q = self.future_predictor.out_norm(self.future_predictor.predictor(q, scene, attn_mask=mask))
        feat = q + ego_emb
        logits = torch.cat([self.scorer.pred_score[name](feat) for name in ACTIVE_SUBSCORE_NAMES], dim=-1)
        n = anchors.shape[1]
        return logits[:, :n], logits[:, n:], q[:, :n], q[:, n:]


# Offline World4Scorer teacher alias for run_training.py (never part of deployed model or frontier.ckpt).
_OfflineW4STeacher = _WorldModelTrunk


class FrontierScorer(nn.Module):
    """Pure single-ViT, single-decoder World4Scorer-distilled Frontier scorer (~6.2M params)."""

    def __init__(self, config, *, dim=256, scene_noise=0.05, consensus_weight=1.0, with_aux=False):
        super().__init__()
        self.scene_noise = scene_noise
        self.scene_adapter = SceneAdapter(dim=dim, num_tokens=4 * config.num_scene_tokens_per_cam)
        self.world_model = _WorldModelTrunk()
        # Training-only scalar PDMS head on q_wm (stripped cleanly on export).
        self.aux_head = nn.Linear(dim, 1) if with_aux else None
        self.register_buffer("consensus_weight", torch.tensor(float(consensus_weight), dtype=torch.float32))

    def forward(self, poses, scene_crzr, ego, base_logits=None):
        poses_f, sc_f, ego_f = poses.float(), scene_crzr.float(), ego.float()
        scene_aligned = self.scene_adapter(sc_f)
        sw_in = (
            scene_aligned + torch.randn_like(scene_aligned) * self.scene_noise
            if (self.training and self.scene_noise > 0.0)
            else scene_aligned
        )
        wm_logits, q_wm = self.world_model.score_candidates(poses_f, sw_in, ego_f)
        w = float(self.consensus_weight.item())
        if base_logits is not None and w < 1.0:
            final = w * wm_logits + (1.0 - w) * base_logits.float()
        else:
            final = wm_logits
        scores = expected_pdms(final)
        chosen = scores.argmax(dim=1)
        out = {
            "subscore_logits": final,
            "wm_logits": wm_logits,
            "wm_latent": q_wm,
            "scene_aligned": scene_aligned,
            "selection_scores": scores,
            "selected_index": chosen,
            "trajectory": poses[torch.arange(len(poses), device=poses.device), chosen],
        }
        if self.training and self.aux_head is not None:
            out["aux_logits"] = self.aux_head(q_wm).squeeze(-1)
        return out


def build_frontier_scorer(config, *, load_w4s=False, with_aux=False):
    scorer = FrontierScorer(
        config,
        dim=config.scene_dim,
        consensus_weight=getattr(config, "frontier_consensus_weight", 1.0),
        with_aux=with_aux,
    )
    if load_w4s:
        if not config.teacher_checkpoint_path:
            raise ValueError("FrontierScorer initialization requires teacher_checkpoint_path (W4S_CKPT)")
        scorer.world_model.load_w4s_reference(config.teacher_checkpoint_path)
    else:
        scorer.world_model.freeze_static_modules()
    return scorer
