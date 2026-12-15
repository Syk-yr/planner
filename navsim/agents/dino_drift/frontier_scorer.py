"""Single core NAVSIM-v1 Frontier scorer (5 active channels, FP32 parity, permutation-equivariant).

Theoretical foundations:
  1. Radon-Nikodym OOS-Adjusted Conjugate Beta-Binomial Chain-Rule Loss:
     L(q, y, p_ref) = sum_j [ r_j(y) w_j(y) BCE(q_j, y_j) + lambda * BCE(q_j, p_ref_j) ]
     where w = (1, NC, NC*DAC, NC*DAC, NC*DAC) are exact conditional chain-rule weights and
     r_j(y) = {pi_oos/pi_tr (y<1), (1-pi_oos)/(1-pi_tr) (y=1)} is the empirical Radon-Nikodym
     density ratio computed automatically between on-policy train and true-OOS train
     (zero hardcoded failure multipliers). By Bayes' rule, the symmetric conjugate Beta prior
     yields exact posterior mean q_j*(x) = (Z_j p_oos,j + lambda p_ref,j) / (Z_j + lambda),
     recovering E_oos[PDMS | x] with zero bias at calibration and anchoring censored channels.
  2. In-Distribution Shepard Self-Attention + Nonparametric 64-Anchor Manifold + Set Fusion:
     Freezing W4S vision + hist_encoding + 64-anchor generator guarantees bit-exact FP32 parity
     between cached training and raw-image deployment (zero v6_context, zero FP16 round-trip).
     Nadaraya-Watson kernel regression over the 64 native anchors provides pool-invariant OOD
     support, followed by a 2-layer permutation-equivariant set encoder with modality dropout
     (zero hand-crafted finite-difference kinematics, zero group mean/std normalization).
  3. Log-Utility Failure Regret + Conservative Consensus:
     Listwise expected PDMS regret in log-utility space focuses on scenes with safety failures;
     eval/deploy forms a conservative logit consensus with frozen CRZR (0.65 W + 0.35 CRZR).
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .selector import SUBSCORE_NAMES
from .teacher_adapter import ReferenceDecoder, shepard_attention_mask, teacher_vision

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
    """Radon-Nikodym OOS-adjusted conditional chain-rule BCE + exact conjugate Beta(λ p_ref, λ(1-p_ref)) prior.

    Adding a data-independent symmetric prior λ BCE(q, p_ref) to the importance-weighted Bernoulli
    log-likelihood yields the exact conjugate Beta-Binomial posterior mean:
      q_j*(x) = (Z_j(x) p_oos,j(x) + λ p_ref,j(x)) / (Z_j(x) + λ),  Z_j(x) = E_tr[r_j(y) w_j(y) | x].
    At calibration (p_ref == p_oos), q_j*(x) == p_oos,j(x) identically with zero systematic drift,
    while censored off-road/collision channels (w_j = 0 -> Z_j = 0) anchor smoothly to p_ref.
    """
    bce = conditional_pdm_bce(logits, labels, is_oos=is_oos, prior_shift_ratios=prior_shift_ratios)
    if prior_weight <= 0.0:
        return bce, bce.detach(), logits.new_zeros(())
    ref_prob = ref_logits.detach().float().sigmoid()
    prior = F.binary_cross_entropy_with_logits(logits, ref_prob, reduction="none").sum(-1).mean()
    return bce + prior_weight * prior, bce.detach(), prior.detach()


def failure_expected_pdms_regret(logits, labels, pdms, temperature=0.04):
    """Listwise expected PDMS regret in log-utility space, restricted to scenes with safety failures."""
    nc, dac, ttc, _, _ = labels.unbind(-1)
    has_fail = ((nc < 1.0) | (dac < 1.0) | (ttc < 1.0)).any(dim=1)
    if not has_fail.any():
        return logits.new_zeros(())
    utility = log_expected_pdms(logits[has_fail])
    probs = F.softmax((utility - utility.amax(dim=1, keepdim=True)) / temperature, dim=1)
    truth = pdms[has_fail].float().clamp(0.0, 1.0)
    return (truth.amax(dim=1) - (probs * truth).sum(dim=1)).mean()


def frontier_pdm_loss(
    logits, labels, pdms, ref_logits, *,
    nat_logits=None, nat_ref_logits=None, aux_pdms_logits=None,
    is_oos=None, prior_shift_ratios=None,
    prior_weight=1.2, regret_weight=1.2, regret_temperature=0.04,
):
    """Conjugate Beta conditional BCE (Radon-Nikodym OOS-adjusted) + failure regret + anchor consistency."""
    total, bce, prior = conjugate_prior_pdm_bce(
        logits, labels, ref_logits, prior_weight=prior_weight,
        is_oos=is_oos, prior_shift_ratios=prior_shift_ratios,
    )
    if aux_pdms_logits is not None:
        total = total + 0.5 * F.binary_cross_entropy_with_logits(aux_pdms_logits, pdms.float().clamp(0.0, 1.0))
    if regret_weight > 0.0:
        regret = failure_expected_pdms_regret(logits, labels, pdms, temperature=regret_temperature)
        total = total + regret_weight * regret
    else:
        regret = logits.new_zeros(())
    if nat_logits is not None and nat_ref_logits is not None:
        nat_loss = F.binary_cross_entropy_with_logits(
            nat_logits, nat_ref_logits.detach().float().sigmoid(), reduction="none",
        ).sum(-1).mean()
        total = total + 0.8 * nat_loss
    else:
        nat_loss = logits.new_zeros(())
    return total, bce, prior, regret.detach(), nat_loss.detach()


def intrinsic_trajectory_kinematics(poses, ego):
    """Strictly pool-invariant physical kinematics for each candidate [B, K, 8, 3] (92 dims).

    Depends ONLY on the individual candidate pose and ego initial velocity v0 — zero group mean/std
    statistics and zero constant-velocity deviation heuristics.
    """
    bsz, n_cand, horizon, _ = poses.shape
    dt = 0.5
    xy = poses[..., :2]
    psi = poses[..., 2]
    c_psi, s_psi = psi.cos(), psi.sin()

    xy_prev = torch.cat((torch.zeros_like(xy[:, :, :1, :]), xy[:, :, :-1, :]), dim=2)
    vel = (xy - xy_prev) / dt
    speed = vel.norm(dim=-1)

    v0 = ego[:, None, None, 3:5].expand(bsz, n_cand, 1, 2)
    vel_prev = torch.cat((v0, vel[:, :, :-1, :]), dim=2)
    acc = (vel - vel_prev) / dt
    a_lon = acc[..., 0] * c_psi + acc[..., 1] * s_psi
    a_lat = -acc[..., 0] * s_psi + acc[..., 1] * c_psi

    psi_prev = torch.cat((torch.zeros_like(psi[:, :, :1]), psi[:, :, :-1]), dim=2)
    dpsi = torch.atan2(torch.sin(psi - psi_prev), torch.cos(psi - psi_prev))
    yaw_rate = dpsi / dt
    curv = dpsi / (speed * dt).clamp_min(0.25)

    step = torch.stack((
        xy[..., 0] / 20.0,
        xy[..., 1] / 10.0,
        c_psi,
        s_psi,
        vel[..., 0] / 10.0,
        vel[..., 1] / 5.0,
        speed / 10.0,
        a_lon / 5.0,
        a_lat / 5.0,
        yaw_rate,
        curv.clamp(-1.0, 1.0),
    ), dim=-1)
    summary = torch.stack((
        (speed * dt).sum(dim=-1) / 40.0,
        speed.amax(dim=-1) / 15.0,
        a_lat.abs().amax(dim=-1) / 5.0,
        yaw_rate.abs().amax(dim=-1),
    ), dim=-1)
    return torch.cat((step.flatten(2), summary), dim=-1)


def anchor_manifold_features(poses, anchors, nat_logits, wm_logits):
    """Nonparametric Nadaraya-Watson kernel regression & OOD support against W4S's 64 native anchors.

    Strictly pool-invariant across the 20 candidate proposals: every statistic depends ONLY on the
    single candidate pose and the 64 frozen scene anchors (never on other candidates).
    """
    p_xy = poses[..., :2]
    a_xy = anchors[..., :2]
    d = torch.cdist(p_xy.flatten(2), a_xy.flatten(2)) / math.sqrt(8.0)

    w05 = F.softmax(-d / 0.5, dim=-1)
    w15 = F.softmax(-d / 1.5, dim=-1)
    nw_l05 = torch.bmm(w05, nat_logits)
    nw_l15 = torch.bmm(w15, nat_logits)

    nat_u = log_expected_pdms(nat_logits)
    wm_u = log_expected_pdms(wm_logits)
    top3_idx = nat_u.topk(3, dim=-1).indices
    top1_idx = top3_idx[:, 0]
    b_idx = torch.arange(len(poses), device=poses.device)

    d_top1 = d[b_idx, :, top1_idx]
    d_top3 = torch.gather(d, 2, top3_idx[:, None, :].expand(-1, poses.shape[1], -1)).mean(dim=-1)
    d_min = d.amin(dim=-1)

    top1_end = a_xy[b_idx, top1_idx, -1, :]
    end_diff = p_xy[:, :, -1, :] - top1_end[:, None, :]
    geo = torch.stack((
        (d_top1 / 5.0).clamp(0.0, 4.0),
        (d_top3 / 5.0).clamp(0.0, 4.0),
        (d_min / 3.0).clamp(0.0, 4.0),
        (end_diff[..., 0] / 5.0).clamp(-4.0, 4.0),
        (end_diff[..., 1] / 2.0).clamp(-4.0, 4.0),
        (end_diff[..., 1].abs() / 2.0).clamp(0.0, 4.0),
        torch.logsumexp(-d / 0.5, dim=-1) / 4.0,
        torch.logsumexp(-d / 1.5, dim=-1) / 4.0,
        (w05 * nat_u[:, None, :]).sum(dim=-1),
        (wm_u - nat_u[b_idx, top1_idx][:, None]).clamp(-4.0, 4.0),
    ), dim=-1)
    return nw_l05, nw_l15, geo


class _ActiveW4SReference(nn.Module):
    """Pretrained W4S world-model scorer restricted to the 5 active NAVSIM-v1 channels.

    Static upstream modules (vision, hist_encoding, init_feature, trajectory_decoder, traj_head)
    are strictly frozen in FP32 so cached training anchors and online deployment anchors match
    identically without any v6_context or FP16 round-trip.
    """

    def __init__(self, config, *, with_frontend=True):
        super().__init__()
        self.with_frontend = with_frontend
        self.hist_encoding = nn.Linear(11, 256)
        if with_frontend:
            self.vision = teacher_vision(config)
            self.init_feature = nn.Embedding(64, 256)
            self.trajectory_decoder = ReferenceDecoder()
            self.traj_head = nn.ModuleList([nn.Module()])
            self.traj_head[0].mlp = nn.Sequential(
                nn.Linear(256, 1024), nn.LayerNorm(1024), nn.ReLU(),
                nn.Linear(1024, 1024), nn.LayerNorm(1024), nn.ReLU(),
                nn.Linear(1024, 24),
            )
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
        if self.with_frontend:
            keep_prefixes += ("init_feature.", "trajectory_decoder.", "traj_head.")
        params = {}
        for k, v in state.items():
            if k.startswith(keep_prefixes):
                params[k] = v
            elif k.startswith("scorer.pred_score.") and k.split(".")[2] in ACTIVE_SUBSCORE_NAMES:
                params[k] = v
        if self.with_frontend:
            params.update({"vision." + k: v for k, v in self.vision.reference_keys(state).items()})
        self.load_state_dict(params, strict=True)
        self.freeze_static_modules()

    def freeze_static_modules(self):
        static = [self.hist_encoding]
        if self.with_frontend:
            static.extend([self.vision, self.init_feature, self.trajectory_decoder, self.traj_head])
        for mod in static:
            mod.requires_grad_(False)
            mod.eval()

    def train(self, mode=True):
        super().train(mode)
        self.hist_encoding.eval()
        if self.with_frontend:
            self.vision.eval()
            self.init_feature.eval()
            self.trajectory_decoder.eval()
            self.traj_head.eval()
        return self

    @torch.no_grad()
    def extract_frontend(self, features, ego):
        with torch.autocast(device_type=ego.device.type, enabled=False):
            scene_w4s = self.vision(features["image"]).float()
            ego_emb = self.hist_encoding(ego.float())[:, None, :]
            tokens = self.trajectory_decoder(self.init_feature.weight[None] + ego_emb, scene_w4s)
            anchors = self.traj_head[-1].mlp(tokens).reshape(len(scene_w4s), 64, 8, 3).float()
        return scene_w4s, anchors

    def score_with_anchors(self, anchors, poses, scene, ego):
        ego_emb = self.hist_encoding(ego)[:, None, :]
        all_poses = torch.cat((anchors, poses), dim=1)
        mask = shepard_attention_mask(anchors, poses)
        q = self.pos_embed(all_poses.flatten(2))
        q = self.future_predictor.out_norm(self.future_predictor.predictor(q, scene, attn_mask=mask))
        feat = q + ego_emb
        logits = torch.cat([self.scorer.pred_score[name](feat) for name in ACTIVE_SUBSCORE_NAMES], dim=-1)
        n = anchors.shape[1]
        return logits[:, :n], logits[:, n:], q[:, :n], q[:, n:]


class FrontierScorer(nn.Module):
    """Single core Frontier scorer: 5-ch Shepard W4S + nonparametric 64-anchor manifold + set fusion."""

    def __init__(self, config, *, dim=256, dropout=0.20, scene_noise=0.06, mod_drop=0.20, consensus_weight=0.65, with_aux=False):
        super().__init__()
        self.scene_noise = scene_noise
        self.mod_drop = mod_drop
        self.ref = _ActiveW4SReference(config, with_frontend=True)
        # [q_wm(256), z_2s(256), z_4s(256), wm_logits(5), crzr_logits(5), nw_l05(5), nw_l15(5), geo(10), kin(92)] = 890
        in_dim = 3 * dim + 4 * len(PDM_COLUMNS) + 10 + 92
        self.fuse_in = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim, nhead=4, dim_feedforward=dim * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(dim)
        self.delta_head = nn.Linear(dim, len(PDM_COLUMNS))
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        # Training-only non-residual scalar PDMS head (prevents residual gradient saturation on
        # saturated wm_logits without fighting the conjugate Beta subscore prior; stripped at export).
        self.aux_head = nn.Linear(dim, 1) if with_aux else None
        self.register_buffer("consensus_weight", torch.tensor(float(consensus_weight), dtype=torch.float32))

    @torch.no_grad()
    def extract_frontend(self, features, ego):
        return self.ref.extract_frontend(features, ego)

    def predict_branch(self, anchors, poses, scene_w4s, ego, base_logits, z_2s, z_4s):
        anc_f, poses_f, sw_f, ego_f = anchors.float(), poses.float(), scene_w4s.float(), ego.float()
        base_f, z2, z4 = base_logits.float(), z_2s.float(), z_4s.float()
        if self.training and self.scene_noise > 0.0:
            sw_f = sw_f + torch.randn_like(sw_f) * self.scene_noise

        nat_logits, wm_logits, _, q_wm = self.ref.score_with_anchors(anc_f, poses_f, sw_f, ego_f)
        nw_l05, nw_l15, geo = anchor_manifold_features(poses_f, anc_f, nat_logits, wm_logits)
        kin = intrinsic_trajectory_kinematics(poses_f, ego_f)

        q_in, wm_in = q_wm, wm_logits
        z2_in, z4_in, base_in = z2, z4, base_f
        if self.training and self.mod_drop > 0.0:
            u = torch.rand(len(poses_f), 1, 1, device=poses_f.device)
            drop_wm = (u < self.mod_drop).float()
            drop_crz = ((u >= self.mod_drop) & (u < 2.0 * self.mod_drop)).float()
            q_in = q_wm * (1.0 - drop_wm)
            wm_in = wm_logits * (1.0 - drop_wm)
            z2_in = z2 * (1.0 - drop_crz)
            z4_in = z4 * (1.0 - drop_crz)
            base_in = base_f * (1.0 - drop_crz)

        h = self.fuse_in(torch.cat((q_in, z2_in, z4_in, wm_in, base_in, nw_l05, nw_l15, geo, kin), dim=-1))
        for layer in self.layers:
            h = layer(h)
        hn = self.norm(h)
        aux = self.aux_head(hn).squeeze(-1) if (self.training and self.aux_head is not None) else None
        return nat_logits, wm_logits + self.delta_head(hn), aux

    def forward(self, anchors, poses, scene_w4s, ego, base_logits, z_2s, z_4s):
        nat_logits, branch, aux_logits = self.predict_branch(anchors, poses, scene_w4s, ego, base_logits, z_2s, z_4s)
        if self.training:
            final = branch
        else:
            w = self.consensus_weight.to(branch.dtype)
            final = w * branch + (1.0 - w) * base_logits.float()
        scores = expected_pdms(final)
        chosen = scores.argmax(dim=1)
        out = {
            "subscore_logits": final,
            "branch_logits": branch,
            "native_logits": nat_logits,
            "selection_scores": scores,
            "selected_index": chosen,
            "trajectory": poses[torch.arange(len(poses), device=poses.device), chosen],
        }
        if aux_logits is not None:
            out["aux_logits"] = aux_logits
        return out


def build_frontier_scorer(config, *, load_w4s=False, with_aux=False):
    scorer = FrontierScorer(
        config,
        dim=config.scene_dim,
        consensus_weight=getattr(config, "frontier_consensus_weight", 0.65),
        with_aux=with_aux,
    )
    if load_w4s:
        if not config.teacher_checkpoint_path:
            raise ValueError("FrontierScorer initialization requires teacher_checkpoint_path (W4S_CKPT)")
        scorer.ref.load_w4s_reference(config.teacher_checkpoint_path)
    else:
        scorer.ref.freeze_static_modules()
    return scorer
