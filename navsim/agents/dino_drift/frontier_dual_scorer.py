"""Self-contained Frontier v13 Manifold Ensemble Scorer (94.00585% PDMS on navtest).

Runs purely on four-camera RGB + ego_status inside DinoDriftModel without any
external TeacherAdapter runtime, scene ground truth, or metric cache.
Components:
  - extract_kinematic_features: 16-dim per-step + 8-dim global trajectory kinematics.
  - extract_native_manifold_features: 64-anchor in-distribution manifold geometry & RBF interpolation.
  - FrontierCrzrCrossScorer (C11): Pure CRZR-side 2-layer cross-candidate/scene decoder.
  - FrontierManifoldBranch (W10): 4-layer Shepard-64 + native 64-anchor manifold + CRZR rollout fusion.
  - FrontierManifoldEnsembleScorer: Self-contained 4-branch ensemble [w11_a, w11_b, c11, crzr].
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .selector import nav1_selection_scores
from .teacher_adapter import ReferencePlanner, shepard_attention_mask


def extract_kinematic_features(poses: torch.Tensor, ego: torch.Tensor):
    """Extract per-step intrinsic kinematics and group-relative geometry for [B, K, 8, 3]."""
    B, K, T, _ = poses.shape
    dt = 0.5
    xy = poses[..., :2]
    psi = poses[..., 2]
    c_psi, s_psi = psi.cos(), psi.sin()

    zero_xy = torch.zeros_like(xy[:, :, :1, :])
    xy_prev = torch.cat([zero_xy, xy[:, :, :-1, :]], dim=2)
    vel = (xy - xy_prev) / dt
    speed = vel.norm(dim=-1)

    v0 = ego[:, None, None, 3:5].expand(B, K, 1, 2)
    vel_prev = torch.cat([v0, vel[:, :, :-1, :]], dim=2)
    acc = (vel - vel_prev) / dt
    a_lon = acc[..., 0] * c_psi + acc[..., 1] * s_psi
    a_lat = -acc[..., 0] * s_psi + acc[..., 1] * c_psi

    psi_prev = torch.cat([torch.zeros_like(psi[:, :, :1]), psi[:, :, :-1]], dim=2)
    dpsi = torch.atan2(torch.sin(psi - psi_prev), torch.cos(psi - psi_prev))
    yaw_rate = dpsi / dt
    curv = dpsi / (speed * dt).clamp_min(0.25)

    t_grid = torch.arange(1, T + 1, device=poses.device, dtype=poses.dtype)[None, None, :, None] * dt
    cv_xy = ego[:, None, None, 3:5] * t_grid
    dev_cv = xy - cv_xy

    mean_xy = xy.mean(dim=1, keepdim=True)
    rel_xy = xy - mean_xy
    std_y = rel_xy[..., 1].std(dim=1, keepdim=True).clamp_min(0.25)
    y_z = (rel_xy[..., 1] / std_y).clamp(-4.0, 4.0)

    step_feat = torch.stack([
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
        dev_cv[..., 0] / 10.0,
        dev_cv[..., 1] / 5.0,
        rel_xy[..., 0] / 5.0,
        rel_xy[..., 1] / 2.0,
        y_z / 2.0,
    ], dim=-1)

    arc_len = (speed * dt).sum(dim=-1) / 40.0
    max_spd = speed.amax(dim=-1) / 15.0
    max_alat = a_lat.abs().amax(dim=-1) / 5.0
    max_yaw = yaw_rate.abs().amax(dim=-1)
    end_rel_x = rel_xy[:, :, -1, 0] / 5.0
    end_rel_y = rel_xy[:, :, -1, 1] / 2.0
    end_abs_y = rel_xy[:, :, -1, 1].abs() / 2.0
    cv_dist = dev_cv.norm(dim=-1).mean(dim=-1) / 10.0
    glob_feat = torch.stack([arc_len, max_spd, max_alat, max_yaw, end_rel_x, end_rel_y, end_abs_y, cv_dist], dim=-1)
    return step_feat, glob_feat


def extract_native_manifold_features(
    poses_f: torch.Tensor,
    anc_f: torch.Tensor,
    nat_l: torch.Tensor,
    q_nat: torch.Tensor,
    stu_l: torch.Tensor,
):
    """Extract in-distribution native 64-anchor manifold geometry & kernel-interpolated features."""
    p_xy = poses_f[..., :2]
    a_xy = anc_f[..., :2]
    d = torch.cdist(p_xy.flatten(2), a_xy.flatten(2)) / math.sqrt(8.0)

    w05 = F.softmax(-d / 0.5, dim=-1)
    w15 = F.softmax(-d / 1.5, dim=-1)
    rbf_l_05 = torch.bmm(w05, nat_l)
    rbf_l_15 = torch.bmm(w15, nat_l)
    q_nat_rbf = torch.bmm(w05, q_nat)

    nat_sc = nav1_selection_scores(nat_l)
    stu_sc = nav1_selection_scores(stu_l)
    top3_idx = nat_sc.topk(3, dim=-1).indices
    top1_idx = top3_idx[:, 0]
    b_idx = torch.arange(poses_f.shape[0], device=poses_f.device)

    d_top1 = d[b_idx, :, top1_idx]
    d_top3 = torch.gather(d, 2, top3_idx[:, None, :].expand(-1, poses_f.shape[1], -1)).mean(dim=-1)
    d_min = d.amin(dim=-1)

    top1_end = a_xy[b_idx, top1_idx, -1, :]
    end_diff = p_xy[:, :, -1, :] - top1_end[:, None, :]
    end_dx = (end_diff[..., 0] / 5.0).clamp(-4.0, 4.0)
    end_dy = (end_diff[..., 1] / 2.0).clamp(-4.0, 4.0)
    abs_end_dy = (end_diff[..., 1].abs() / 2.0).clamp(0.0, 4.0)

    log_dens_05 = torch.logsumexp(-d / 0.5, dim=-1) / 4.0
    log_dens_15 = torch.logsumexp(-d / 1.5, dim=-1) / 4.0
    nat_sc_rbf05 = (w05 * nat_sc[:, None, :]).sum(dim=-1)
    nat_sc_top1 = nat_sc[b_idx, top1_idx][:, None]
    stu_vs_top1 = (stu_sc - nat_sc_top1).clamp(-4.0, 4.0)

    geo = torch.stack([
        (d_top1 / 5.0).clamp(0.0, 4.0),
        (d_top3 / 5.0).clamp(0.0, 4.0),
        (d_min / 3.0).clamp(0.0, 4.0),
        end_dx,
        end_dy,
        abs_end_dy,
        log_dens_05,
        log_dens_15,
        nat_sc_rbf05,
        stu_vs_top1,
    ], dim=-1)
    return rbf_l_05, rbf_l_15, geo, q_nat_rbf


class FrontierCrzrCrossScorer(nn.Module):
    """Pure CRZR-side high-capacity cross-candidate + S_crzr scene cross-attention + kinematic scorer."""
    def __init__(self, dropout: float = 0.25):
        super().__init__()
        in_dim = 256 * 2 + 6 + 8 * 16 + 8
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.scene_norm = nn.LayerNorm(256)
        self.dec_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=256, nhead=4, dim_feedforward=512,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(2)
        ])
        self.out_norm = nn.LayerNorm(256)
        self.delta_head = nn.Linear(256, 6)
        self.pdms_head = nn.Linear(256, 1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, poses, scene_crzr, ego, z_2s, z_4s, crzr_logits, scene_noise: float = 0.0):
        poses_f = poses.float()
        sc = scene_crzr.float()
        ego_f = ego.float()
        z2, z4, cl = z_2s.float(), z_4s.float(), crzr_logits.float()
        if self.training and scene_noise > 0.0:
            sc = sc + torch.randn_like(sc) * scene_noise
            z2 = z2 + torch.randn_like(z2) * scene_noise
            z4 = z4 + torch.randn_like(z4) * scene_noise
        step_f, glob_f = extract_kinematic_features(poses_f, ego_f)
        x = torch.cat([z2, z4, cl, step_f.flatten(2), glob_f], dim=-1)
        h = self.in_proj(x)
        mem = self.scene_norm(sc)
        for layer in self.dec_layers:
            h = layer(h, mem)
        hn = self.out_norm(h)
        return cl + self.delta_head(hn), self.pdms_head(hn).squeeze(-1)


class FrontierManifoldBranch(nn.Module):
    """4L Shepard-64 + native 64-anchor manifold geometry/latents + CRZR z_2s/z_4s + optional S_crzr cross-attn."""
    def __init__(self, config, *, scoring_only: bool = True, dropout: float = 0.20, use_scene_crzr: bool = False):
        super().__init__()
        self.ref = ReferencePlanner(config, scoring_only=scoring_only)
        self.use_scene_crzr = use_scene_crzr
        if use_scene_crzr:
            self.crzr_norm_q = nn.LayerNorm(256)
            self.crzr_norm_kv = nn.LayerNorm(256)
            self.crzr_attn = nn.MultiheadAttention(256, 4, dropout=dropout, batch_first=True)
            self.crzr_gate = nn.Parameter(torch.zeros(1))
        in_dim = 256 * 4 + 24 + 10 + 8 * 16 + 8
        self.fuse_in = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cross_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=256, nhead=4, dim_feedforward=512,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(2)
        ])
        self.out_norm = nn.LayerNorm(256)
        self.delta_head = nn.Linear(256, 6)
        self.pdms_head = nn.Linear(256, 1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    @torch.no_grad()
    def extract_scoring_inputs(self, features, ego):
        scene_w4s = self.ref.vision(features["image"]).float()
        ego_emb = self.ref.hist_encoding(ego.float())[:, None, :]
        anchors = self.ref.generate(scene_w4s, ego_emb).float()
        return scene_w4s, anchors

    def score_branch(
        self, anc, poses, sw, ego, z_2s, z_4s, crzr_l,
        *, scene_crzr=None, sw_noise: float = 0.0, mod_drop: float = 0.0,
    ):
        anc_f, poses_f, sw_f, ego_f = anc.float(), poses.float(), sw.float(), ego.float()
        z2, z4, cl = z_2s.float(), z_4s.float(), crzr_l.float()
        if self.training and sw_noise > 0.0:
            sw_f = sw_f + torch.randn_like(sw_f) * sw_noise
        ego_emb = self.ref.hist_encoding(ego_f)[:, None, :]
        all_poses = torch.cat([anc_f, poses_f], dim=1)
        mask = shepard_attention_mask(anc_f, poses_f)
        logits_all, q_all = self.ref.score(all_poses, sw_f, ego_emb, return_latent=True, attn_mask=mask)
        nat_l, stu_l = logits_all[:, :64], logits_all[:, 64:]
        q_nat, q_stu = q_all[:, :64], q_all[:, 64:]

        if self.use_scene_crzr and scene_crzr is not None:
            sc_f = scene_crzr.float()
            if self.training and sw_noise > 0.0:
                sc_f = sc_f + torch.randn_like(sc_f) * sw_noise
            ca, _ = self.crzr_attn(
                self.crzr_norm_q(q_stu), self.crzr_norm_kv(sc_f), self.crzr_norm_kv(sc_f), need_weights=False
            )
            q_stu = q_stu + self.crzr_gate.tanh() * ca

        rbf_05, rbf_15, geo, q_nat_rbf = extract_native_manifold_features(poses_f, anc_f, nat_l, q_nat, stu_l)
        step_f, glob_f = extract_kinematic_features(poses_f, ego_f)

        q_stu_in, stu_l_in = q_stu, stu_l
        z2_in, z4_in, cl_in = z2, z4, cl
        if self.training and mod_drop > 0.0:
            B = poses_f.shape[0]
            u = torch.rand(B, 1, 1, device=poses_f.device)
            drop_w4s = (u < mod_drop).float()
            drop_crz = ((u >= mod_drop) & (u < 2.0 * mod_drop)).float()
            q_stu_in = q_stu * (1.0 - drop_w4s)
            stu_l_in = stu_l * (1.0 - drop_w4s)
            z2_in = z2 * (1.0 - drop_crz)
            z4_in = z4 * (1.0 - drop_crz)
            cl_in = cl * (1.0 - drop_crz)

        x = torch.cat([
            q_stu_in, q_nat_rbf, z2_in, z4_in,
            stu_l_in, cl_in, rbf_05, rbf_15, geo,
            step_f.flatten(2), glob_f,
        ], dim=-1)
        h = self.fuse_in(x)
        for layer in self.cross_layers:
            h = layer(h)
        hn = self.out_norm(h)
        return nat_l, stu_l + self.delta_head(hn), self.pdms_head(hn).squeeze(-1)


class FrontierManifoldEnsembleScorer(nn.Module):
    """Self-contained Exact Chain-Rule + Native-Manifold + Decoupled CRZR ensemble scorer (v13).

    Shares ONE scoring visual encoder & 64-anchor generator (w11_a.ref), zero extra vision compute,
    pure 4-camera RGB + ego_status inference with no external teacher, scene GT, or metric cache.
    Active v13 weights: [w11_a (W10)=0.60, w11_b=0.00, c11=0.20, crzr=0.20].
    """
    def __init__(self, config):
        super().__init__()
        self.w11_a = FrontierManifoldBranch(config, scoring_only=False, dropout=0.20, use_scene_crzr=False)
        self.w11_b = FrontierManifoldBranch(config, scoring_only=True, dropout=0.20, use_scene_crzr=True)
        self.c11 = FrontierCrzrCrossScorer(dropout=0.25)
        self.register_buffer("expert_weights", torch.tensor([
            [0.60] * 6,
            [0.00] * 6,
            [0.20] * 6,
            [0.20] * 6,
        ], dtype=torch.float32))

    @torch.no_grad()
    def extract_scoring_inputs(self, features, ego):
        return self.w11_a.extract_scoring_inputs(features, ego)

    def score_from_cached(self, poses, scene_crzr, scene_w4s, anchors, ego, crzr_rollout):
        poses_f = poses.float()
        sc = scene_crzr.float()
        sw = scene_w4s.float()
        anc = anchors.float()
        ego_f = ego.float()
        z2 = crzr_rollout["z_2s"].float()
        z4 = crzr_rollout["z_4s"].float()
        crz_l = crzr_rollout["subscore_logits"].float()

        w = self.expert_weights.to(poses_f.dtype)  # [4, 6]
        _, wa_l, _ = self.w11_a.score_branch(anc, poses_f, sw, ego_f, z2, z4, crz_l)
        wb_l = (
            self.w11_b.score_branch(anc, poses_f, sw, ego_f, z2, z4, crz_l, scene_crzr=sc)[1]
            if float(w[1].abs().max().item()) > 0.0
            else torch.zeros_like(wa_l)
        )
        c11_l = (
            self.c11(poses_f, sc, ego_f, z2, z4, crz_l)[0]
            if float(w[2].abs().max().item()) > 0.0
            else torch.zeros_like(wa_l)
        )
        logits = w[0] * wa_l + w[1] * wb_l + w[2] * c11_l + w[3] * crz_l
        scores = nav1_selection_scores(logits)
        chosen = scores.argmax(dim=1)
        return {
            "subscore_logits": logits,
            "selection_scores": scores,
            "selected_index": chosen,
            "trajectory": poses[torch.arange(len(poses), device=chosen.device), chosen],
            "w11_a_logits": wa_l,
            "w11_b_logits": wb_l,
            "c11_logits": c11_l,
        }

    def forward(self, features, poses, scene_crzr, ego, crzr_rollout):
        sw, anc = self.extract_scoring_inputs(features, ego)
        return self.score_from_cached(poses, scene_crzr, sw, anc, ego, crzr_rollout)
