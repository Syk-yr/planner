"""Scientifically principled NAVSIM-v1 Frontier scorers (5 active channels, strict FP32).

Progressive architectures (all strictly drop w11_b, pdms_head, DDC, v6_context, FP16 round-trip,
64 dummy anchors, Shepard/RBF 1194-dim features, and asymmetric 2.1/2.8/1.5 weights):
  - pointwise      (R0): Minimal single-ViT pointwise cross-attention scorer (no CRZR prior).
  - crzr_res       (R1): Single-ViT residual scorer on OOF CRZR base_logits + intrinsic kinematics
                         + 2-layer permutation-equivariant cross-candidate/scene TransformerDecoder.
  - wm_shared_vit  (R2): Single-ViT scorer adapting CRZR scene_tokens into pretrained 4-layer W4S
                         ReferenceDecoder (no 2nd ViT, no 64 dummy anchors) + residual fusion.
  - wm_dual_vit    (R3): Clean dual-ViT scorer with frozen W4S vision + frozen hist_encoding +
                         pretrained 4-layer W4S ReferenceDecoder (100% FP32 train/deploy parity).
"""
import torch
from torch import nn
from torch.nn import functional as F

from .selector import PrefixSceneAttention, SUBSCORE_NAMES
from .teacher_adapter import ReferenceDecoder, ReferencePlanner, teacher_vision

# Official PDM cache is NC, DAC, DDC, TTC, EP, comfort. DDC has zero v1 utility.
PDM_COLUMNS = (0, 1, 3, 4, 5)
ACTIVE_SUBSCORE_NAMES = tuple(SUBSCORE_NAMES[i] for i in PDM_COLUMNS)
FRONTIER_ARCHS = ("pointwise", "crzr_res", "wm_shared_vit", "wm_dual_vit")


def conditional_pdm_bce(logits, labels):
    """Exact conditional chain-rule BCE: population minimizer satisfies expected_pdms == E[PDMS|x]."""
    nc, dac, _, _, _ = labels.unbind(-1)
    safe = nc * dac
    weights = torch.stack((torch.ones_like(nc), nc, safe, safe, safe), dim=-1)
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (weights * losses).sum(-1).mean()


def expected_pdms(logits):
    nc, dac, ttc, progress, comfort = logits.sigmoid().unbind(-1)
    return nc * dac * (5 * ttc + 5 * progress + 2 * comfort) / 12


def expected_pdms_regret(logits, pdms, temperature=0.04):
    """Differentiable listwise expected PDMS regret aligned with Top-1 NAVSIM-v1 selection."""
    utility = expected_pdms(logits)
    probs = F.softmax((utility - utility.amax(dim=1, keepdim=True)) / temperature, dim=1)
    truth = pdms.float().clamp(0.0, 1.0)
    return (truth.amax(dim=1) - (probs * truth).sum(dim=1)).mean()


def frontier_pdm_loss(logits, labels, pdms=None, *, regret_weight=0.0, regret_temperature=0.04):
    """Pure conditional chain-rule BCE plus optional listwise expected PDMS regret."""
    bce = conditional_pdm_bce(logits, labels)
    if regret_weight > 0.0 and pdms is not None:
        regret = expected_pdms_regret(logits, pdms, temperature=regret_temperature)
        return bce + regret_weight * regret, bce.detach(), regret.detach()
    return bce, bce.detach(), logits.new_zeros(())


def intrinsic_kinematics(poses: torch.Tensor, ego: torch.Tensor) -> torch.Tensor:
    """Strictly per-candidate physical kinematics [B, K, 92] (no group-level normalization)."""
    b, k, t, _ = poses.shape
    dt = 0.5
    xy = poses[..., :2]
    psi = poses[..., 2]
    c_psi, s_psi = psi.cos(), psi.sin()

    zero_xy = torch.zeros_like(xy[:, :, :1, :])
    xy_prev = torch.cat((zero_xy, xy[:, :, :-1, :]), dim=2)
    vel = (xy - xy_prev) / dt
    speed = vel.norm(dim=-1)

    v0 = ego[:, None, None, 3:5].expand(b, k, 1, 2)
    vel_prev = torch.cat((v0, vel[:, :, :-1, :]), dim=2)
    acc = (vel - vel_prev) / dt
    a_lon = acc[..., 0] * c_psi + acc[..., 1] * s_psi
    a_lat = -acc[..., 0] * s_psi + acc[..., 1] * c_psi

    psi_prev = torch.cat((torch.zeros_like(psi[:, :, :1]), psi[:, :, :-1]), dim=2)
    dpsi = torch.atan2(torch.sin(psi - psi_prev), torch.cos(psi - psi_prev))
    yaw_rate = dpsi / dt
    curv = (dpsi / (speed * dt).clamp_min(0.25)).clamp(-1.0, 1.0)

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
        curv,
    ), dim=-1)  # [B, K, 8, 11]

    glob = torch.stack((
        (speed * dt).sum(dim=-1) / 40.0,
        speed.amax(dim=-1) / 15.0,
        a_lat.abs().amax(dim=-1) / 5.0,
        yaw_rate.abs().amax(dim=-1),
    ), dim=-1)  # [B, K, 4]
    return torch.cat((step.flatten(2), glob), dim=-1)


def _format_output(poses, logits):
    scores = expected_pdms(logits)
    chosen = scores.argmax(dim=1)
    return {
        "subscore_logits": logits,
        "selection_scores": scores,
        "selected_index": chosen,
        "trajectory": poses[torch.arange(len(poses), device=poses.device), chosen],
    }


class FrontierScorer(nn.Module):
    """R0: Minimal pointwise scorer without CRZR prior or candidate self-attention."""

    def __init__(self, dim=256, ego_dim=11):
        super().__init__()
        self.pose = nn.Sequential(nn.Linear(8 * 3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.ego = nn.Linear(ego_dim, dim)
        self.scene_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(PrefixSceneAttention(dim, 4) for _ in range(2))
        self.norm = nn.LayerNorm(dim)
        self.pdm_head = nn.Linear(dim, len(PDM_COLUMNS))

    def predict_logits(self, poses, scene, ego, base_logits=None, scene_w4s=None):
        query = self.pose(poses.flatten(2)) + self.ego(ego)[:, None]
        memory = self.scene_norm(scene)
        for layer in self.layers:
            query = layer(query, memory)
        return self.pdm_head(self.norm(query))

    def forward(self, poses, scene, ego, base_logits=None, scene_w4s=None):
        return _format_output(poses, self.predict_logits(poses, scene, ego))


class CRZRResidualScorer(nn.Module):
    """R1: Single-ViT permutation-equivariant residual scorer on OOF CRZR base_logits."""

    def __init__(self, dim=256, ego_dim=11, dropout=0.20, scene_noise=0.05, prior_dropout=0.10):
        super().__init__()
        self.scene_noise = scene_noise
        self.prior_dropout = prior_dropout
        in_dim = 8 * 11 + 4 + len(PDM_COLUMNS)
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ego = nn.Linear(ego_dim, dim)
        self.scene_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=dim, nhead=4, dim_feedforward=dim * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(dim)
        self.delta_head = nn.Linear(dim, len(PDM_COLUMNS))
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def predict_logits(self, poses, scene, ego, base_logits=None, scene_w4s=None):
        if base_logits is None:
            raise ValueError("CRZRResidualScorer requires 5-channel base_logits")
        poses_f, scene_f, ego_f, base_f = poses.float(), scene.float(), ego.float(), base_logits.float()
        if self.training and self.scene_noise > 0.0:
            scene_f = scene_f + torch.randn_like(scene_f) * self.scene_noise
        base_in = base_f
        if self.training and self.prior_dropout > 0.0:
            keep = (torch.rand(len(poses_f), 1, 1, device=poses_f.device) >= self.prior_dropout).float()
            base_in = base_f * keep
        kin = intrinsic_kinematics(poses_f, ego_f)
        h = self.in_proj(torch.cat((kin, base_in), dim=-1)) + self.ego(ego_f)[:, None]
        mem = self.scene_norm(scene_f)
        for layer in self.layers:
            h = layer(h, mem)
        return base_f + self.delta_head(self.norm(h))

    def forward(self, poses, scene, ego, base_logits=None, scene_w4s=None):
        return _format_output(poses, self.predict_logits(poses, scene, ego, base_logits=base_logits))


class _ActiveW4SScorer(nn.Module):
    """Pretrained 4-layer W4S world-model scorer restricted to the 5 active NAVSIM-v1 channels.

    No 64 dummy anchors, no Shepard mask, no DDC channel, and frozen hist_encoding/vision.
    """

    def __init__(self, config, *, with_vision=False):
        super().__init__()
        self.with_vision = with_vision
        self.hist_encoding = nn.Linear(11, 256)
        if with_vision:
            self.vision = teacher_vision(config)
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
        params = {}
        for k, v in state.items():
            if k.startswith(("hist_encoding.", "pos_embed.", "future_predictor.predictor.", "future_predictor.out_norm.")):
                params[k] = v
            elif k.startswith("scorer.pred_score."):
                head = k.split(".")[2]
                if head in ACTIVE_SUBSCORE_NAMES:
                    params[k] = v
        if self.with_vision:
            params.update({"vision." + k: v for k, v in self.vision.reference_keys(state).items()})
        self.load_state_dict(params, strict=True)
        # Keep hist_encoding (and vision when present) strictly frozen for FP32 train/deploy parity.
        self.hist_encoding.requires_grad_(False)
        if self.with_vision:
            self.vision.requires_grad_(False)

    def freeze_static_modules(self):
        self.hist_encoding.requires_grad_(False)
        self.hist_encoding.eval()
        if self.with_vision:
            self.vision.requires_grad_(False)
            self.vision.eval()

    def train(self, mode=True):
        super().train(mode)
        self.hist_encoding.eval()
        if self.with_vision:
            self.vision.eval()
        return self

    def score_candidates(self, poses, scene, ego):
        ego_emb = self.hist_encoding(ego)[:, None, :]
        q = self.pos_embed(poses.flatten(2))
        q = self.future_predictor.out_norm(self.future_predictor.predictor(q, scene))
        feat = q + ego_emb
        logits = torch.cat([self.scorer.pred_score[name](feat) for name in ACTIVE_SUBSCORE_NAMES], dim=-1)
        return logits, q


class WorldModelFrontierScorer(nn.Module):
    """R2 (wm_shared_vit, 1 ViT) and R3 (wm_dual_vit, 2 ViT) clean world-model Frontier scorer."""

    def __init__(self, config, *, dual_vit=False, dim=256, dropout=0.20, scene_noise=0.05, mod_drop=0.15):
        super().__init__()
        self.dual_vit = dual_vit
        self.scene_noise = scene_noise
        self.mod_drop = mod_drop
        self.ref = _ActiveW4SScorer(config, with_vision=dual_vit)
        if not dual_vit:
            # Identity-initialized residual adapter aligns CRZR scene_tokens to W4S world-model space.
            self.scene_adapter = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )
            nn.init.zeros_(self.scene_adapter[-1].weight)
            nn.init.zeros_(self.scene_adapter[-1].bias)
        in_dim = dim + 2 * len(PDM_COLUMNS) + (8 * 11 + 4)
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
        # Per-channel learnable logit blend between world-model and CRZR prior (init 0.5 / 0.5).
        self.mix_logit = nn.Parameter(torch.zeros(len(PDM_COLUMNS)))

    @torch.no_grad()
    def encode_w4s_scene(self, features):
        if not self.dual_vit:
            return None
        return self.ref.vision(features["image"]).float()

    def predict_logits(self, poses, scene, ego, base_logits=None, scene_w4s=None):
        if base_logits is None:
            raise ValueError("WorldModelFrontierScorer requires 5-channel base_logits")
        poses_f, ego_f, base_f = poses.float(), ego.float(), base_logits.float()
        if self.dual_vit:
            if scene_w4s is None:
                raise ValueError("wm_dual_vit requires w4s_scene_tokens")
            sw = scene_w4s.float()
        else:
            sc = scene.float()
            sw = sc + self.scene_adapter(sc)
        if self.training and self.scene_noise > 0.0:
            sw = sw + torch.randn_like(sw) * self.scene_noise

        wm_logits, q_wm = self.ref.score_candidates(poses_f, sw, ego_f)
        kin = intrinsic_kinematics(poses_f, ego_f)

        q_in, wm_in, base_in = q_wm, wm_logits, base_f
        if self.training and self.mod_drop > 0.0:
            u = torch.rand(len(poses_f), 1, 1, device=poses_f.device)
            drop_wm = (u < self.mod_drop).float()
            drop_base = ((u >= self.mod_drop) & (u < 2.0 * self.mod_drop)).float()
            q_in = q_wm * (1.0 - drop_wm)
            wm_in = wm_logits * (1.0 - drop_wm)
            base_in = base_f * (1.0 - drop_base)

        h = self.fuse_in(torch.cat((q_in, wm_in, base_in, kin), dim=-1))
        for layer in self.layers:
            h = layer(h)
        alpha = self.mix_logit.sigmoid()[None, None, :]
        return alpha * wm_logits + (1.0 - alpha) * base_f + self.delta_head(self.norm(h))

    def forward(self, poses, scene, ego, base_logits=None, scene_w4s=None):
        return _format_output(
            poses, self.predict_logits(poses, scene, ego, base_logits=base_logits, scene_w4s=scene_w4s),
        )


def build_frontier_scorer(config, ego_dim=11, *, load_w4s=False):
    arch = getattr(config, "frontier_arch", "crzr_res")
    if arch == "pointwise":
        return FrontierScorer(config.scene_dim, ego_dim)
    if arch == "crzr_res":
        return CRZRResidualScorer(config.scene_dim, ego_dim)
    if arch in ("wm_shared_vit", "wm_dual_vit"):
        scorer = WorldModelFrontierScorer(config, dual_vit=(arch == "wm_dual_vit"), dim=config.scene_dim)
        if load_w4s:
            if not config.teacher_checkpoint_path:
                raise ValueError(f"{arch} initialization requires teacher_checkpoint_path (W4S_CKPT)")
            scorer.ref.load_w4s_reference(config.teacher_checkpoint_path)
        else:
            scorer.ref.freeze_static_modules()
        return scorer
    raise ValueError(f"Unsupported frontier_arch={arch!r}; expected one of {FRONTIER_ARCHS}")
