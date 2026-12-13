"""Student trajectory scoring for the NAVSIM-v1 World4Scorer teacher."""

import math
from typing import Dict, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# Cache schema. World4Scorer returns a dictionary whose iteration order differs.
SUBSCORE_NAMES = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "time_to_collision_within_bound",
    "ego_progress",
    "comfort",
)


def nav1_log_terms(logits: Tensor):
    """Log safety gates and weighted log additive terms, in cache column order."""
    if logits.ndim != 3 or logits.shape[-1] != len(SUBSCORE_NAMES):
        raise ValueError("Expected subscore logits [B,K,6]")
    log_p = F.logsigmoid(logits.float())
    return log_p[..., :2], log_p[..., 3:] + log_p.new_tensor((math.log(5), math.log(5), math.log(2)))


def nav1_selection_scores(logits: Tensor) -> Tensor:
    """Compute the teacher's NAVSIM-v1 log utility for every candidate."""
    gates, additive = nav1_log_terms(logits)
    return gates[..., 0] + gates[..., 1] + torch.logsumexp(additive, dim=-1)


def distillation_loss(student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
    """Match six soft targets on exactly the same trajectories and candidate group."""
    if (
        student_logits.ndim != 3
        or student_logits.shape != teacher_logits.shape
        or student_logits.shape[-1] != len(SUBSCORE_NAMES)
        or student_logits.numel() == 0
    ):
        raise ValueError("Student and teacher logits must be paired [B,K,6]")
    if not torch.isfinite(student_logits).all() or not torch.isfinite(teacher_logits).all():
        raise ValueError("Non-finite student or teacher subscore logits")
    return F.binary_cross_entropy_with_logits(
        student_logits.float(), teacher_logits.detach().float().sigmoid(), reduction="none"
    ).sum(dim=-1).mean()


def ranking_kl_loss(student_logits: Tensor, teacher_logits: Tensor, temperature: float = 1.0) -> Tensor:
    """Temperature-scaled KL(teacher || student) within each final candidate group."""
    if (student_logits.ndim != 3 or student_logits.shape != teacher_logits.shape
            or student_logits.shape[-1] != len(SUBSCORE_NAMES) or student_logits.numel() == 0
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("Ranking needs paired candidate logits and a finite positive temperature")
    if not torch.isfinite(student_logits).all() or not torch.isfinite(teacher_logits).all():
        raise ValueError("Non-finite student or teacher subscore logits")
    with torch.autocast(student_logits.device.type, enabled=False):
        student = nav1_selection_scores(student_logits)
        teacher = nav1_selection_scores(teacher_logits.detach())
        log_q = F.log_softmax((student - student.amax(1, keepdim=True)) / temperature, dim=1)
        log_p = F.log_softmax((teacher - teacher.amax(1, keepdim=True)) / temperature, dim=1)
        return F.kl_div(log_q, log_p, reduction="batchmean", log_target=True) * temperature ** 2


class PrefixSceneAttention(nn.Module):
    """Each trajectory prefix queries the shared scene independently."""

    def __init__(self, dim, heads):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, query, memory):
        attended, _ = self.cross_attn(self.query_norm(query), memory, memory, need_weights=False)
        x = query + attended
        return x + self.ffn(self.ffn_norm(x))


class TrajectoryQualitySelector(nn.Module):
    """Score a set of physical ego-frame trajectories against four-view scene tokens."""

    def __init__(
        self, scene_dim: int = 256, ego_dim: int = 11, hidden_dim: int = 256, num_heads: int = 4,
        num_layers: int = 2, legacy: bool = False, causal_rollout: bool = False, with_future_readout: bool = False,
        with_latent_readout: bool = False, legacy_prefix: bool = False, pointwise: bool = False,
        check_finite: bool = False,
    ):
        super().__init__()
        self.check_finite = check_finite

        def encoder(steps):
            return nn.Sequential(nn.Linear(steps * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

        self.causal_rollout = causal_rollout
        self.independent_prefix = causal_rollout and not legacy_prefix
        self.pointwise = pointwise
        if pointwise and not self.independent_prefix:
            raise ValueError("Pointwise scoring requires two independent prefix/suffix stages")
        if causal_rollout:
            if legacy or num_layers != 2:
                raise ValueError("Causal rollout requires two non-legacy selector layers")
            self.prefix_encoder = encoder(4)
            self.suffix_encoder = encoder(4)
            self.stage1_norm = nn.LayerNorm(hidden_dim)
            self.stage2_norm = nn.LayerNorm(hidden_dim)
        else:
            self.trajectory_encoder = encoder(8)
        if with_future_readout:
            if not causal_rollout:
                raise ValueError("The +2s readout requires a prefix encoder")
            self.future_readout_2s = nn.Linear(hidden_dim, 384)
        if pointwise:
            self.q_null_1 = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            self.q_null_2 = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            self.cf_transform = nn.Linear(hidden_dim, hidden_dim, bias=False)
            nn.init.eye_(self.cf_transform.weight)
            self.score_norm = nn.LayerNorm(hidden_dim)
            if with_latent_readout:
                self.base_readout = nn.Linear(hidden_dim, 256)
                self.diff_readout = nn.Linear(hidden_dim, 256, bias=False)
        elif with_latent_readout:
            self.latent_readout = nn.Linear(hidden_dim, 256, bias=False)
        self.scene_projection = (
            nn.Identity() if scene_dim == hidden_dim else nn.Linear(scene_dim, hidden_dim)
        )
        self.legacy = legacy
        def layer():
            return nn.TransformerDecoderLayer(
                d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
            )
        if self.independent_prefix:
            first = PrefixSceneAttention(hidden_dim, num_heads)
            second = PrefixSceneAttention(hidden_dim, num_heads) if pointwise else layer()
            self.scene_attention = nn.ModuleList([first, second])
        else:
            self.scene_attention = layer() if legacy else nn.ModuleList(layer() for _ in range(num_layers))
        self.scene_norm = nn.Identity() if legacy else nn.LayerNorm(hidden_dim)
        self.ego_projection = nn.Linear(ego_dim, hidden_dim)
        if not legacy:
            self.subscore_heads = nn.ModuleDict({
                name: nn.Sequential(nn.Linear(hidden_dim, 4 * hidden_dim), nn.ReLU(), nn.Linear(4 * hidden_dim, 1))
                for name in SUBSCORE_NAMES
            })
            return
        self.subscore_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(SUBSCORE_NAMES)),
        )

    def _prefix_state(self, prefix, memory, ego_emb, include_null=False):
        query = self.prefix_encoder(prefix.flatten(2))
        if include_null:
            query = torch.cat((self.q_null_1.to(query).expand(len(query), -1, -1), query), dim=1)
        if self.independent_prefix:
            query = query + ego_emb
        return self.stage1_norm(self.scene_attention[0](query, memory))

    def _evaluate(self, candidates: Tensor, scene_tokens: Tensor, ego_status: Tensor):
        if candidates.ndim != 4 or candidates.shape[-2:] != (8, 3) or candidates.shape[1] == 0:
            raise ValueError("Expected a non-empty set of candidate trajectories [B,K,8,3]")
        batch = candidates.shape[0]
        if scene_tokens.ndim != 3 or scene_tokens.shape[0] != batch or scene_tokens.shape[1] == 0:
            raise ValueError("Expected non-empty scene memory [B,L,C] for the candidate batch")
        if ego_status.shape != (batch, self.ego_projection.in_features):
            raise ValueError("Ego status must describe the same batch of scenes [B,E]")
        # Give the selector actual candidate geometry without a score gradient to the generator.
        poses = candidates.detach()
        memory = self.scene_norm(self.scene_projection(scene_tokens))
        ego_emb = self.ego_projection(ego_status)[:, None]
        z_2s = z_4s = z_base = None
        if self.causal_rollout:
            z_2s = self._prefix_state(poses[:, :, :4], memory, ego_emb, include_null=self.pointwise)
            suffix = self.suffix_encoder(poses[:, :, 4:].flatten(2))
            if self.pointwise:
                suffix = torch.cat((self.q_null_2.to(suffix).expand(batch, -1, -1), suffix), dim=1)
            z_4s = self.stage2_norm(self.scene_attention[1](z_2s + suffix, memory))
            if self.pointwise:
                z_base, z_4s = z_4s[:, :1], z_4s[:, 1:]
                z_2s = z_2s[:, 1:]
                context = self.score_norm(z_base + self.cf_transform(z_4s - z_base))
            else:
                context = z_4s
        else:
            context = self.trajectory_encoder(poses.flatten(2))
            if self.legacy:
                context = self.scene_attention(context, memory)
            else:
                for layer in self.scene_attention:
                    context = layer(context, memory)
        if not self.independent_prefix:
            context = context + ego_emb
        if self.legacy:
            logits = self.subscore_head(context)
        else:
            logits = torch.cat([head(context) for head in self.subscore_heads.values()], dim=-1)
        if self.check_finite and not torch.isfinite(logits).all():
            raise ValueError("Non-finite predicted trajectory subscores")
        return logits, z_2s, z_4s, z_base

    def predict_logits(self, candidates: Tensor, scene_tokens: Tensor, ego_status: Tensor) -> Tensor:
        return self._evaluate(candidates, scene_tokens, ego_status)[0]

    def loss_on_gt_future(self, gt_poses, scene_tokens, ego_status, future_emb_2s, future_emb_valid):
        if not hasattr(self, "future_readout_2s"):
            raise ValueError("loss_on_gt_future requires with_future_readout=True")
        if scene_tokens.ndim != 3 or scene_tokens.shape[0] == 0 or scene_tokens.shape[1] == 0:
            raise ValueError("Expected non-empty scene memory [B,L,C] for the +2s readout")
        batch = len(scene_tokens)
        if (gt_poses.shape != (batch, 8, 3) or future_emb_2s.shape != (batch, 384) or
                future_emb_valid.shape != (batch,) or future_emb_valid.dtype != torch.bool):
            raise ValueError("Expected GT [B,8,3], future embedding [B,384] and boolean validity [B]")
        with torch.autocast(scene_tokens.device.type, enabled=False):
            target = future_emb_2s.detach().float().masked_fill(~future_emb_valid[:, None], 0.)
            if self.check_finite and not (torch.isfinite(gt_poses).all() and torch.isfinite(scene_tokens).all() and torch.isfinite(target).all()):
                raise ValueError("Non-finite GT trajectory, scene tokens or valid +2s target embedding")
            # The realized-future target trains the prefix branch and its readout only.
            with torch.no_grad():
                memory = self.scene_norm(self.scene_projection(scene_tokens.float()))
                ego_emb = self.ego_projection(ego_status.float())[:, None] if self.independent_prefix else None
            prefix = self._prefix_state(gt_poses.detach()[:, None, :4].float(), memory, ego_emb)
            pred = self.future_readout_2s(prefix[:, 0])
            denom = (pred.norm(dim=-1) * target.norm(dim=-1)).clamp_min(1e-8)
            error = 1. - (pred * target).sum(dim=-1) / denom
            return error.masked_fill(~future_emb_valid, 0.).sum() / future_emb_valid.sum().clamp_min(1)

    def loss_on_teacher_latents(self, z_4s, teacher_latent):
        """Mean candidate-wise cosine error for a single paired teacher/student group."""
        with torch.autocast(z_4s.device.type, enabled=False):
            pred = self.latent_readout(z_4s.float())
            if pred.shape != teacher_latent.shape or pred.ndim != 3:
                raise ValueError("Teacher latents must pair with student candidates [B,K,256]")
            target = teacher_latent.detach().float()
            denom = (pred.norm(dim=-1) * target.norm(dim=-1)).clamp_min(1e-8)
            return (1. - (pred * target).sum(dim=-1) / denom).mean()

    def loss_on_teacher_candidates(
        self, targets: Mapping[str, Tensor], scene_tokens: Tensor, ego_status: Tensor
    ) -> Tensor:
        """Distill the teacher's six subscores on the same cached trajectories."""
        logits = self.predict_logits(targets["teacher_trajectories"], scene_tokens, ego_status)
        return distillation_loss(logits, targets["teacher_subscore_logits"])

    @staticmethod
    def _select(candidates, logits):
        scores = nav1_selection_scores(logits)
        chosen = scores.argmax(dim=1)
        return {
            "subscore_logits": logits,
            "selection_scores": scores,
            "selected_index": chosen,
            "trajectory": candidates[torch.arange(len(candidates), device=chosen.device), chosen],
        }

    def forward_rollout(self, candidates: Tensor, scene_tokens: Tensor, ego_status: Tensor) -> Dict[str, Tensor]:
        if not self.causal_rollout:
            raise ValueError("forward_rollout requires the CRZR selector")
        logits, z_2s, z_4s, z_base = self._evaluate(candidates, scene_tokens, ego_status)
        result = dict(self._select(candidates, logits), z_2s=z_2s, z_4s=z_4s)
        if self.pointwise:
            result["z_base"] = z_base
        return result

    def forward(self, candidates: Tensor, scene_tokens: Tensor, ego_status: Tensor) -> Dict[str, Tensor]:
        if self.causal_rollout:
            return self.forward_rollout(candidates, scene_tokens, ego_status)
        return self._select(candidates, self.predict_logits(candidates, scene_tokens, ego_status))
