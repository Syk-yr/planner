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


def nav1_selection_scores(logits: Tensor) -> Tensor:
    """Compute the teacher's NAVSIM-v1 log utility for every candidate."""
    if logits.ndim != 3 or logits.shape[-1] != len(SUBSCORE_NAMES):
        raise ValueError("Expected subscore logits [B,K,6]")
    # DDC has zero ranking weight in v1 but is still trained by the subscore loss.
    nc, dac, _, ttc, progress, comfort = F.logsigmoid(logits.float()).unbind(dim=-1)
    weighted_terms = torch.stack(
        (ttc + math.log(5), progress + math.log(5), comfort + math.log(2)), dim=-1
    )
    return nc + dac + torch.logsumexp(weighted_terms, dim=-1)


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


class TrajectoryQualitySelector(nn.Module):
    """Score a set of physical ego-frame trajectories against four-view scene tokens."""

    def __init__(
        self, scene_dim: int = 256, ego_dim: int = 11, hidden_dim: int = 256, num_heads: int = 4,
        num_layers: int = 2, legacy: bool = False
    ):
        super().__init__()
        self.trajectory_encoder = nn.Sequential(
            nn.Linear(8 * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.scene_projection = (
            nn.Identity() if scene_dim == hidden_dim else nn.Linear(scene_dim, hidden_dim)
        )
        self.legacy = legacy
        def layer():
            return nn.TransformerDecoderLayer(
                d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
            )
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

    def predict_logits(self, candidates: Tensor, scene_tokens: Tensor, ego_status: Tensor) -> Tensor:
        if candidates.ndim != 4 or candidates.shape[-2:] != (8, 3) or candidates.shape[1] == 0:
            raise ValueError("Expected a non-empty set of candidate trajectories [B,K,8,3]")
        batch = candidates.shape[0]
        if scene_tokens.ndim != 3 or scene_tokens.shape[0] != batch or scene_tokens.shape[1] == 0:
            raise ValueError("Expected non-empty scene memory [B,L,C] for the candidate batch")
        if ego_status.shape != (batch, self.ego_projection.in_features):
            raise ValueError("Ego status must describe the same batch of scenes [B,E]")
        # Give the selector actual candidate geometry without a score gradient to the generator.
        queries = self.trajectory_encoder(candidates.detach().flatten(2))
        memory = self.scene_norm(self.scene_projection(scene_tokens))
        if self.legacy:
            context = self.scene_attention(queries, memory) + self.ego_projection(ego_status)[:, None]
            logits = self.subscore_head(context)
        else:
            context = queries
            for layer in self.scene_attention:
                context = layer(context, memory)
            context = context + self.ego_projection(ego_status)[:, None]
            logits = torch.cat([head(context) for head in self.subscore_heads.values()], dim=-1)
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite predicted trajectory subscores")
        return logits

    def loss_on_teacher_candidates(
        self, targets: Mapping[str, Tensor], scene_tokens: Tensor, ego_status: Tensor
    ) -> Tensor:
        """Distill the teacher's six subscores on the same cached trajectories."""
        logits = self.predict_logits(targets["teacher_trajectories"], scene_tokens, ego_status)
        return distillation_loss(logits, targets["teacher_subscore_logits"])

    def forward(self, candidates: Tensor, scene_tokens: Tensor, ego_status: Tensor) -> Dict[str, Tensor]:
        """Select among [B,K,8,3] ego-frame poses using [B,L,C] tokens and [B,E] status."""
        logits = self.predict_logits(candidates, scene_tokens, ego_status)
        scores = nav1_selection_scores(logits)
        chosen = scores.argmax(dim=1)
        return {
            "subscore_logits": logits,
            "selection_scores": scores,
            "selected_index": chosen,
            "trajectory": candidates[torch.arange(len(candidates), device=chosen.device), chosen],
        }
