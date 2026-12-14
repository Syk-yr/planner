"""Pointwise NAVSIM-v1 scoring from the frozen CRZR scene, ego state and candidate."""
import torch
from torch import nn
from torch.nn import functional as F

from .selector import PrefixSceneAttention


# Official PDM cache is NC, DAC, DDC, TTC, EP, comfort. DDC has no v1 utility.
PDM_COLUMNS = (0, 1, 3, 4, 5)


def conditional_pdm_bce(logits, labels):
    """Each population minimizer is E[w*y|x]/E[w|x] when the denominator is positive."""
    nc, dac, _, _, _ = labels.unbind(-1)
    safe = nc * dac
    weights = torch.stack((torch.ones_like(nc), nc, safe, safe, safe), dim=-1)
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (weights * losses).sum(-1).mean()


def expected_pdms(logits):
    nc, dac, ttc, progress, comfort = logits.sigmoid().unbind(-1)
    return nc * dac * (5 * ttc + 5 * progress + 2 * comfort) / 12


class FrontierScorer(nn.Module):
    """Each trajectory queries the same scene memory, without candidate self-attention."""

    def __init__(self, dim=256, ego_dim=11):
        super().__init__()
        self.pose = nn.Sequential(nn.Linear(8 * 3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.ego = nn.Linear(ego_dim, dim)
        self.scene_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(PrefixSceneAttention(dim, 4) for _ in range(2))
        self.norm = nn.LayerNorm(dim)
        self.pdm_head = nn.Linear(dim, len(PDM_COLUMNS))

    def predict_logits(self, poses, scene, ego):
        query = self.pose(poses.flatten(2)) + self.ego(ego)[:, None]
        memory = self.scene_norm(scene)
        for layer in self.layers:
            query = layer(query, memory)
        return self.pdm_head(self.norm(query))

    def forward(self, poses, scene, ego):
        logits = self.predict_logits(poses, scene, ego)
        scores = expected_pdms(logits)
        chosen = scores.argmax(dim=1)
        return {
            "subscore_logits": logits,
            "selection_scores": scores,
            "selected_index": chosen,
            "trajectory": poses[torch.arange(len(poses), device=poses.device), chosen],
        }
