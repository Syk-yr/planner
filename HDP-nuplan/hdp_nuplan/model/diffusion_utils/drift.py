import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _flatten_sample(x: torch.Tensor) -> torch.Tensor:
    """
    Flatten [B, T, D] -> [B, T*D]
    """
    return x.reshape(x.shape[0], -1)


def _normalize_feature(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Batch-level feature normalization used before cdist.
    x: [B, C]
    """
    scale = x.detach().std(dim=0, keepdim=True).mean().clamp_min(eps)
    return x / scale


def compute_drift(
    gen: torch.Tensor,
    pos: torch.Tensor,
    temp: float = 0.05,
    chunk_size: Optional[int] = None,
    normalize_feature: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Mean-shift drifting field:
        V(x) = V_p^+(x) - V_q^-(x)

    Args:
        gen: generated samples, [B, T, D] or [B, C]
        pos: positive samples,  [B, T, D] or [B, C]
    Returns:
        drift field with same shape as gen
    """
    original_shape = gen.shape

    if gen.dim() > 2:
        gen_f = _flatten_sample(gen)   # [Bg, C]
        pos_f = _flatten_sample(pos)   # [Bp, C]
    else:
        gen_f = gen
        pos_f = pos

    if normalize_feature:
        gen_f = _normalize_feature(gen_f, eps=eps)
        pos_f = _normalize_feature(pos_f, eps=eps)

    # pairwise distances
    # d_pos: [Bg, Bp], d_neg: [Bg, Bg]
    d_pos = torch.cdist(gen_f, pos_f, p=2)
    d_neg = torch.cdist(gen_f, gen_f, p=2)

    k_pos = torch.exp(-d_pos / max(temp, eps))  # [Bg, Bp]
    k_neg = torch.exp(-d_neg / max(temp, eps))  # [Bg, Bg]

    # exclude self in negative term
    eye = torch.eye(k_neg.shape[0], device=k_neg.device, dtype=torch.bool)
    k_neg = k_neg.masked_fill(eye, 0.0)

    z_pos = k_pos.sum(dim=1, keepdim=True).clamp_min(eps)   # [Bg, 1]
    z_neg = k_neg.sum(dim=1, keepdim=True).clamp_min(eps)   # [Bg, 1]

    # weighted mean
    pos_mean = (k_pos @ pos_f) / z_pos                      # [Bg, C]
    neg_mean = (k_neg @ gen_f) / z_neg                      # [Bg, C]

    drift = (pos_mean - gen_f) - (neg_mean - gen_f)         # [Bg, C]
    drift = pos_mean - neg_mean

    return drift.reshape(original_shape)


def drifting_loss(
    gen: torch.Tensor,
    pos: torch.Tensor,
    temp: float = 0.05,
    drift_weight: float = 1.0,
) -> torch.Tensor:
    """
    L_drift = || gen - stopgrad(gen + V(gen)) ||^2
    """
    with torch.no_grad():
        v = compute_drift(gen, pos, temp=temp)
        target = (gen + v).detach()
    return drift_weight * F.mse_loss(gen, target)


class TrajectoryFeatureEncoder(nn.Module):
    """
    Optional feature-space encoder for drifting loss.
    Input : [B, T, 4]
    Output: [B, C]
    """
    def __init__(self, future_len: int, input_dim: int = 4, hidden_dim: int = 256, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(future_len * input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, traj: torch.Tensor) -> torch.Tensor:
        return self.net(traj.reshape(traj.shape[0], -1))


def drifting_loss_in_feature_space(
    gen_traj: torch.Tensor,
    pos_traj: torch.Tensor,
    feature_encoder: nn.Module,
    temp: float = 0.05,
    drift_weight: float = 1.0,
) -> torch.Tensor:
    """
    Use feature-space drifting instead of raw trajectory space.
    """
    gen_feat = feature_encoder(gen_traj)
    pos_feat = feature_encoder(pos_traj)

    with torch.no_grad():
        v = compute_drift(gen_feat, pos_feat, temp=temp)
        target = (gen_feat + v).detach()

    return drift_weight * F.mse_loss(gen_feat, target)