import math
from typing import Optional, Dict, Tuple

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
    scale = x.detach().std(dim=0, keepdim=True, unbiased=False).mean().clamp_min(eps)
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
        # A shared coordinate scale is essential: normalizing generated and
        # positive sets independently changes their relative geometry.
        # unbiased=False avoids NaN for a single-sample input.
        scale = torch.cat([gen_f.detach(), pos_f.detach()], dim=0).std(
            dim=0, unbiased=False).mean().clamp_min(eps)
        gen_f = gen_f / scale
        pos_f = pos_f / scale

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
  
    drift = pos_mean - neg_mean # [Bg, C]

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


# ----------------------------------------------------------------------
# Official full drifting loss (ported from official drifting control code)
# gen: [B, C_g, S], fixed_pos: [B, C_p, S]
# ----------------------------------------------------------------------
def _official_cdist(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Pairwise L2 distance: [B, N, D] x [B, M, D] -> [B, N, M]
    Dot-product formulation to match the official implementation.
    """
    xydot = torch.einsum("bnd,bmd->bnm", x, y)
    xnorms = torch.einsum("bnd,bnd->bn", x, x)
    ynorms = torch.einsum("bmd,bmd->bm", y, y)
    sq_dist = xnorms[:, :, None] + ynorms[:, None, :] - 2 * xydot
    return torch.sqrt(torch.clamp(sq_dist, min=eps))


def official_drift_target(
    gen: torch.Tensor,
    fixed_pos: torch.Tensor,
    fixed_neg: Optional[torch.Tensor] = None,
    weight_gen: Optional[torch.Tensor] = None,
    weight_pos: Optional[torch.Tensor] = None,
    weight_neg: Optional[torch.Tensor] = None,
    R_list: Tuple[float, ...] = (0.02, 0.05, 0.2),
    *, affinity_features: Optional[torch.Tensor] = None,
    drift_step_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Build the frozen official-style drifting target.

    Args:
        gen:        [B, C_g, S]
        fixed_pos:  [B, C_p, S]
        fixed_neg:  [B, C_n, S] or None
        weight_*:   [B, C_*] or None
        R_list:     multiple temperatures
        affinity_features: optional [B, C_g+C_n+C_p, K] kernel coordinates,
            in generated, fixed negative, fixed positive order. The target and
            regression scale always use the original gen coordinates.

    Returns:
        target:       [B, C_g, S], in the same unscaled space as gen
        scale_inputs: scalar tensor used by the official normalized loss
        info: dict of scalar tensors, including scale and per-temperature force norms
    """
    assert gen.dim() == 3, f"gen must be [B, C_g, S], got {tuple(gen.shape)}"
    assert fixed_pos.dim() == 3, f"fixed_pos must be [B, C_p, S], got {tuple(fixed_pos.shape)}"

    B, C_g, S = gen.shape
    _, C_p, S_pos = fixed_pos.shape
    assert S == S_pos, f"gen and fixed_pos must share the same last dim, got {S} vs {S_pos}"

    if fixed_neg is None:
        fixed_neg = gen.new_zeros(B, 0, S)
    _, C_n, S_neg = fixed_neg.shape
    assert S == S_neg, f"gen and fixed_neg must share the same last dim, got {S} vs {S_neg}"

    if weight_gen is None:
        weight_gen = gen.new_ones(B, C_g)
    if weight_pos is None:
        weight_pos = gen.new_ones(B, C_p)
    if weight_neg is None:
        weight_neg = gen.new_ones(B, C_n)

    if not R_list or any(float(r) <= 0 or not math.isfinite(float(r)) for r in R_list):
        raise ValueError("R_list must contain finite positive temperatures")
    if fixed_pos.shape[1] < 1:
        raise ValueError("At least one GT positive is required")
    if weight_pos is not None and (weight_pos.shape != (B, C_p)):
        raise ValueError(f"weight_pos must be [{B},{C_p}]")
    if weight_gen is not None and weight_gen.shape != (B, C_g):
        raise ValueError(f"weight_gen must be [{B},{C_g}]")
    if weight_neg is not None and weight_neg.shape != (B, C_n):
        raise ValueError(f"weight_neg must be [{B},{C_n}]")
    gen = gen.float()
    fixed_pos = fixed_pos.float()
    fixed_neg = fixed_neg.float()
    weight_gen = weight_gen.float()
    weight_pos = weight_pos.float()
    weight_neg = weight_neg.float()

    if not torch.isfinite(gen).all() or not torch.isfinite(fixed_pos).all() or not torch.isfinite(fixed_neg).all():
        raise ValueError("Drifting input must be finite; mask invalid refined poses before calling")
    if not torch.isfinite(weight_pos).all() or not torch.isfinite(weight_gen).all() or not torch.isfinite(weight_neg).all():
        raise ValueError("Drifting weights must be finite")
    if bool((weight_pos < 0).any() or (weight_gen < 0).any() or (weight_neg < 0).any()):
        raise ValueError("Drifting weights must be non-negative")
    if not bool((weight_pos.sum(dim=1) > 0).all()):
        raise ValueError("Each scene requires positive mass (GT is always valid)")

    old_gen = gen.detach()
    targets = torch.cat([old_gen, fixed_neg, fixed_pos], dim=1)         # [B, C_g+C_n+C_p, S]
    targets_w = torch.cat([weight_gen, weight_neg, weight_pos], dim=1)  # [B, C_g+C_n+C_p]

    with torch.no_grad():
        info: Dict[str, torch.Tensor] = {}

        # global distance normalization
        dist = _official_cdist(old_gen, targets)                         # [B, C_g, C_g+C_n+C_p]
        weighted_dist = dist * targets_w[:, None, :]
        scale = weighted_dist.mean() / targets_w.mean().clamp_min(1e-8)
        info["scale"] = scale

        scale_inputs = torch.clamp(scale / math.sqrt(float(S)), min=1e-3)
        old_gen_scaled = old_gen / scale_inputs
        targets_scaled = targets / scale_inputs

        # Separate the kernel bandwidth from the native regression scale.
        affinity_scale = scale
        if affinity_features is not None:
            if (affinity_features.ndim != 3 or affinity_features.shape[:2] != targets.shape[:2]
                    or affinity_features.shape[-1] == 0):
                raise ValueError("affinity_features must align with all targets in [B, C_g+C_n+C_p, K]")
            if not torch.isfinite(affinity_features).all():
                raise ValueError("Drift affinity features must be finite")
            features = affinity_features.float()
            dist = _official_cdist(features[:, :C_g], features)
            affinity_scale = (dist * targets_w[:, None, :]).mean() / targets_w.mean().clamp_min(1e-8)
            info["affinity_scale"] = affinity_scale
        dist_normed = dist / affinity_scale.clamp_min(1e-3)

        # mask self-connections in the generated block
        mask_val = 100.0
        diag_mask = torch.eye(C_g, device=gen.device, dtype=gen.dtype)   # [C_g, C_g]
        block_mask = F.pad(diag_mask, (0, C_n + C_p))                    # [C_g, C_g+C_n+C_p]
        block_mask = block_mask.unsqueeze(0)                             # [1, C_g, C_g+C_n+C_p]
        dist_normed = dist_normed + block_mask * mask_val

        # aggregate normalized force across multiple temperatures
        force_across_R = torch.zeros_like(old_gen_scaled)

        split_idx = C_g + C_n
        # 发散的核心原因在 drift 目标的计算里。official_drift_target 会把每个温度下的力归一化到单位 RMS，同时 affinity 带一个 1e-6 的下限。
        # 当 mode 之间拉开距离、真实的 kernel 亲和度趋近 0 时，这个下限就成了主导项，它产生的力正好是"把每个 mode 推离所有 mode 的中心"。
        # 再经过单位 RMS 归一化，这个本该很小的力被放大成满幅度。
        # 另外 matched loss 只约束和 GT/refined 匹配上的约 2 个 mode，剩下约 18 个 mode 除了 drift 之外没有任何约束，于是一直往外膨胀。
        has_zero_weight = bool((targets_w == 0).any())
        active_target = targets_w > 0
        for R in R_list:
            logits = -dist_normed / float(R)
            if has_zero_weight:
                logits = logits.masked_fill(~active_target[:, None, :], -1e9)

            affinity = torch.softmax(logits, dim=-1)
            aff_transpose = torch.softmax(logits, dim=-2)
            affinity = torch.sqrt((affinity * aff_transpose).clamp_min(0.0))
            affinity = affinity.masked_fill(block_mask.bool(), 0.0)
            affinity = affinity * targets_w[:, None, :]

            aff_neg = affinity[:, :, :split_idx]   # generated + optional explicit negatives
            aff_pos = affinity[:, :, split_idx:]   # positives

            sum_pos = aff_pos.sum(dim=-1, keepdim=True)
            r_coeff_neg = -aff_neg * sum_pos

            sum_neg = aff_neg.sum(dim=-1, keepdim=True)
            r_coeff_pos = aff_pos * sum_neg

            R_coeff = torch.cat([r_coeff_neg, r_coeff_pos], dim=2)

            total_force_R = torch.einsum("biy,byx->bix", R_coeff, targets_scaled)
            total_coeffs = R_coeff.sum(dim=-1)
            total_force_R = total_force_R - total_coeffs.unsqueeze(-1) * old_gen_scaled

            f_norm_val = (total_force_R ** 2).mean()
            info[f"loss_{R}"] = f_norm_val

            force_scale = torch.sqrt(torch.clamp(f_norm_val, min=5e-5))
            normalized_force = total_force_R / force_scale
            force_across_R = force_across_R + normalized_force
            info[f"normalized_force_rms_{R}"] = (normalized_force.square().mean().sqrt())

        if not math.isfinite(float(drift_step_scale)) or float(drift_step_scale) < 0:
            raise ValueError(f"drift_step_scale must be finite and >= 0, got {drift_step_scale}")
        lambda_eff = float(drift_step_scale)
        goal_scaled = old_gen_scaled + lambda_eff * force_across_R
        info["lambda_eff"] = gen.new_tensor(lambda_eff)

        target = goal_scaled * scale_inputs

    info = {
        k: (v.mean() if isinstance(v, torch.Tensor) else torch.tensor(float(v), device=gen.device))
        for k, v in info.items()
    }
    return target.detach(), scale_inputs.detach(), info


def official_drift_loss(
    gen: torch.Tensor,
    fixed_pos: torch.Tensor,
    fixed_neg: Optional[torch.Tensor] = None,
    weight_gen: Optional[torch.Tensor] = None,
    weight_pos: Optional[torch.Tensor] = None,
    weight_neg: Optional[torch.Tensor] = None,
    R_list: Tuple[float, ...] = (0.02, 0.05, 0.2),
    *, affinity_features: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Official-style drifting loss.

    Args:
        gen:        [B, C_g, S]
        fixed_pos:  [B, C_p, S]
        fixed_neg:  [B, C_n, S] or None
        weight_*:   [B, C_*] or None
        R_list:     multiple temperatures

    Returns:
        loss_per_batch: [B]
        info: dict of scalar tensors, including scale and per-temperature force norms
    """
    assert gen.dim() == 3, f"gen must be [B, C_g, S], got {tuple(gen.shape)}"

    target, scale_inputs, info = official_drift_target(
        gen=gen,
        fixed_pos=fixed_pos,
        fixed_neg=fixed_neg,
        weight_gen=weight_gen,
        weight_pos=weight_pos,
        weight_neg=weight_neg,
        R_list=R_list,
        affinity_features=affinity_features,
    )

    # optimize toward the frozen drifted target
    gen = gen.float()
    gen_scaled = gen / scale_inputs.detach()
    diff = gen_scaled - (target / scale_inputs.detach()).detach()
    loss_per_batch = (diff ** 2).mean(dim=(-1, -2))  # [B]

    return loss_per_batch, info
