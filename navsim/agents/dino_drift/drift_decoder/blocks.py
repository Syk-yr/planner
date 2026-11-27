"""Segment decoder components ported from the native NAVSIM Drift generator."""
import math
from typing import List

import torch
from torch import nn
from timm.layers import Mlp


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """adaLN modulation used by every DiT block (same as the Drift original)."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """DiT block with zero-initialized conditional gates."""

    def __init__(self, dim: int = 192, heads: int = 6, dropout: float = 0.1, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, num_heads=heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=dropout,
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim, bias=True))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, tokens, scene, condition):
        """Apply attention within each mode, then cross-attend its tokens to the shared scene."""
        batch, modes, length, dim = tokens.shape
        (shift_sa, scale_sa, gate_sa, shift_ca, scale_ca, gate_ca,
         shift_mlp, scale_mlp, gate_mlp) = self.adaLN_modulation(condition).chunk(9, dim=-1)

        query = self.norm1(tokens) * (1 + scale_sa[:, None, None]) + shift_sa[:, None, None]
        query = query.reshape(batch * modes, length, dim)
        attended = self.attn(query, query, query, need_weights=False)[0].reshape_as(tokens)
        tokens = tokens + gate_sa[:, None, None] * attended

        tokens = tokens.reshape(batch, modes * length, dim)
        query = modulate(self.norm2(tokens), shift_ca, scale_ca)
        tokens = tokens + gate_ca[:, None] * self.cross_attn(query, scene, scene, need_weights=False)[0]
        tokens = tokens + gate_mlp[:, None] * self.mlp(modulate(self.norm3(tokens), shift_mlp, scale_mlp))
        return tokens.reshape(batch, modes, length, dim)


class FinalLayer(nn.Module):
    """DiT final layer: adaLN + projection to the output dimension."""

    def __init__(self, hidden_size: int, output_size: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size)
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 4, bias=True),
            nn.GELU(approximate="tanh"),
            nn.LayerNorm(hidden_size * 4),
            nn.Linear(hidden_size * 4, output_size, bias=True),
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))
        for layer in (self.adaLN_modulation[-1], self.proj[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(y).chunk(2, dim=1)
        return self.proj(modulate(self.norm_final(x), shift, scale))


def segment_starts(future_len: int, action_len: int, action_overlap: int) -> List[int]:
    """Start index of every overlapping segment."""
    stride = action_len - action_overlap
    if stride <= 0:
        raise ValueError("action_overlap must be smaller than action_len")
    num_segments = (future_len - action_len) // stride + 1
    if num_segments < 1:
        raise ValueError(
            f"future_len={future_len} is too short for action_len={action_len}, action_overlap={action_overlap}"
        )
    return [i * stride for i in range(num_segments)]


def segmentize_full_modes(traj: torch.Tensor, starts: List[int], action_len: int) -> torch.Tensor:
    """``[..., T, 4]`` -> ``[..., P, action_len, 4]``."""
    return torch.stack([traj[..., s : s + action_len, :] for s in starts], dim=-3)


def build_segment_center_sincos_pe(num_segments: int, hidden_dim: int, device: torch.device) -> torch.Tensor:
    """Sinusoidal positional encoding for segment indices, ``[1, P, H]``."""
    positions = torch.arange(num_segments, device=device).float()
    pe = torch.zeros(num_segments, hidden_dim, device=device)
    div_term = torch.exp(torch.arange(0, hidden_dim, 2, device=device).float() * (-math.log(10000.0) / hidden_dim))
    pe[:, 0::2] = torch.sin(positions[:, None] * div_term)
    pe[:, 1::2] = torch.cos(positions[:, None] * div_term)
    return pe.unsqueeze(0)


def assemble_segments(
    seg: torch.Tensor,
    future_len: int,
    action_len: int,
    action_overlap: int,
    method: str = "linear",
) -> torch.Tensor:
    """Assemble ``[B, M, P, L, 4]`` segment residuals into ``[B, M, T, 4]``."""
    if method not in ("linear", "average"):
        raise ValueError(f"Unsupported assemble_method={method!r}")
    B, M, P, L, D = seg.shape
    stride = action_len - action_overlap
    out = seg.new_zeros(B, M, future_len, D)
    weight = seg.new_zeros(B, M, future_len, 1)

    if method == "average" or action_overlap == 0:
        for p in range(P):
            s = p * stride
            out[:, :, s : s + L] += seg[:, :, p]
            weight[:, :, s : s + L] += 1.0
        return out / weight.clamp_min(1.0)

    weights = seg.new_ones(P, action_len)
    if P > 1:
        weights[0, -action_overlap:] = torch.linspace(1.0, 0.0, action_overlap, device=seg.device, dtype=seg.dtype)
        weights[-1, :action_overlap] = torch.linspace(0.0, 1.0, action_overlap, device=seg.device, dtype=seg.dtype)
        if P > 2:
            weights[1:-1, :action_overlap] = torch.linspace(
                0.0, 1.0, action_overlap, device=seg.device, dtype=seg.dtype
            )
            weights[1:-1, -action_overlap:] = torch.linspace(
                1.0, 0.0, action_overlap, device=seg.device, dtype=seg.dtype
            )

    for p in range(P):
        s = p * stride
        w = weights[p].view(1, 1, action_len, 1)
        out[:, :, s : s + L] += seg[:, :, p] * w
        weight[:, :, s : s + L] += w

    return out / weight.clamp_min(1e-8)
