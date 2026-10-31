"""Building blocks used by the Drift trajectory decoders.

Ported from ``HDP-nuplan/hdp_nuplan/model/module/dit.py`` and
``.../module/mixer.py``.  Only the modules that are actually instantiated by
``ModeDecoder23`` / ``SegModeDecoder23`` are kept: the DiT block, the final
layer, the route encoder (with its MLP-mixer) and the segment helpers.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn

try:  # timm >= 0.9
    from timm.layers import Mlp
except ImportError:  # pragma: no cover - older timm
    from timm.models.layers import Mlp


def linear_relu_ln(embed_dims, in_loops, out_loops, input_dims=None):
    if input_dims is None:
        input_dims = embed_dims
    layers = []
    for _ in range(out_loops):
        for _ in range(in_loops):
            layers.append(nn.Linear(input_dims, embed_dims))
            layers.append(nn.ReLU(inplace=True))
            input_dims = embed_dims
        layers.append(nn.LayerNorm(embed_dims))
    return layers

def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """adaLN modulation used by every DiT block (same as the Drift original)."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """DiT block with adaptive layer norm zero conditioning.

    Kept numerically identical to the Drift implementation, including the
    fixed 0.1 dropout used by the attention / MLP sub-modules.
    """

    def __init__(self, dim: int = 192, heads: int = 6, dropout: float = 0.1, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, num_heads=heads, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0.1,
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim, bias=True))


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

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(y).chunk(2, dim=1)
        return self.proj(modulate(self.norm_final(x), shift, scale))


class MixerBlock(nn.Module):
    """MLP-mixer block used by the route encoder."""

    def __init__(self, tokens_mlp_dim: int, channels_mlp_dim: int, drop_path_rate: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels_mlp_dim)
        self.channels_mlp = Mlp(
            in_features=channels_mlp_dim,
            hidden_features=channels_mlp_dim,
            act_layer=nn.GELU,
            drop=drop_path_rate,
        )
        self.norm2 = nn.LayerNorm(channels_mlp_dim)
        self.tokens_mlp = Mlp(
            in_features=tokens_mlp_dim,
            hidden_features=tokens_mlp_dim,
            act_layer=nn.GELU,
            drop=drop_path_rate,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x).permute(0, 2, 1)
        x = x + self.tokens_mlp(y).permute(0, 2, 1)
        return x + self.channels_mlp(self.norm2(x))


class RouteEncoder(nn.Module):
    """Encode the navigation route polylines into one condition vector.

    Input ``[B, route_num, lane_len, 4]`` in ego frame; the first four values of
    every lane point are ``(x, y, dx, dy)``.  This is the same encoder that the
    Drift decoder used, so route-conditioned checkpoints remain compatible.
    """

    def __init__(
        self,
        route_num: int,
        lane_len: int,
        drop_path_rate: float = 0.1,
        hidden_dim: int = 192,
        tokens_mlp_dim: int = 32,
        channels_mlp_dim: int = 64,
    ):
        super().__init__()
        self.channel_pre_project = Mlp(
            in_features=4, hidden_features=channels_mlp_dim, out_features=channels_mlp_dim, act_layer=nn.GELU, drop=0.0
        )
        self.token_pre_project = Mlp(
            in_features=route_num * lane_len,
            hidden_features=tokens_mlp_dim,
            out_features=tokens_mlp_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )
        self.Mixer = MixerBlock(tokens_mlp_dim, channels_mlp_dim, drop_path_rate)
        self.norm = nn.LayerNorm(channels_mlp_dim)
        self.emb_project = Mlp(
            in_features=channels_mlp_dim,
            hidden_features=hidden_dim,
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=drop_path_rate,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x[..., :4]
        B, P, V, _ = x.shape

        mask_v = torch.sum(torch.ne(x[..., :4], 0), dim=-1).to(x.device) == 0
        mask_p = torch.sum(~mask_v, dim=-1) == 0
        mask_b = torch.sum(~mask_p, dim=-1) == 0

        x = x.reshape(B, P * V, -1)
        valid_indices = ~mask_b.reshape(-1)
        x = self.channel_pre_project(x[valid_indices])
        x = self.token_pre_project(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.Mixer(x)

        x = self.emb_project(self.norm(torch.mean(x, dim=1)))
        out = torch.zeros((B, x.shape[-1]), device=x.device, dtype=x.dtype)
        out[valid_indices] = x
        return out


# ---------------------------------------------------------------------------
# Segment helpers (SegModeDecoder23)
# ---------------------------------------------------------------------------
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


def xycs_to_xyh(xycs: torch.Tensor) -> torch.Tensor:
    """``(x, y, cos, sin)`` -> ``(x, y, heading)``."""
    heading = torch.atan2(xycs[..., 3], xycs[..., 2]).unsqueeze(-1)
    return torch.cat([xycs[..., :2], heading], dim=-1)


def subsample_poses(xyh: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Select NAVSIM output poses from the 10 Hz Drift trajectory."""
    return xyh.index_select(-2, indices.to(xyh.device))


def make_output_indices(num_poses: int, interval: float, drift_dt: float) -> Tuple[torch.Tensor, int]:
    """Indices of the NAVSIM output poses inside the 10 Hz Drift trajectory."""
    step = int(round(float(interval) / float(drift_dt)))
    if step < 1:
        raise ValueError(f"trajectory interval {interval} is smaller than drift_dt {drift_dt}")
    return torch.arange(step - 1, step * num_poses, step), step
