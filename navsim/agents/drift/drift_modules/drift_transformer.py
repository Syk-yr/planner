"""Drift trajectory generators used by the two NAVSIM decoders.

This is a trimmed port of ``hdp_nuplan/model/module/drift_transformer.py``:
only ``DriftTransformer`` (mode generator) and ``DriftTransformerSegMode``
(segment generator) are kept, without the joint-attention / distance-bias
variants that the migrated configuration does not use.
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:  # timm >= 0.9
    from timm.layers import Mlp
except ImportError:  # pragma: no cover - older timm
    from timm.models.layers import Mlp

from navsim.agents.drift.drift_modules.drift_blocks import (
    DiTBlock,
    FinalLayer,
    build_segment_center_sincos_pe,
    modulate,
)


class DriftTransformer(nn.Module):
    """One-step conditional trajectory generator (one token per mode/time).

    Native XY prior + scene tokens + ego status -> XY residual and heading logits.
    """

    def __init__(
        self,
        depth: int,
        output_dim: int,
        hidden_dim: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        mlp_ratio: float = 4.0,
        future_length: int = 8,
        latent_dim: int = 2,
    ):
        super().__init__()
        self.agent_embedding = nn.Embedding(future_length, hidden_dim)
        self.preproj = Mlp(
            in_features=latent_dim, hidden_features=512, out_features=hidden_dim, act_layer=nn.GELU, drop=0.0
        )
        self.blocks = nn.ModuleList([DiTBlock(hidden_dim, heads, dropout, mlp_ratio) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_dim, output_dim)
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def _build_cond_y(self, status_encoding: torch.Tensor) -> torch.Tensor:
        return self.cond_proj(status_encoding)

    def _forward_block_modes(
        self,
        block: DiTBlock,
        x: torch.Tensor,
        cond: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        """Per-mode temporal self-attention + shared scene cross-attention."""
        B, G, T, H = x.shape

        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mca,
            scale_mca,
            gate_mca,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = block.adaLN_modulation(y).chunk(9, dim=-1)

        # Independent temporal self-attention: [B, G, T, H] -> [B*G, T, H].
        x_self = x.reshape(B * G, T, H)
        shift_msa_g = shift_msa[:, None].expand(B, G, H).reshape(B * G, H)
        scale_msa_g = scale_msa[:, None].expand(B, G, H).reshape(B * G, H)
        gate_msa_g = gate_msa[:, None].expand(B, G, H).reshape(B * G, H)

        q_self = modulate(block.norm1(x_self), shift_msa_g, scale_msa_g)
        x_self = x_self + gate_msa_g.unsqueeze(1) * block.attn(q_self, q_self, q_self, need_weights=False)[0]
        x = x_self.reshape(B, G, T, H)

        # Shared scene cross-attention over all modes.
        x_cross = x.reshape(B, G * T, H)
        q_cross = modulate(block.norm2(x_cross), shift_mca, scale_mca)
        cross_out = block.cross_attn(q_cross, cond, cond, need_weights=False)[0]
        x_cross = x_cross + gate_mca.unsqueeze(1) * cross_out

        x_cross = x_cross + gate_mlp.unsqueeze(1) * block.mlp(modulate(block.norm3(x_cross), shift_mlp, scale_mlp))
        return x_cross.reshape(B, G, T, H)

    def forward_modes(
        self,
        z: torch.Tensor,
        cross_c: torch.Tensor,
        status_encoding: torch.Tensor,
        mode_context: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor:
        """XY prior [B,G,T,2] and scene tokens [B,N,H] -> [B*G,T,3]."""
        B, G, T, _ = z.shape
        x = self.preproj(z) + self.agent_embedding.weight[None, None, :T, :].to(dtype=z.dtype)
        x = x + mode_context[:, :, None]
        y = self._build_cond_y(status_encoding)

        for block in self.blocks:
            x = self._forward_block_modes(block=block, x=x, cond=cross_c, y=y)

        x_flat = x.reshape(B * G, T, -1)
        y_flat = y[:, None].expand(B, G, -1).reshape(B * G, -1)
        output = self.final_layer(x_flat, y_flat)
        return (output, x.mean(dim=2)) if return_features else output


class DriftTransformerSeg2(nn.Module):
    """Shared state of the segment generator (positional encoding, blocks)."""

    def __init__(
        self,
        depth: int,
        action_len: int,
        action_overlap: int,
        num_segments: int,
        state_dim: int = 2,
        output_state_dim: int = 3,
        hidden_dim: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.action_len = action_len
        self.action_overlap = action_overlap
        self.num_segments = num_segments
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.output_state_dim = output_state_dim
        self.output_dim = action_len * output_state_dim

        self.preproj = Mlp(
            in_features=action_len * state_dim,
            hidden_features=max(512, hidden_dim * 2),
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )
        self.blocks = nn.ModuleList([DiTBlock(hidden_dim, heads, dropout, mlp_ratio) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_dim, self.output_dim)
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.register_buffer(
            "segment_pe",
            build_segment_center_sincos_pe(num_segments, hidden_dim, device=torch.device("cpu")),
            persistent=False,
        )

    def _get_segment_pe(self, P: int) -> torch.Tensor:
        if self.segment_pe.shape[1] >= P:
            return self.segment_pe[:, :P]
        return build_segment_center_sincos_pe(P, self.hidden_dim, device=self.segment_pe.device)


class DriftTransformerSegMode(DriftTransformerSeg2):
    """Segment generator with per-mode segment tokens (SegModeDecoder23)."""

    def _forward_block_modes(
        self,
        block: DiTBlock,
        x: torch.Tensor,
        cond: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        B, M, P, H = x.shape

        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mca,
            scale_mca,
            gate_mca,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = block.adaLN_modulation(y).chunk(9, dim=-1)

        # Per-mode segment self-attention: [B, M, P, H] -> [B*M, P, H].
        x_self = x.reshape(B * M, P, H)
        shift_msa_m = shift_msa[:, None].expand(B, M, H).reshape(B * M, H)
        scale_msa_m = scale_msa[:, None].expand(B, M, H).reshape(B * M, H)
        gate_msa_m = gate_msa[:, None].expand(B, M, H).reshape(B * M, H)

        q_self = modulate(block.norm1(x_self), shift_msa_m, scale_msa_m)
        x_self = x_self + gate_msa_m.unsqueeze(1) * block.attn(q_self, q_self, q_self, need_weights=False)[0]
        x = x_self.reshape(B, M, P, H)

        # Shared scene cross-attention: query [B, M*P, H], key/value [B, N, H].
        x_cross = x.reshape(B, M * P, H)
        q_cross = modulate(block.norm2(x_cross), shift_mca, scale_mca)
        cross_out = block.cross_attn(q_cross, cond, cond, need_weights=False)[0]
        x_cross = x_cross + gate_mca.unsqueeze(1) * cross_out

        x_cross = x_cross + gate_mlp.unsqueeze(1) * block.mlp(modulate(block.norm3(x_cross), shift_mlp, scale_mlp))
        return x_cross.reshape(B, M, P, H)

    def forward_modes(
        self,
        z_seg: torch.Tensor,
        cross_c: torch.Tensor,
        status_encoding: torch.Tensor,
        mode_context: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor:
        B, M, P, L, D = z_seg.shape
        if L != self.action_len or D != self.state_dim:
            raise ValueError(f"Expected segment [{L},{D}]=[{self.action_len},{self.state_dim}], got [{L},{D}]")

        x = self.preproj(z_seg.reshape(B, M, P, L * D)) + self._get_segment_pe(P)[:, None, :, :].to(z_seg.dtype)
        x = x + mode_context[:, :, None]
        y = self.cond_proj(status_encoding)

        for block in self.blocks:
            x = self._forward_block_modes(block=block, x=x, cond=cross_c, y=y)

        x_flat = x.reshape(B * M, P, -1)
        y_flat = y[:, None].expand(B, M, -1).reshape(B * M, -1)
        output = self.final_layer(x_flat, y_flat).reshape(B, M, P, self.action_len, self.output_state_dim)
        return (output, x.mean(dim=2)) if return_features else output
