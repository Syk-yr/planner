import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


def masked_mean(x: torch.Tensor, valid: Optional[torch.Tensor], dim: int) -> torch.Tensor:
    """
    x:     [B, N, D]
    valid: [B, N]  (True = valid)
    """
    if valid is None:
        return x.mean(dim=dim)

    w = valid.float().unsqueeze(-1)  # [B, N, 1]
    denom = w.sum(dim=dim).clamp_min(1.0)
    return (x * w).sum(dim=dim) / denom


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class CrossAttnBlock(nn.Module):
    """
    q:  [B, M, D]
    kv: [B, N, D]
    kv_valid: [B, N], True=valid
    """
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: Optional[torch.Tensor],
        kv_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if kv is None or kv.numel() == 0:
            return q

        key_padding_mask = None
        if kv_valid is not None:
            # MultiheadAttention: True means "ignore"
            key_padding_mask = ~kv_valid

        qn = self.q_norm(q)
        kvn = self.kv_norm(kv)

        attn_out, _ = self.attn(
            query=qn,
            key=kvn,
            value=kvn,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        q = q + attn_out
        q = q + self.ffn(self.ffn_norm(q))
        return q


class SelfAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm1(x)
        attn_out, _ = self.attn(xn, xn, xn, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class AnchorTrajEncoder(nn.Module):
    def __init__(self, hidden_dim, future_len, dropout=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.future_len = future_len

        self.anchor_in = nn.Linear(4, hidden_dim)
        self.anchor_time_emb = nn.Parameter(
            torch.randn(1, 1, future_len, hidden_dim) * 0.02
        )
        self.anchor_token_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.anchor_pool_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, anchor_traj):
        # anchor_traj: [B, M, T, 4]
        B, M, T, _ = anchor_traj.shape
        x = self.anchor_in(anchor_traj) + self.anchor_time_emb[:, :, :T, :]
        x = self.anchor_token_mlp(x)
        x_mean = x.mean(dim=2)
        x_last = x[:, :, -1, :]
        return self.anchor_pool_proj(torch.cat([x_mean, x_last], dim=-1))

class AnchorScorerCrossAttn(nn.Module):
    def __init__(self, hidden_dim, future_len, num_heads=4, dropout=0.0):
        super().__init__()
        self.anchor_encoder = AnchorTrajEncoder(hidden_dim, future_len, dropout)
        self.scene_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.route_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.anchor_self_block = SelfAttnBlock(hidden_dim, num_heads, dropout)
        self.route_cross_block = CrossAttnBlock(hidden_dim, num_heads, dropout)
        self.scene_cross_block = CrossAttnBlock(hidden_dim, num_heads, dropout)

        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _build_route_tokens(self, route_ctx):
        if route_ctx is None:
            return None, None
        if route_ctx.dim() == 2:
            route_ctx = route_ctx.unsqueeze(1)
        route_tokens = self.route_proj(route_ctx)
        valid = torch.ones(
            route_tokens.shape[:2], dtype=torch.bool, device=route_tokens.device
        )
        return route_tokens, valid

    def forward(self, anchor_traj, fused_tokens, route_ctx=None):
        # fused_tokens: [B, N, H]
        x = self.anchor_encoder(anchor_traj)
        x = self.anchor_self_block(x)

        scene_tokens = self.scene_proj(fused_tokens)
        scene_valid = torch.ones(
            scene_tokens.shape[:2], dtype=torch.bool, device=scene_tokens.device
        )
        route_tokens, route_valid = self._build_route_tokens(route_ctx)

        x = self.route_cross_block(x, route_tokens, route_valid)
        x = self.scene_cross_block(x, scene_tokens, scene_valid)

        logits = self.score_head(x).squeeze(-1)
        return logits, {"mode_feat_full": x.detach()}


class AnchorScorerJACrossAttn(nn.Module):
    def __init__(self, hidden_dim, future_len, num_heads=4, dropout=0.0):
        super().__init__()
        self.anchor_encoder = AnchorTrajEncoder(hidden_dim, future_len, dropout)

        self.agent_static_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.lane_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.route_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.anchor_self_block = SelfAttnBlock(hidden_dim, num_heads, dropout)
        self.route_cross_block = CrossAttnBlock(hidden_dim, num_heads, dropout)
        self.scene_cross_block = CrossAttnBlock(hidden_dim, num_heads, dropout)

        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _build_scene_tokens(self, encoder_ctx):
        agent_static_tokens, lane_tokens = encoder_ctx["encodings"]
        agent_static_valid, lane_valid = encoder_ctx["masks"]

        agent_static_tokens = self.agent_static_proj(agent_static_tokens)
        lane_tokens = self.lane_proj(lane_tokens)

        scene_tokens = torch.cat([agent_static_tokens, lane_tokens], dim=1)
        scene_valid = torch.cat([agent_static_valid, lane_valid], dim=1)
        return scene_tokens, scene_valid


    def _build_route_tokens(self, route_ctx):
        if route_ctx is None:
            return None, None
        if route_ctx.dim() == 2:
            route_ctx = route_ctx.unsqueeze(1)
        route_tokens = self.route_proj(route_ctx)
        valid = torch.ones(
            route_tokens.shape[:2], dtype=torch.bool, device=route_tokens.device
        )
        return route_tokens, valid

    def forward(self, anchor_traj, encoder_ctx, route_ctx=None):
        x = self.anchor_encoder(anchor_traj)
        x = self.anchor_self_block(x)

        scene_tokens, scene_valid = self._build_scene_tokens(encoder_ctx)
        route_tokens, route_valid = self._build_route_tokens(route_ctx)

        x = self.route_cross_block(x, route_tokens, route_valid)
        x = self.scene_cross_block(x, scene_tokens, scene_valid)

        logits = self.score_head(x).squeeze(-1)
        return logits, {"mode_feat_full": x.detach()}
