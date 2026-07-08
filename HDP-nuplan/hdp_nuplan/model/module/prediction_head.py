import torch
import torch.nn as nn
import torch.nn.functional as F


class NeighborInteractionAttnBlock(nn.Module):
    """
    Lightweight block:
        1. self-attention among selected front neighbors
        2. cross-attention from selected neighbors to scene tokens
        3. small FFN

    q_valid:
        [B, K], True means valid selected neighbor.

    scene_key_padding_mask:
        [B, N_scene], True means invalid token for PyTorch MultiheadAttention.
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()

        self.norm_self = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm_cross = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        # Small residual gates prevent auxiliary head from disturbing encoder too aggressively.
        self.self_gate = nn.Parameter(torch.tensor(0.1))
        self.cross_gate = nn.Parameter(torch.tensor(0.1))
        self.ffn_gate = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _safe_key_padding_mask_from_valid(valid: torch.Tensor) -> torch.Tensor:
        """
        valid: [B, K], True means valid.
        return key_padding_mask: [B, K], True means ignored.

        Avoid all-True masks, which may cause NaN in MultiheadAttention.
        """
        key_padding_mask = ~valid.bool()
        all_invalid = key_padding_mask.all(dim=1)
        if all_invalid.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_invalid, 0] = False
        return key_padding_mask

    @staticmethod
    def _safe_scene_mask(scene_key_padding_mask: torch.Tensor) -> torch.Tensor:
        if scene_key_padding_mask is None:
            return None

        mask = scene_key_padding_mask.bool()
        all_invalid = mask.all(dim=1)
        if all_invalid.any():
            mask = mask.clone()
            mask[all_invalid, 0] = False
        return mask

    def forward(
        self,
        q: torch.Tensor,
        scene_tokens: torch.Tensor,
        q_valid: torch.Tensor,
        scene_key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        q:            [B, K, H]
        scene_tokens: [B, N, H]
        """
        q_key_padding_mask = self._safe_key_padding_mask_from_valid(q_valid)
        scene_key_padding_mask = self._safe_scene_mask(scene_key_padding_mask)

        # 1. Neighbor-neighbor self-attention
        q_norm = self.norm_self(q)
        self_out = self.self_attn(
            q_norm,
            q_norm,
            q_norm,
            key_padding_mask=q_key_padding_mask,
            need_weights=False,
        )[0]
        q = q + self.self_gate * self_out

        # 2. Neighbor-to-scene cross-attention
        q_norm = self.norm_cross(q)
        cross_out = self.cross_attn(
            q_norm,
            scene_tokens,
            scene_tokens,
            key_padding_mask=scene_key_padding_mask,
            need_weights=False,
        )[0]
        q = q + self.cross_gate * cross_out

        # 3. FFN
        q = q + self.ffn_gate * self.ffn(self.norm_ffn(q))

        # Clear invalid selected neighbor features.
        q = q * q_valid.to(q.dtype).unsqueeze(-1)
        return q

class PredictionNeighborHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        future_len: int,
        state_dim: int = 4,
        max_front_neighbors: int = 6,
        ego_state_dim: int = 10,
        num_heads: int = 4,
        num_layers: int = 1,
        front_x_min: float = -1.0,
        front_x_max: float = 40.0,
        front_y_abs: float = 15.0,
        risk_dist_threshold: float = 3.0,
        dropout: float = 0.1,
        predict_relative_xy: bool = True,
        risk_weight: float = 0.2,
        min_dist_weight: float = 0.05,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.future_len = future_len
        self.state_dim = state_dim
        self.max_front_neighbors = int(max_front_neighbors)

        self.front_x_min = float(front_x_min)
        self.front_x_max = float(front_x_max)
        self.front_y_abs = float(front_y_abs)
        self.risk_dist_threshold = float(risk_dist_threshold)

        self.predict_relative_xy = bool(predict_relative_xy)
        self.risk_weight = float(risk_weight)
        self.min_dist_weight = float(min_dist_weight)

        self.ego_proj = nn.Sequential(
            nn.Linear(ego_state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # dx, dy, dist, abs_y, cos, sin, rel_vx, rel_vy
        self.rel_proj = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.route_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.blocks = nn.ModuleList(
            [
                NeighborInteractionAttnBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.out_norm = nn.LayerNorm(hidden_dim)

        self.traj_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, future_len * state_dim),
        )

        self.risk_head = nn.Linear(hidden_dim, 1)
        self.min_dist_head = nn.Linear(hidden_dim, 1)

    @staticmethod
    def _batched_gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """
        x:   [B, N, ...]
        idx: [B, K]
        out: [B, K, ...]
        """
        B, K = idx.shape
        view_shape = [B, K] + [1] * (x.dim() - 2)
        expand_shape = [B, K] + list(x.shape[2:])
        idx_expanded = idx.view(*view_shape).expand(*expand_shape)
        return torch.gather(x, dim=1, index=idx_expanded)

    def _pack_scene_tokens(self, encoder_outputs, inputs):
        """
        Return:
            neighbor_tokens:         [B, N_neighbor, H]
            neighbor_valid:          [B, N_neighbor], True means valid
            scene_tokens:            [B, N_scene, H]
            scene_key_padding_mask:  [B, N_scene], True means invalid
        """
        neighbor_past = inputs["neighbor_agents_past"]
        B, N_data = neighbor_past.shape[:2]

        # JAEncoder / JASegEncoder path
        if "encodings" in encoder_outputs:
            agent_tokens, lane_tokens = encoder_outputs["encodings"]
            agent_valid, lane_valid = encoder_outputs["masks"]  # valid=True

            scene_tokens = torch.cat([agent_tokens, lane_tokens], dim=1)
            scene_valid = torch.cat([agent_valid, lane_valid], dim=1).bool()
            scene_key_padding_mask = ~scene_valid

            N = min(N_data, agent_tokens.shape[1])
            neighbor_tokens = agent_tokens[:, :N]
            neighbor_valid = agent_valid[:, :N].bool()

        # Plain Encoder path
        elif "encoding" in encoder_outputs:
            scene_tokens = encoder_outputs["encoding"]

            if "encoding_mask" in encoder_outputs:
                # encoding_mask: True means invalid
                scene_key_padding_mask = encoder_outputs["encoding_mask"].bool()
                scene_valid = ~scene_key_padding_mask
            else:
                scene_key_padding_mask = torch.zeros(
                    scene_tokens.shape[:2],
                    device=scene_tokens.device,
                    dtype=torch.bool,
                )
                scene_valid = ~scene_key_padding_mask

            N = min(N_data, scene_tokens.shape[1])
            neighbor_tokens = scene_tokens[:, :N]
            neighbor_valid = scene_valid[:, :N].bool()

        else:
            raise KeyError(
                f"Unsupported encoder_outputs keys: {list(encoder_outputs.keys())}"
            )

        # Data-level validity check for neighbors.
        data_valid = torch.any(
            neighbor_past[:, :neighbor_tokens.shape[1], :, :4] != 0,
            dim=(-1, -2),
        )

        neighbor_valid = neighbor_valid & data_valid
        return neighbor_tokens, neighbor_valid, scene_tokens, scene_key_padding_mask

    def _build_pair_features(self, ego_state, neighbor_current):
        """
        ego_state:        [B, 10]
        neighbor_current: [B, K, D]
        """
        device = neighbor_current.device
        dtype = neighbor_current.dtype

        dx = neighbor_current[..., 0:1]
        dy = neighbor_current[..., 1:2]
        dist = torch.sqrt(dx ** 2 + dy ** 2 + 1e-6)
        abs_y = dy.abs()

        if neighbor_current.shape[-1] >= 4:
            cos_sin = neighbor_current[..., 2:4]
        else:
            cos_sin = torch.zeros(
                *neighbor_current.shape[:2],
                2,
                device=device,
                dtype=dtype,
            )

        if neighbor_current.shape[-1] >= 6 and ego_state.shape[-1] >= 6:
            rel_v = neighbor_current[..., 4:6] - ego_state[:, None, 4:6]
        else:
            rel_v = torch.zeros(
                *neighbor_current.shape[:2],
                2,
                device=device,
                dtype=dtype,
            )

        return torch.cat([dx, dy, dist, abs_y, cos_sin, rel_v], dim=-1)

    def _select_front_topk(self, neighbor_past, neighbor_future, neighbor_valid,neighbor_future_mask=None):
        """
        neighbor_past:   [B, N, Tp, D]
        neighbor_future: [B, N, T, D]
        neighbor_valid:  [B, N]
        """
        B, N = neighbor_valid.shape
        K = min(self.max_front_neighbors, N)

        cur = neighbor_past[:, :N, -1]
        fut = neighbor_future[:, :N, :self.future_len]
        if neighbor_future_mask is not None:
            future_valid = ~neighbor_future_mask[:, :N, :self.future_len].all(dim=-1)
        else:
            future_valid = torch.any(fut[..., :2] != 0, dim=(-1, -2))

        x = cur[..., 0]
        y = cur[..., 1]

        front_valid = (
            neighbor_valid
            & future_valid
            & (x > self.front_x_min)
            & (x < self.front_x_max)
            & (y.abs() < self.front_y_abs)
        )

        # Smaller cost means higher priority.
        # Main criterion: front-near.
        # Secondary criterion: closer to ego lane center.
        cost = x.clamp_min(0.0) + 0.3 * y.abs()
        cost = cost.masked_fill(~front_valid, 1e6)

        idx = torch.topk(cost, k=K, dim=1, largest=False).indices
        selected_valid = front_valid.gather(1, idx)

        return idx, selected_valid

    def forward(
        self,
        neighbor_tokens: torch.Tensor,
        scene_tokens: torch.Tensor,
        selected_valid: torch.Tensor,
        scene_key_padding_mask: torch.Tensor,
        ego_state: torch.Tensor,
        neighbor_current: torch.Tensor,
        route_ctx: torch.Tensor = None,
    ):
        """
        neighbor_tokens:         [B, K, H]
        scene_tokens:            [B, N_scene, H]
        selected_valid:          [B, K], True means valid
        scene_key_padding_mask:  [B, N_scene], True means invalid
        ego_state:               [B, 10]
        neighbor_current:        [B, K, D]
        route_ctx:               [B, H]
        """
        ego_feat = self.ego_proj(ego_state).unsqueeze(1)
        rel_feat = self.rel_proj(
            self._build_pair_features(ego_state, neighbor_current)
        )

        q = neighbor_tokens + ego_feat + rel_feat

        if route_ctx is not None:
            q = q + self.route_proj(route_ctx).unsqueeze(1)

        for block in self.blocks:
            q = block(
                q=q,
                scene_tokens=scene_tokens,
                q_valid=selected_valid,
                scene_key_padding_mask=scene_key_padding_mask,
            )

        q = self.out_norm(q)

        pred = self.traj_head(q).view(
            q.shape[0],
            q.shape[1],
            self.future_len,
            self.state_dim,
        )

        risk_logit = self.risk_head(q).squeeze(-1)
        min_dist_pred = F.softplus(self.min_dist_head(q).squeeze(-1))

        return pred, risk_logit, min_dist_pred

    def compute_loss(self, encoder_outputs, inputs, route_ctx=None, cfg_flags=None):
        if "neighbors_future_gt" not in inputs:
            ref = inputs["neighbor_agents_past"]
            zero = ref.new_tensor(0.0)
            return zero, {
                "loss_neighbor_future": zero.detach(),
                "neighbor_future_valid_num": zero.detach(),
            }

        neighbor_past = inputs.get("neighbor_agents_past_raw", inputs["neighbor_agents_past"])
        neighbor_future = inputs["neighbors_future_gt"]
        ego_state = inputs.get("ego_current_state_raw", inputs["ego_current_state"])

        (
            neighbor_tokens,
            neighbor_valid,
            scene_tokens,
            scene_key_padding_mask,
        ) = self._pack_scene_tokens(encoder_outputs, inputs)

        N = min(
            neighbor_tokens.shape[1],
            neighbor_past.shape[1],
            neighbor_future.shape[1],
        )
        neighbor_future_mask = inputs.get("neighbors_future_mask", None)

        neighbor_tokens = neighbor_tokens[:, :N]
        neighbor_valid = neighbor_valid[:, :N]
        neighbor_past = neighbor_past[:, :N]
        neighbor_future = neighbor_future[:, :N]

        idx, selected_valid = self._select_front_topk(
            neighbor_past=neighbor_past,
            neighbor_future=neighbor_future,
            neighbor_valid=neighbor_valid,
            neighbor_future_mask=neighbor_future_mask[:, :N] if neighbor_future_mask is not None else None,
        )

        tokens_sel = self._batched_gather(neighbor_tokens, idx)
        cur_sel = self._batched_gather(neighbor_past[:, :, -1], idx)
        fut_sel = self._batched_gather(
            neighbor_future[:, :, :self.future_len],
            idx,
        )

        # Train this auxiliary head only on conditioned CFG samples.
        if cfg_flags is not None:
            cfg_valid = cfg_flags.view(-1).to(selected_valid.device).bool()
            selected_valid = selected_valid & cfg_valid[:, None]

        pred, risk_logit, min_dist_pred = self.forward(
            neighbor_tokens=tokens_sel,
            scene_tokens=scene_tokens,
            selected_valid=selected_valid,
            scene_key_padding_mask=scene_key_padding_mask,
            ego_state=ego_state,
            neighbor_current=cur_sel,
            route_ctx=route_ctx,
        )

        # -------------------------
        # 1. Neighbor future loss
        # -------------------------
        if self.predict_relative_xy:
            target_xy = fut_sel[..., :2] - cur_sel[:, :, None, :2]
        else:
            target_xy = fut_sel[..., :2]

        pred_xy = pred[..., :2]

        xy_loss = F.smooth_l1_loss(
            pred_xy,
            target_xy,
            reduction="none",
        ).mean(dim=(-1, -2))  # [B, K]

        loss_per_agent = xy_loss

        if self.state_dim >= 4 and fut_sel.shape[-1] >= 4:
            pred_cs = F.normalize(pred[..., 2:4], dim=-1, eps=1e-6)
            tgt_cs = F.normalize(fut_sel[..., 2:4], dim=-1, eps=1e-6)

            heading_loss = (
                1.0
                - (pred_cs * tgt_cs).sum(dim=-1).clamp(-1.0, 1.0)
            ).mean(dim=-1)

            loss_per_agent = loss_per_agent + 0.2 * heading_loss

        valid_f = selected_valid.to(loss_per_agent.dtype)
        denom = valid_f.sum().clamp_min(1.0)
        loss_future = (loss_per_agent * valid_f).sum() / denom

        # -------------------------
        # 2. Ego-neighbor interaction risk loss
        # -------------------------
        loss_risk = pred.new_tensor(0.0)
        loss_min_dist = pred.new_tensor(0.0)

        if "ego_future_gt" in inputs:
            ego_future = inputs["ego_future_gt"][:, :self.future_len]

            ego_xy = ego_future[:, None, :, :2]
            nei_xy = fut_sel[..., :2]

            dist = torch.norm(ego_xy - nei_xy, dim=-1)  # [B, K, T]
            min_dist = dist.min(dim=-1).values          # [B, K]

            risk_label = (min_dist < self.risk_dist_threshold).to(pred.dtype)

            risk_loss_raw = F.binary_cross_entropy_with_logits(
                risk_logit,
                risk_label,
                reduction="none",
            )
            loss_risk = (risk_loss_raw * valid_f).sum() / denom

            min_dist_target = min_dist.clamp(max=20.0) / 20.0
            min_dist_pred_norm = min_dist_pred.clamp(max=20.0) / 20.0

            min_dist_loss_raw = F.smooth_l1_loss(
                min_dist_pred_norm,
                min_dist_target,
                reduction="none",
            )
            loss_min_dist = (min_dist_loss_raw * valid_f).sum() / denom

        loss = (
            loss_future
            + self.risk_weight * loss_risk
            + self.min_dist_weight * loss_min_dist
        )

        logs = {
            "loss_neighbor_future": loss.detach(),
            "loss_neighbor_future_traj": loss_future.detach(),
            "loss_neighbor_future_risk": loss_risk.detach(),
            "loss_neighbor_future_min_dist": loss_min_dist.detach(),
            "neighbor_future_valid_num": valid_f.sum().detach(),
        }

        return loss, logs