import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import Mlp

from hdp_nuplan.model.module.dit import DiTBlock, FinalLayer, DriftSegJointBlock, PostFusion
from hdp_nuplan.model.drift_utils.drift import *
from hdp_nuplan.model.module.utils import *
from hdp_nuplan.model.drift_utils.draw import *
from hdp_nuplan.model.module.dit import *

class DriftTransformer(nn.Module):
    """
    One-step conditional trajectory generator.
    Replaces diffusion DiT.
    """
    def __init__(
        self,
        route_encoder: nn.Module,
        depth: int,
        output_dim: int,
        hidden_dim: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        mlp_ratio: float = 4.0,
        future_length: int = 80,
        latent_dim: int = 4,
    ):
        super().__init__()

        self.route_encoder = route_encoder
        self.agent_embedding = nn.Embedding(future_length, hidden_dim)
        # self.ego_state_proj = nn.Linear(2, hidden_dim)
        # self.ego_state_proj = nn.Sequential(
        #     nn.Linear(2, hidden_dim),
        #     nn.LayerNorm(hidden_dim),
        #     nn.SiLU(),
        #     nn.Linear(hidden_dim, hidden_dim),
        # )
        # z -> hidden token
        self.preproj = Mlp(
            in_features=latent_dim,
            hidden_features=512,
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.
        )

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, heads, dropout, mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_dim, output_dim)

        # route condition projection
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def _forward_block_modes(
        self,
        block,
        x: torch.Tensor,                  # [B, G, T, H]
        cond: torch.Tensor,               # [B, N, H]
        y: torch.Tensor,                  # [B, H]
        cond_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        A-scheme:
        - temporal self-attention is independent for each anchor
        - scene cross-attention is shared across all anchors
        """
        B, G, T, H = x.shape

        # -------------------------------------------------
        # 1) adaLN parameters
        # -------------------------------------------------
        shift_msa, scale_msa, gate_msa, \
        shift_mca, scale_mca, gate_mca, \
        shift_mlp, scale_mlp, gate_mlp = block.adaLN_modulation(y).chunk(9, dim=-1)

        # -------------------------------------------------
        # 2) independent temporal self-attention
        #    [B, G, T, H] -> [B*G, T, H]
        # -------------------------------------------------
        x_self = x.reshape(B * G, T, H)

        shift_msa_g = shift_msa[:, None].expand(B, G, H).reshape(B * G, H)
        scale_msa_g = scale_msa[:, None].expand(B, G, H).reshape(B * G, H)
        gate_msa_g = gate_msa[:, None].expand(B, G, H).reshape(B * G, H)

        q_self = modulate(block.norm1(x_self), shift_msa_g, scale_msa_g)
        x_self = x_self + gate_msa_g.unsqueeze(1) * block.attn(
            q_self, q_self, q_self, need_weights=False
        )[0]

        x = x_self.reshape(B, G, T, H)

        # -------------------------------------------------
        # 3) shared scene cross-attention
        #    query: [B, G*T, H]
        #    key/value: [B, N, H]
        # -------------------------------------------------
        x_cross = x.reshape(B, G * T, H)

        q_cross = modulate(block.norm2(x_cross), shift_mca, scale_mca)
        x_cross = x_cross + gate_mca.unsqueeze(1) * block.cross_attn(
            q_cross,
            cond,
            cond,
            key_padding_mask=cond_padding_mask,
            need_weights=False,
        )[0]

        # -------------------------------------------------
        # 4) shared-condition MLP
        # -------------------------------------------------
        x_cross = x_cross + gate_mlp.unsqueeze(1) * block.mlp(
            modulate(block.norm3(x_cross), shift_mlp, scale_mlp)
        )

        x = x_cross.reshape(B, G, T, H)
        return x
    
    def forward_modes(
        self,
        z: torch.Tensor,                  # [B, G, T, 4]
        cross_c: torch.Tensor,             # [B, N, H]
        route_encoding: torch.Tensor,      # [B, H]
        cond_padding_mask: torch.Tensor = None,
    ):
        """
        Mode-aware forward without repeating scene condition.
        """
        B, G, T, _ = z.shape

        # [B, G, T, 4] -> [B, G, T, H]
        x = self.preproj(z)

        traj_pe = self.agent_embedding.weight[None, None, :T, :]  # [1, 1, T, H]
        x = x + traj_pe

        # route condition remains [B, H], not [B*G, H]
        y = self.cond_proj(route_encoding)

        for block in self.blocks:
            x = self._forward_block_modes(
                block=block,
                x=x,
                cond=cross_c,
                y=y,
                cond_padding_mask=cond_padding_mask,
            )

        # final layer still expects [B', T, H], so flatten only here
        x_flat = x.reshape(B * G, T, -1)
        y_flat = y[:, None].expand(B, G, -1).reshape(B * G, -1)
        return self.final_layer(x_flat, y_flat)


    def forward_features(self, z, cross_c, route_encoding, ego_current_states=None):
        """
        z:       [B, T, 4]
        cross_c: [B, N, D]
        """
        B, T, _ = z.shape

        x = self.preproj(z)
        x_embedding = self.agent_embedding.weight[None, :, :].expand(B, -1, -1) # (B, T, D) 
        # ego_state_embedding = self.ego_state_proj(ego_current_states)
        # ego_state_embedding = ego_state_embedding[:, None, :]
        x = x + x_embedding #+ ego_state_embedding

        # route_encoding = self.route_encoder(route_lanes)   # [B, D]
        y = self.cond_proj(route_encoding)                 # [B, D]
        # ego_cond = self.ego_state_proj(ego_current_states)
        # y = self.cond_proj(route_encoding) + 0.1 * ego_cond

        for block in self.blocks:
            x = block(x, cross_c, y)
        return x, y
    
    def forward(self, z, cross_c, route_lanes, ego_current_states=None):
        x, y = self.forward_features(z, cross_c, route_lanes, ego_current_states)
        return self.final_layer(x, y)                         # [B, T, 4]



class DriftTransformerSeg2(nn.Module):
    """
    Flow-style segment decoder:
    one segment -> one token
    [B, P, L, 4] --> [B, P, H] --> [B, P, L, 4]
    """
    def __init__(
        self,
        route_encoder: nn.Module,
        depth: int,
        action_len: int,
        action_overlap: int,
        num_segments: int,
        state_dim: int = 4,
        hidden_dim: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        mlp_ratio: float = 4.0,
        use_ego_cond: bool = False,
    ):
        super().__init__()

        self.route_encoder = route_encoder
        self.action_len = action_len
        self.action_overlap = action_overlap
        self.num_segments = num_segments
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.output_dim = action_len * state_dim
        self.use_ego_cond = use_ego_cond

        self.preproj = Mlp(
            in_features=self.output_dim,
            hidden_features=max(512, hidden_dim * 2),
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.,
        )

        if self.use_ego_cond:
            self.ego_state_proj = nn.Sequential(
                nn.Linear(2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.ego_state_proj = None

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, heads, dropout, mlp_ratio)
            for _ in range(depth)
        ])

        self.final_layer = FinalLayer(hidden_dim, self.output_dim)

        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        pe = build_segment_center_sincos_pe(
            num_segments=num_segments,
            hidden_dim=hidden_dim,
            action_len=action_len,
            action_overlap=action_overlap,
            device=torch.device("cpu"),
        )  # [1, P, H]
        self.register_buffer("segment_pe", pe, persistent=False)

    def _get_segment_pe(self, P: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.segment_pe.shape[1] >= P:
            pe = self.segment_pe[:, :P]
        else:
            pe = build_segment_center_sincos_pe(
                num_segments=P,
                hidden_dim=self.hidden_dim,
                action_len=self.action_len,
                action_overlap=self.action_overlap,
                device=device,
            )
        return pe.to(device=device, dtype=dtype)

    def forward_features(self, z_seg, cross_c, route_lanes, ego_current_states=None):
        """
        z_seg:   [B, P, L, 4]
        cross_c: [B, N, H]
        """
        B, P, L, D = z_seg.shape
        assert L == self.action_len, f"Expected action_len={self.action_len}, got {L}"
        assert D == self.state_dim, f"Expected state_dim={self.state_dim}, got {D}"

        z_flat = z_seg.reshape(B, P, -1)     # [B, P, L*4]
        x = self.preproj(z_flat)             # [B, P, H]
        x = x + self._get_segment_pe(P, x.device, x.dtype)

        route_encoding = self.route_encoder(route_lanes)   # [B, H]

        if self.use_ego_cond:
            assert ego_current_states is not None, "ego_current_states is required when use_ego_cond=True"
            ego_cond = self.ego_state_proj(ego_current_states)  # [B, H]
            y = self.cond_proj(route_encoding + 0.1 * ego_cond)
        else:
            y = self.cond_proj(route_encoding)

        for block in self.blocks:
            x = block(x, cross_c, y)   # [B, P, H]

        return x, y

    def decode_from_features(self, x, y):
        """
        x: [B, P, H]
        y: [B, H]
        return: [B, P, L, 4]
        """
        B, P, H = x.shape
        pred = self.final_layer(x, y)                         # [B, P, L*4]
        pred = pred.reshape(B, P, self.action_len, self.state_dim)
        return pred

    def forward(self, z_seg, cross_c, route_lanes, ego_current_states=None):
        x, y = self.forward_features(z_seg, cross_c, route_lanes, ego_current_states)
        pred = self.decode_from_features(x, y)
        return pred



class DriftTransformerSegJA(nn.Module):
    """
    Flow-style fusion embedded into Drift's segment generator:
      - segment tokenization
      - segment center positional encoding
      - route/cfg/ego conditioning
      - distance-biased joint attention over
            [agent/static tokens, lane tokens, ego segment tokens]
    """

    def __init__(
        self,
        route_encoder: nn.Module,
        depth: int,
        action_len: int,
        action_overlap: int,
        num_segments: int,
        state_dim: int = 4,
        hidden_dim: int = 192,
        heads: int = 6,
        dropout: float = 0.1,
        ff_mult: float = 4.0,
        enable_attn_dist: bool = True,
        token_num: int = 118,
        use_ego_cond: bool = False,
        use_cfg_cond: bool = True,
        use_post_fusion: bool = True
    ):
        super().__init__()

        self.route_encoder = route_encoder
        self.action_len = action_len
        self.action_overlap = action_overlap
        self.num_segments = num_segments
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.output_dim = action_len * state_dim
        self.use_ego_cond = use_ego_cond
        self.use_cfg_cond = use_cfg_cond
        self.use_post_fusion = use_post_fusion

        # [B, P, L*D] -> [B, P, H]
        self.preproj = Mlp(
            in_features=self.output_dim,
            hidden_features=max(hidden_dim * 2, 256),
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )

        # fixed Flow-style segment-center PE
        pe = build_segment_center_sincos_pe(
            num_segments=num_segments,
            hidden_dim=hidden_dim,
            action_len=action_len,
            action_overlap=action_overlap,
            device=torch.device("cpu"),
        )
        self.register_buffer("segment_pe", pe, persistent=False)

        self.cfg_embedding = nn.Embedding(2, hidden_dim) if use_cfg_cond else None

        self.ego_state_proj = (
            nn.Sequential(
                nn.Linear(2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if use_ego_cond
            else None
        )

        # unify global condition
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.blocks = nn.ModuleList(
            [
                DriftSegJointBlock(
                    hidden_dim=hidden_dim,
                    heads=heads,
                    dropout=dropout,
                    ff_mult=ff_mult,
                    enable_attn_dist=enable_attn_dist,
                    token_num=token_num,
                )
                for _ in range(depth)
            ]
        )
        if self.use_post_fusion:
            self.post_fusion = PostFusion(hidden_dim=hidden_dim, heads=heads, action_num=self.num_segments)

        # final ego token -> one whole segment
        self.final_layer = FinalLayer(hidden_dim, self.output_dim)

        self._init_weights()

    def _init_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        self.apply(_basic_init)

    def _get_segment_pe(self, P: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.segment_pe.shape[1] >= P:
            pe = self.segment_pe[:, :P]
        else:
            pe = build_segment_center_sincos_pe(
                num_segments=P,
                hidden_dim=self.hidden_dim,
                action_len=self.action_len,
                action_overlap=self.action_overlap,
                device=device,
            )
        return pe.to(device=device, dtype=dtype)

    def _prepare_attn_dist(
        self,
        token_dist: torch.Tensor,
        n_agent: int,
        n_lane: int,
        n_seg: int,
    ) -> torch.Tensor:
        """
        JAEncoder token_dist is organized as:
            [neighbors/static, lanes, ego_segments, pred_neighbor_loc]
        Here we only keep:
            [neighbors/static, lanes, ego_segments]
        """
        if token_dist is None:
            return None

        total_needed = n_agent + n_lane + n_seg
        cur = token_dist.shape[-1]

        if cur > total_needed:
            token_dist = token_dist[:, :total_needed, :total_needed]
        elif cur < total_needed:
            pad = total_needed - cur
            token_dist = F.pad(token_dist, (0, pad, 0, pad), mode="constant", value=0.0)

        return token_dist

    def _build_global_condition(
        self,
        encoder_outputs: dict,
        route_lanes: torch.Tensor = None,
        ego_current_states: torch.Tensor = None,
        cfg_flags: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        return y: [B, H]
        """
        if "routes_cond" in encoder_outputs and encoder_outputs["routes_cond"] is not None:
            route_cond = encoder_outputs["routes_cond"]
        else:
            if route_lanes is None:
                raise ValueError("route_lanes is required when encoder_outputs['routes_cond'] is absent.")
            route_cond = self.route_encoder(route_lanes)

        cond = route_cond

        if self.use_ego_cond and ego_current_states is not None:
            ego_cond = self.ego_state_proj(ego_current_states)
            cond = cond + 0.1 * ego_cond

        if self.use_cfg_cond:
            if cfg_flags is None:
                cfg_flags = torch.zeros(cond.shape[0], device=cond.device, dtype=torch.long)
            else:
                cfg_flags = cfg_flags.reshape(-1).long().to(cond.device)
            cond = cond + self.cfg_embedding(cfg_flags)

        y = self.cond_proj(cond)
        return y

    def forward(
        self,
        z_seg: torch.Tensor,              # [B, P, L, 4]
        encoder_outputs: dict,
        ego_current_states: torch.Tensor = None,  # [B, 2]
        route_lanes: torch.Tensor = None,
        cfg_flags: torch.Tensor = None,           # [B]
    ):
        B, P, L, D = z_seg.shape
        assert L == self.action_len, f"Expected action_len={self.action_len}, got {L}"
        assert D == self.state_dim, f"Expected state_dim={self.state_dim}, got {D}"

        # JAEncoder protocol:
        # encodings = (agent/static tokens, lane tokens)
        # masks     = (agent/static valid mask, lane valid mask)
        agent_tokens, lane_tokens = encoder_outputs["encodings"]
        agent_mask, lane_mask = encoder_outputs["masks"]   # valid=True
        token_dist = encoder_outputs.get("token_dist", None)

        # [B, P, L, D] -> [B, P, L*D] -> [B, P, H]
        z_flat = z_seg.reshape(B, P, -1)
        ego_tokens = self.preproj(z_flat)
        ego_tokens = ego_tokens + self._get_segment_pe(P, ego_tokens.device, ego_tokens.dtype)

        # route + ego + cfg
        y = self._build_global_condition(
            encoder_outputs=encoder_outputs,
            route_lanes=route_lanes,
            ego_current_states=ego_current_states,
            cfg_flags=cfg_flags,
        )

        # distance bias for joint attention
        token_dist = self._prepare_attn_dist(
            token_dist=token_dist,
            n_agent=agent_tokens.shape[1],
            n_lane=lane_tokens.shape[1],
            n_seg=P,
        )

        # separate adaLN/FFN per modality, shared joint attention over all tokens
        conds = (y, y, y)

        a, l, e = agent_tokens, lane_tokens, ego_tokens
        for block in self.blocks:
            a, l, e = block(
                a,
                l,
                e,
                conds=conds,
                masks=(agent_mask, lane_mask, None),
                attn_dist=token_dist,
            )
        
        if self.use_post_fusion:
            masks = (agent_mask, lane_mask, None)

            kv_token = torch.cat([a, l], dim=1)
            key_mapping_mask = torch.cat([masks[i] for i in range(len(masks)-1)], dim=1)

            e = self.post_fusion(e, kv_token, ~key_mapping_mask)

        pred = self.final_layer(e, y)  # [B, P, L*D]
        pred = pred.reshape(B, P, self.action_len, self.state_dim)
        return pred

class JADriftTransformer(nn.Module):
    """
    Full-trajectory drift backbone with Flow-style fusion:
      1) scene / ego use different conds
      2) DiT-style joint fusion
      3) post_fusion before final layer
    """

    def __init__(
        self,
        route_encoder: nn.Module,
        depth: int,
        output_dim: int,
        hidden_dim: int = 256,
        heads: int = 6,
        dropout: float = 0.1,
        mlp_ratio: float = 4.0,
        future_length: int = 80,
        latent_dim: int = 4,
        total_token: int = 512,
        use_ego_cond: bool = False,
        use_cfg_cond: bool = False,
        enable_attn_dist: bool = True,
    ):
        super().__init__()

        self.route_encoder = route_encoder
        self.hidden_dim = hidden_dim
        self.future_length = future_length
        self.use_ego_cond = use_ego_cond
        self.use_cfg_cond = use_cfg_cond
        self.enable_attn_dist = enable_attn_dist

        # ego token embedding
        self.agent_embedding = nn.Embedding(future_length, hidden_dim)

        self.preproj = Mlp(
            in_features=latent_dim,
            hidden_features=max(512, hidden_dim * 2),
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=0.0,
        )

        if self.use_cfg_cond:
            self.cfg_embedding = nn.Embedding(2, hidden_dim)
        else:
            self.cfg_embedding = None

        self.blocks = nn.ModuleList([
            DriftInteractionBlock(
                dim_modalities=(hidden_dim, hidden_dim, hidden_dim),
                dim_cond=hidden_dim,
                dim_head=max(hidden_dim // heads, 1),
                heads=heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                enable_attn_dist=enable_attn_dist,
                token_num=total_token,
            )
            for _ in range(depth)
        ])

        # Flow-style post fusion
        self.post_fusion = PostFusion(
            hidden_dim=hidden_dim,
            heads=heads,
            action_num=future_length,
            mlp_hidden_dim=max(256, hidden_dim),
            dropout=dropout,
        )

        self.final_layer = FinalLayer(hidden_dim, output_dim)

        self.cond_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # optional final norms, close to FlowPlannerDiT
        self.agent_out_norm = RMSNorm(hidden_dim)
        self.lane_out_norm = RMSNorm(hidden_dim)
        self.ego_out_norm = RMSNorm(hidden_dim)

    def _prepare_attn_dist(
        self,
        token_dist: torch.Tensor,
        n_agent: int,
        n_lane: int,
        n_ego: int,
    ):
        if token_dist is None:
            return None

        total_needed = n_agent + n_lane + n_ego
        cur = token_dist.shape[-1]

        if cur > total_needed:
            token_dist = token_dist[:, :total_needed, :total_needed]
        elif cur < total_needed:
            pad = total_needed - cur
            token_dist = F.pad(token_dist, (0, pad, 0, pad), mode="constant", value=0.0)

        return token_dist

    def _build_global_condition(self, cfg_flags=None, route_cond=None):
        cond = route_cond

        if self.use_cfg_cond:
            if cfg_flags is None:
                cfg_flags = torch.zeros(cond.shape[0], device=cond.device, dtype=torch.long)
            else:
                cfg_flags = cfg_flags.reshape(-1).long().to(cond.device)
            cond = cond + self.cfg_embedding(cfg_flags)

        return self.cond_proj(cond)

    def _normalize_encoder_ctx(self, encoder_ctx, B, device):
        if torch.is_tensor(encoder_ctx):
            agent_tokens = encoder_ctx
            agent_mask = torch.ones(B, agent_tokens.shape[1], device=device, dtype=torch.bool)
            lane_tokens = agent_tokens[:, :1].new_zeros(B, 1, agent_tokens.shape[-1])
            lane_mask = torch.zeros(B, 1, device=device, dtype=torch.bool)
            token_dist = None
            return agent_tokens, lane_tokens, agent_mask, lane_mask, token_dist

        if "encodings" in encoder_ctx:
            agent_tokens, lane_tokens = encoder_ctx["encodings"]
            agent_mask, lane_mask = encoder_ctx["masks"]   # valid=True
            token_dist = encoder_ctx.get("token_dist", None)
            return agent_tokens, lane_tokens, agent_mask, lane_mask, token_dist

        if "encoding" in encoder_ctx:
            agent_tokens = encoder_ctx["encoding"]
            agent_mask = torch.ones(B, agent_tokens.shape[1], device=device, dtype=torch.bool)
            lane_tokens = agent_tokens[:, :1].new_zeros(B, 1, agent_tokens.shape[-1])
            lane_mask = torch.zeros(B, 1, device=device, dtype=torch.bool)
            token_dist = None
            return agent_tokens, lane_tokens, agent_mask, lane_mask, token_dist

        raise KeyError("Unsupported encoder_ctx format.")

    def forward_features(
        self,
        z: torch.Tensor,                  # [B, T, 4]
        encoder_ctx,
        route_ctx,        # [B, P, V, D]
        ego_current_states: torch.Tensor = None,
        cfg_flags: torch.Tensor = None,
    ):
        B, T, _ = z.shape

        # ---------------------------------------
        # ego tokens + action encoding
        # ---------------------------------------
        traj_pe = self.agent_embedding.weight[None, :T, :]   # [1, T, D]
        x = self.preproj(z)
        x = x + traj_pe

        # ---------------------------------------
        # scene tokens
        # ---------------------------------------
        agent_tokens, lane_tokens, agent_mask, lane_mask, token_dist = \
            self._normalize_encoder_ctx(
                encoder_ctx,
                B=B,
                device=z.device,
            )

        ego_mask = torch.ones(B, T, device=z.device, dtype=torch.bool)

        attn_dist = self._prepare_attn_dist(
            token_dist,
            n_agent=agent_tokens.shape[1],
            n_lane=lane_tokens.shape[1],
            n_ego=T,
        ) if self.enable_attn_dist else None

        
        global_cond = self._build_global_condition(
            route_cond=route_ctx,
            cfg_flags=cfg_flags,
        )  # [B, D]

        scene_cond = global_cond.unsqueeze(1)                # [B, 1, D]
        ego_cond = scene_cond + traj_pe.expand(B, T, -1)     # [B, T, D]

        modality_conds = (
            scene_cond,   # agent/static
            scene_cond,   # lane
            ego_cond,     # ego trajectory
        )

        for block in self.blocks:
            agent_tokens, lane_tokens, x = block(
                modality_tokens=(agent_tokens, lane_tokens, x),
                modality_masks=(agent_mask, lane_mask, ego_mask),
                modality_conds=modality_conds,
                attn_dist=attn_dist,
            )

        # FlowPlannerDiT style output norm
        agent_tokens = self.agent_out_norm(agent_tokens)
        lane_tokens = self.lane_out_norm(lane_tokens)
        x = self.ego_out_norm(x)

        # ---------------------------------------
        # Flow-style post fusion
        # ---------------------------------------
        kv_token = torch.cat([agent_tokens, lane_tokens], dim=1)
        kv_mask = torch.cat([agent_mask, lane_mask], dim=1)   # valid=True

        x = self.post_fusion(x, kv_token, kv_mask)

        return x, global_cond

    def forward(
        self,
        z: torch.Tensor,
        encoder_ctx,
        route_ctx: torch.Tensor,
        ego_current_states: torch.Tensor = None,
        cfg_flags: torch.Tensor = None,
    ):
        x, y = self.forward_features(
            z=z,
            encoder_ctx=encoder_ctx,
            route_ctx=route_ctx,
            ego_current_states=ego_current_states,
            cfg_flags=cfg_flags,
        )
        return self.final_layer(x, y)
