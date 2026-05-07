from mpmath.libmp.libmpc import negative_rnd
import torch
import torch.nn as nn
from timm.models.layers import Mlp
from timm.layers import DropPath

from hdp_nuplan.model.module.mixer import MixerBlock
from hdp_nuplan.model.module.utils import *

class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.hidden_dim = config.hidden_dim
        self.neighbor_pred_num = int(getattr(config, "neighbor_pred_num", 0))
        self.enable_attn_dist = bool(getattr(config, "enable_attn_dist", False))

        self.token_num = config.agent_num + config.static_objects_num + config.lane_num

        self.neighbor_encoder = AgentFusionEncoder(config.time_len, drop_path_rate=config.encoder_drop_path_rate, hidden_dim=config.hidden_dim, depth=config.encoder_depth)
        self.static_encoder = StaticFusionEncoder(config.static_objects_state_dim, drop_path_rate=config.encoder_drop_path_rate, hidden_dim=config.hidden_dim)
        self.lane_encoder = LaneFusionEncoder(config.lane_len, drop_path_rate=config.encoder_drop_path_rate, hidden_dim=config.hidden_dim, depth=config.encoder_depth)
    
        self.fusion = FusionEncoder(
            hidden_dim=config.hidden_dim, 
            num_heads=config.num_heads, 
            drop_path_rate=config.encoder_drop_path_rate, 
            depth=config.encoder_depth, 
            device=config.device
        )
        self.attn_dist_scale = float(getattr(config, "attn_dist_scale", 20.0))
        self.attn_dist_clip = float(getattr(config, "attn_dist_clip", 5.0))

        # position embedding encode x, y, cos, sin, type
        self.pos_emb = nn.Linear(7, config.hidden_dim)

    def forward(self, inputs):

        encoder_outputs = {}

        # agents
        neighbors = inputs['neighbor_agents_past']

        # static objects
        static = inputs['static_objects']

        # vector maps
        lanes = inputs['lanes']
        lanes_speed_limit = inputs['lanes_speed_limit']
        lanes_has_speed_limit = inputs['lanes_has_speed_limit']

        B = neighbors.shape[0]

        encoding_neighbors, neighbors_mask, neighbor_pos = self.neighbor_encoder(neighbors)
        encoding_static, static_mask, static_pos = self.static_encoder(static)
        encoding_lanes, lanes_mask, lane_pos = self.lane_encoder(lanes, lanes_speed_limit, lanes_has_speed_limit)

        encoding_input = torch.cat([encoding_neighbors, encoding_static, encoding_lanes], dim=1)

        encoding_pos = torch.cat([neighbor_pos, static_pos, lane_pos], dim=1).view(B * self.token_num, -1)
        encoding_mask = torch.cat([neighbors_mask, static_mask, lanes_mask], dim=1).view(-1)
        encoding_pos = self.pos_emb(encoding_pos[~encoding_mask])
        encoding_pos_result = torch.zeros((B * self.token_num, self.hidden_dim), device=encoding_pos.device)
        encoding_pos_result[~encoding_mask] = encoding_pos  # Fill in valid parts
        
        if self.enable_attn_dist:
            encoding_mask_2d = torch.cat([neighbors_mask, static_mask, lanes_mask],dim=1,)  # [B, N_scene], True means invalid
            scene_loc_raw = inputs.get("_scene_loc_raw", None)
            if scene_loc_raw is not None:
                scene_loc = scene_loc_raw.to(device=neighbors.device, dtype=neighbors.dtype)
            else:
                lanes_loc = lanes[:, :, int(self.lane_encoder._lane_len / 2), :2].clone()
                static_loc = static[:, :, :2].clone()
                neighbors_loc = neighbors[:, :, -1, :2].clone()
                scene_loc = torch.cat([neighbors_loc, static_loc, lanes_loc], dim=1)

            encoder_outputs["scene_loc"] = scene_loc
            encoder_outputs["encoding_mask"] = encoding_mask_2d
            ego_loc = torch.tensor([-0.5, 0.0],device=neighbors.device, dtype=scene_loc.dtype,).view(1, 1, 2).expand(B, 1, 2)
            cross_attn_dist = torch.cdist(ego_loc, scene_loc, p=2,)  # [B, 1, N_scene]
            if self.attn_dist_scale > 0:
                cross_attn_dist = cross_attn_dist / self.attn_dist_scale
            if self.attn_dist_clip > 0:
                cross_attn_dist = cross_attn_dist.clamp(max=self.attn_dist_clip)
            cross_attn_dist = cross_attn_dist.masked_fill(encoding_mask_2d[:, None, :], self.attn_dist_clip,)
            encoder_outputs["cross_attn_dist"] = cross_attn_dist

        encoding_input = encoding_input + encoding_pos_result.view(B, self.token_num, -1)

        encoder_outputs['encoding'] = self.fusion(encoding_input, encoding_mask.view(B, self.token_num))

        return encoder_outputs

class JAEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.hidden_dim = config.hidden_dim
        self.token_num = config.agent_num + config.static_objects_num + config.lane_num
        self.neighbor_pred_num = getattr(config, "neighbor_pred_num", 10)
        self.seg = getattr(config, "is_seg_decoder", False)
        if self.seg:
            self.segment_starts = build_segment_starts(
                future_len=getattr(config, "future_len", 80),
                action_len=getattr(config, "action_len", 20),
                action_overlap=getattr(config, "action_overlap", 10),
            )
            self.action_num = len(self.segment_starts)   
        else:
            self.action_num =  1
        
        self.neighbor_encoder = AgentFusionEncoder(
            config.time_len,
            drop_path_rate=config.encoder_drop_path_rate,
            hidden_dim=config.hidden_dim,
            depth=config.encoder_depth,
        )

        self.static_encoder = StaticFusionEncoder(
            config.static_objects_state_dim,
            drop_path_rate=config.encoder_drop_path_rate,
            hidden_dim=config.hidden_dim,
        )
        self.lane_encoder = LaneFusionEncoder(
            config.lane_len,
            drop_path_rate=config.encoder_drop_path_rate,
            hidden_dim=config.hidden_dim,
            depth=config.encoder_depth,
        )
        self.ego_loc =  None
        # same as drift encoder / JAEncoder
        self.pos_emb = nn.Linear(7, config.hidden_dim)

    def _encoding_process(self, encoding, mask, pos, B):
        token_num = encoding.shape[1]

        pos = pos.view(B * token_num, -1).type(torch.float32)
        mask = mask.view(-1)

        encoding_pos = self.pos_emb(pos[~mask])
        encoding_pos_result = torch.zeros(
            (B * token_num, self.hidden_dim),
            device=encoding_pos.device,
        )
        encoding_pos_result[~mask] = encoding_pos

        encoding = encoding + encoding_pos_result.view(B, token_num, -1)
        return encoding

    def forward(self, inputs):
        # -------------------------
        # inputs (same as drift encoder)
        # -------------------------
        neighbors = inputs["neighbor_agents_past"]
        static = inputs["static_objects"]
        lanes = inputs["lanes"]
        lanes_speed_limit = inputs["lanes_speed_limit"]
        lanes_has_speed_limit = inputs["lanes_has_speed_limit"]

        B = neighbors.shape[0]

        # -------------------------
        # encode each modality
        # -------------------------
        encoding_neighbors, neighbors_mask, neighbor_pos = self.neighbor_encoder(neighbors)
        encoding_static, static_mask, static_pos = self.static_encoder(static)
        encoding_lanes, lanes_mask, lane_pos = self.lane_encoder(
            lanes,
            lanes_speed_limit,
            lanes_has_speed_limit,
        )

        neighbors_encoding = self._encoding_process(
            encoding_neighbors, neighbors_mask, neighbor_pos, B
        )
        static_encoding = self._encoding_process(
            encoding_static, static_mask, static_pos, B
        )
        lanes_encoding = self._encoding_process(
            encoding_lanes, lanes_mask, lane_pos, B
        )

        lanes_loc = lanes[:, :, int(self.lane_encoder._lane_len / 2), :2].clone()
        static_loc = static[:, :, :2].clone()
        neighbors_loc = neighbors[:, :, -1, :2].clone()

        if self.ego_loc is None:
            self.ego_loc = torch.tensor([-0.5, 0],device=lanes_loc.device)[None, None, :].repeat(B, self.action_num, 1)
        pred_neighbor_loc = neighbors[:, :self.neighbor_pred_num, -1, :2].clone()
        all_loc = torch.cat([neighbors_loc, static_loc, lanes_loc, self.ego_loc, pred_neighbor_loc], dim=-2)
        token_dist = torch.norm(all_loc[:, None, :, :] - all_loc[:, :, None, :], dim=-1)
    
        encoder_outputs = {
            "encodings": (
                torch.cat([neighbors_encoding, static_encoding], dim=1),   # [B, N_agent_static, H]
                lanes_encoding,                                            # [B, N_lane, H]
            ),
            "masks": (
                ~torch.cat([neighbors_mask, static_mask], dim=1),          # valid=True
                ~lanes_mask,                                               # valid=True
            ),
            "token_dist": token_dist,                                      # [B, N_scene, N_scene]
        }

        return encoder_outputs

class JASegEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.hidden_dim = config.hidden_dim

        self.token_num = config.agent_num + config.static_objects_num + config.lane_num

        self.neighbor_encoder = AgentFusionEncoder(config.time_len, drop_path_rate=config.encoder_drop_path_rate, hidden_dim=config.hidden_dim, depth=config.encoder_depth)
        self.static_encoder = StaticFusionEncoder(config.static_objects_state_dim, drop_path_rate=config.encoder_drop_path_rate, hidden_dim=config.hidden_dim)
        self.lane_encoder = LaneFusionEncoder(config.lane_len, drop_path_rate=config.encoder_drop_path_rate, hidden_dim=config.hidden_dim, depth=config.encoder_depth)
        self.neighbor_pred_num = getattr(config, "neighbor_pred_num", 10)

        # position embedding encode x, y, cos, sin, type
        self.pos_emb = nn.Linear(7, config.hidden_dim)

        self.segment_starts = build_segment_starts(
            future_len=getattr(config, "future_len", 80),
            action_len=getattr(config, "action_len", 20),
            action_overlap=getattr(config, "action_overlap", 10),
        )
        self.num_segments = len(self.segment_starts)    

    def forward(self, inputs):
        encoder_outputs = {}

        # agents
        neighbors = inputs['neighbor_agents_past']

        # static objects
        static = inputs['static_objects']

        # vector maps
        lanes = inputs['lanes']
        lanes_speed_limit = inputs['lanes_speed_limit']
        lanes_has_speed_limit = inputs['lanes_has_speed_limit']

        B = neighbors.shape[0]


        # agents / static / lanes
        encoding_neighbors, neighbors_mask, neighbor_pos = self.neighbor_encoder(neighbors)
        encoding_static, static_mask, static_pos = self.static_encoder(static)
        encoding_lanes, lanes_mask, lane_pos = self.lane_encoder(
            lanes, lanes_speed_limit, lanes_has_speed_limit
        )

        lanes_loc = lanes[:, :, int(self.lane_encoder._lane_len / 2), :2].clone()
        static_loc = static[:, :, :2].clone()
        neighbors_loc = neighbors[:, :, -1, :2].clone()
        ego_loc = torch.tensor([-0.5, 0], device=neighbors.device)[None, None, :].repeat(B, self.num_segments, 1)
        pred_neighbor_loc = neighbors[:, :self.neighbor_pred_num, -1, :2].clone()
        all_loc = torch.cat([neighbors_loc, static_loc, lanes_loc, ego_loc, pred_neighbor_loc], dim=-2)
        token_dist = torch.norm(all_loc[:, None, :, :] - all_loc[:, :, None, :], dim=-1)

        def encoding_process(encoding, mask, pos):
            token_num = encoding.shape[1]
            pos = pos.view(B * token_num, -1).type(torch.float32)
            mask = mask.view(-1)
            encoding_pos = self.pos_emb(pos[~mask])
            encoding_pos_result = torch.zeros((B * token_num, self.hidden_dim), device=encoding_pos.device)
            encoding_pos_result[~mask] = encoding_pos
            encoding = encoding + encoding_pos_result.view(B, token_num, -1)
            return encoding
        
        neighbors_encoding = encoding_process(encoding_neighbors, neighbors_mask, neighbor_pos)
        static_encoding = encoding_process(encoding_static, static_mask, static_pos)
        lanes_encoding = encoding_process(encoding_lanes, lanes_mask, lane_pos)

        # routes_cond = self.route_encoder(routes)
    
        encoder_outputs = {
            "encodings": (
                torch.cat([neighbors_encoding, static_encoding], dim=1),   # [B, N_agent_static, H]
                lanes_encoding,                                            # [B, N_lane, H]
            ),
            "masks": (
                ~torch.cat([neighbors_mask, static_mask], dim=1),          # valid=True
                ~lanes_mask,                                               # valid=True
            ),
            # "routes_cond": routes_cond,                                 # [B, H]
            "token_dist": token_dist,                                      # [B, N_total, N_total]
        }

        return encoder_outputs


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim=192, heads=6, dropout=0.1, mlp_ratio=4.0):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)

        self.drop_path = DropPath(dropout) if dropout > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=nn.GELU, drop=dropout)

    def forward(self, x, mask):
        x = x + self.drop_path(self.attn(self.norm1(x), x, x, key_padding_mask=mask)[0])
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class AgentFusionEncoder(nn.Module):
    def __init__(self, time_len, drop_path_rate=0.3, hidden_dim=192, depth=3, tokens_mlp_dim=64, channels_mlp_dim=128):
        super().__init__()

        self._hidden_dim = hidden_dim
        self._channel = channels_mlp_dim

        self.type_emb = nn.Linear(3, channels_mlp_dim)

        self.channel_pre_project = Mlp(in_features=8+1, hidden_features=channels_mlp_dim, out_features=channels_mlp_dim, act_layer=nn.GELU, drop=0.)
        self.token_pre_project = Mlp(in_features=time_len, hidden_features=tokens_mlp_dim, out_features=tokens_mlp_dim, act_layer=nn.GELU, drop=0.)

        self.blocks = nn.ModuleList([MixerBlock(tokens_mlp_dim, channels_mlp_dim, drop_path_rate) for i in range(depth)])

        self.norm = nn.LayerNorm(channels_mlp_dim)
        self.emb_project = Mlp(in_features=channels_mlp_dim, hidden_features=hidden_dim, out_features=hidden_dim, act_layer=nn.GELU, drop=drop_path_rate)


    def forward(self, x):
        '''
        x: B, P, V, D (x, y, cos, sin, vx, vy, w, l, type(3))
        '''
        neighbor_type = x[:, :, -1, 8:]
        x = x[..., :8]

        pos = x[:, :, -1, :7].clone() # x, y, cos, sin
        # neighbor: [1,0,0]
        pos[..., -3:] = 0.0
        pos[..., -3] = 1.0
        
        B, P, V, _ = x.shape
        mask_v = torch.sum(torch.ne(x[..., :8], 0), dim=-1).to(x.device) == 0
        mask_p = torch.sum(~mask_v, dim=-1) == 0
        x = torch.cat([x, (~mask_v).float().unsqueeze(-1)], dim=-1)
        x = x.view(B * P, V, -1)

        valid_indices = ~mask_p.view(-1) 
        x = x[valid_indices] 

        x = self.channel_pre_project(x)
        x = x.permute(0, 2, 1)
        x = self.token_pre_project(x)
        x = x.permute(0, 2, 1)
        for block in self.blocks:
            x = block(x)  

        # pooling
        x = torch.mean(x, dim=1)

        neighbor_type = neighbor_type.view(B * P, -1)
        neighbor_type = neighbor_type[valid_indices]
        type_embedding = self.type_emb(neighbor_type)  # Type embedding for valid data
        x = x + type_embedding

        x = self.emb_project(self.norm(x))

        x_result = torch.zeros((B * P, x.shape[-1]), device=x.device)
        x_result[valid_indices] = x  # Fill in valid parts
        
        return x_result.view(B, P, -1) , mask_p.reshape(B, -1), pos.view(B, P, -1)

    
class StaticFusionEncoder(nn.Module):
    def __init__(self, dim, drop_path_rate=0.3, hidden_dim=192, device='cuda'):
        super().__init__()

        self._hidden_dim = hidden_dim

        self.projection = Mlp(in_features=dim, hidden_features=hidden_dim, out_features=hidden_dim, act_layer=nn.GELU, drop=drop_path_rate)

    def forward(self, x):
        '''
        x: B, P, D (x, y, cos, sin, w, l, type(4))
        ''' 
        B, P, _ = x.shape

        pos = x[:, :, :7].clone() # x, y, cos, sin
        # static: [0,1,0]
        pos[..., -3:] = 0.0
        pos[..., -2] = 1.0

        x_result = torch.zeros((B * P, self._hidden_dim), device=x.device)

        mask_p = torch.sum(torch.ne(x[..., :10], 0), dim=-1).to(x.device) == 0

        valid_indices = ~mask_p.view(-1) 

        if valid_indices.sum() > 0:
            x = x.view(B * P, -1)
            x = x[valid_indices]
            x = self.projection(x)
            x_result[valid_indices] = x

        return x_result.view(B, P, -1), mask_p.view(B, P), pos.view(B, P, -1)
    

class LaneFusionEncoder(nn.Module):
    def __init__(self, lane_len, drop_path_rate=0.3, hidden_dim=192, depth=3, tokens_mlp_dim=64, channels_mlp_dim=128):
        super().__init__()

        self._lane_len = lane_len
        self._channel = channels_mlp_dim

        self.speed_limit_emb = nn.Linear(1, channels_mlp_dim)
        self.unknown_speed_emb = nn.Embedding(1, channels_mlp_dim)
        self.traffic_emb = nn.Linear(4, channels_mlp_dim)

        self.channel_pre_project = Mlp(in_features=8, hidden_features=channels_mlp_dim, out_features=channels_mlp_dim, act_layer=nn.GELU, drop=0.)
        self.token_pre_project = Mlp(in_features=lane_len, hidden_features=tokens_mlp_dim, out_features=tokens_mlp_dim, act_layer=nn.GELU, drop=0.)

        self.blocks = nn.ModuleList([MixerBlock(tokens_mlp_dim, channels_mlp_dim, drop_path_rate) for i in range(depth)])

        self.norm = nn.LayerNorm(channels_mlp_dim)
        self.emb_project = Mlp(in_features=channels_mlp_dim, hidden_features=hidden_dim, out_features=hidden_dim, act_layer=nn.GELU, drop=drop_path_rate)

    def forward(self, x, speed_limit, has_speed_limit):
        '''
        x: B, P, V, D (x, y, x'-x, y'-y, x_left-x, y_left-y, x_right-x, y_right-y, traffic(4))
        speed_limit: B, P, 1
        has_speed_limit: B, P, 1
        '''
        traffic = x[:, :, 0, 8:]
        x = x[..., :8]

        pos = x[:, :, int(self._lane_len / 2), :7].clone() # x, y, x'-x, y'-y
        heading = torch.atan2(pos[..., 3], pos[..., 2])
        pos[..., 2] = torch.cos(heading)
        pos[..., 3] = torch.sin(heading)
        # lane: [0,0,1]
        pos[..., -3:] = 0.0
        pos[..., -1] = 1.0

        B, P, V, _ = x.shape
        mask_v = torch.sum(torch.ne(x[..., :8], 0), dim=-1).to(x.device) == 0
        mask_p = torch.sum(~mask_v, dim=-1) == 0
        x = x.view(B * P, V, -1)

        valid_indices = ~mask_p.view(-1) 
        x = x[valid_indices] 

        x = self.channel_pre_project(x)
        x = x.permute(0, 2, 1)
        x = self.token_pre_project(x)
        x = x.permute(0, 2, 1)
        for block in self.blocks:
            x = block(x)  

        x = torch.mean(x, dim=1)

        # # Reshape speed_limit and traffic to match flattened dimensions
        # speed_limit = speed_limit.view(B * P, 1)
        # has_speed_limit = has_speed_limit.view(B * P, 1)
        # traffic = traffic.view(B * P, -1)

        # # Apply embedding directly to valid speed limit data
        # has_speed_limit = has_speed_limit[valid_indices].squeeze(-1)
        # speed_limit = speed_limit[valid_indices].squeeze(-1)
        # speed_limit_embedding = torch.zeros((speed_limit.shape[0], self._channel), device=x.device)

        # if has_speed_limit.sum() > 0:
        #     speed_limit_with_limit = self.speed_limit_emb(speed_limit[has_speed_limit].unsqueeze(-1))
        #     speed_limit_embedding[has_speed_limit] = speed_limit_with_limit

        # if (~has_speed_limit).sum() > 0:
        #     speed_limit_no_limit = self.unknown_speed_emb.weight.expand(
        #         (~has_speed_limit).sum().item(), -1
        #     )
        #     speed_limit_embedding[~has_speed_limit] = speed_limit_no_limit

        # # Process traffic lights directly for valid positions
        # traffic = traffic[valid_indices]
        # traffic_light_embedding = self.traffic_emb(traffic)  # Traffic light embedding for valid data


        # x = x + speed_limit_embedding + traffic_light_embedding
        # x = self.emb_project(self.norm(x))

        has_speed_limit = has_speed_limit.view(B * P, 1)[valid_indices].squeeze(-1).bool()   # [N]
        speed_limit = speed_limit.view(B * P, 1)[valid_indices].float()                       # [N, 1]
        traffic = traffic.view(B * P, -1)[valid_indices]

        # always build both branches, then select by mask
        speed_limit_with_limit = self.speed_limit_emb(speed_limit)                            # [N, C]

        unknown_ids = torch.zeros(
            speed_limit.shape[0], dtype=torch.long, device=x.device
        )
        speed_limit_no_limit = self.unknown_speed_emb(unknown_ids)                            # [N, C]

        mask = has_speed_limit.unsqueeze(-1)                                                  # [N, 1]
        speed_limit_embedding = torch.where(mask, speed_limit_with_limit, speed_limit_no_limit)

        traffic_light_embedding = self.traffic_emb(traffic)

        x = x + speed_limit_embedding + traffic_light_embedding
        x = self.emb_project(self.norm(x))

        x_result = torch.zeros((B * P, x.shape[-1]), device=x.device)
        x_result[valid_indices] = x  # Fill in valid parts
        
        return x_result.view(B, P, -1) , mask_p.reshape(B, -1), pos.view(B, P, -1)


class FusionEncoder(nn.Module):
    def __init__(self, hidden_dim=192, num_heads=6, drop_path_rate=0.3, depth=3, device='cuda'):
        super().__init__()

        dpr = drop_path_rate

        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(hidden_dim, num_heads, dropout=dpr) for i in range(depth)]
        )

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, mask):

        mask[:, 0] = False

        for b in self.blocks:
            x = b(x, mask)

        return self.norm(x)