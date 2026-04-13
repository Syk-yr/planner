import math
import torch
import torch.nn as nn
from timm.models.layers import Mlp,DropPath
from torch import Tensor
from torch import nn, einsum
import torch.nn.functional as F
from torch.nn import Module, ModuleList

from einops import pack, unpack
from einops.layers.torch import Rearrange

def modulate(x, shift, scale, only_first=False):
    if only_first:
        x_first, x_rest = x[:, :1], x[:, 1:]
        x = torch.cat([x_first * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), x_rest], dim=1)
    else:
        x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    return x


def scale(x, scale, only_first=False):
    if only_first:
        x_first, x_rest = x[:, :1], x[:, 1:]
        x = torch.cat([x_first * (1 + scale.unsqueeze(1)), x_rest], dim=1)
    else:
        x = x * (1 + scale.unsqueeze(1))

    return x


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb
    

class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, dim=192, heads=6, dropout=0.1, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, num_heads=heads, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        mlp_hidden_dim = int(dim * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0.1)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 9 * dim, bias=True)
        )


    def forward(self, x, cond, y, cond_padding_mask=None):
        shift_msa, scale_msa, gate_msa, shift_mca, scale_mca, gate_mca, shift_mlp, scale_mlp, gate_mlp \
            = self.adaLN_modulation(y).chunk(9, dim=-1)
        modulated_x = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulated_x, modulated_x, modulated_x)[0]
        x = x + gate_mca.unsqueeze(1) * self.cross_attn(modulate(self.norm2(x), shift_mca, scale_mca), cond, cond, key_padding_mask=cond_padding_mask)[0]
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm3(x), shift_mlp, scale_mlp))
        return x

    
class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, output_size):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size)
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 4, bias=True),
            nn.GELU(approximate="tanh"),
            nn.LayerNorm(hidden_size * 4),
            nn.Linear(hidden_size * 4, output_size, bias=True)
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, y):
        B, P, _ = x.shape
        
        shift, scale = self.adaLN_modulation(y).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.proj(x)
        return x


def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def softclamp(t, value):
    return (t / value).tanh() * value

class BiasedAttention(Module):
    def __init__(
        self,
        dropout = 0.,
    ):
        super().__init__()
        # dropouts
        self.dropout = dropout
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        *,
        q, k, v,
        mask = None,
        taus = None,
        attn_bias = None,
    ):
        D = q.shape[-1]

        sim = einsum('bhid, bhjd -> bhij', q, k) / (D**0.5)

        if mask is not None:
            mask = mask[:, None, None, :]
            sim = sim.masked_fill(~mask, -torch.finfo(sim.dtype).max)

        if attn_bias is not None  and taus is not None:
            attn_bias = taus * attn_bias.unsqueeze(-1) # (B, token_num, token_num, heads)
            attn_bias = attn_bias.permute(0, 3, 1, 2) 
            sim = sim - attn_bias # (B, heads, token_num, token_num)

        attn = F.softmax(sim, dim=-1, dtype=torch.float32)
        attn = attn.type(sim.dtype)
        attn = self.attn_dropout(attn)
        out = einsum('bhij, bhjd -> bhid', attn, v)

        return out

class JointAttention(Module):
    def __init__(
        self,
        dim_inputs: tuple[int, ...],
        dim_head = 64,
        heads = 8,
        enable_attn_dist = False,
        token_num = 118,
        attend_kwargs: dict = dict(),
    ):
        super().__init__()
        """
        Global attention of inputs features.
        Reference implementation: https://github.com/lucidrains/mmdit
        """

        dim_inner = dim_head * heads

        num_inputs = len(dim_inputs)
        self.num_inputs = num_inputs

        self.in_proj = ModuleList([nn.Linear(dim_input, dim_inner * 3, bias = False) for dim_input in dim_inputs])

        self.split_heads = Rearrange('b n (qkv h d) -> qkv b h n d', h = heads, qkv = 3)

        self.attend = BiasedAttention(
            **attend_kwargs
        )

        self.merge_heads = Rearrange('b h n d -> b n (h d)')

        self.out_proj = ModuleList([nn.Linear(dim_inner, dim_input, bias = False) for dim_input in dim_inputs])

        self.token_num = token_num

        if enable_attn_dist:
            self.gen_taus = nn.Linear(dim_head * heads, self.token_num * heads)
        else:
            self.gen_taus = None

        self.register_buffer('dummy', torch.tensor(0), persistent = False)

    def forward(
        self,
        inputs: tuple[Tensor],
        masks: tuple[Tensor | None] | None = None,
        attn_dist = None,
    ):

        device = self.dummy.device

        B = inputs[0].shape[0]

        assert len(inputs) == self.num_inputs

        masks = default(masks, (None,) * self.num_inputs)

        all_qkvs = []
        all_masks = []

        for x, mask, to_qkv in zip(inputs, masks, self.in_proj):

            qkv = to_qkv(x)
            qkv = self.split_heads(qkv)
            all_qkvs.append(qkv)

            if not exists(mask):
                mask = torch.ones(x.shape[:2], device = device, dtype = torch.bool)
            all_masks.append(mask)

        all_qkvs, packed_shape = pack(all_qkvs, 'qkv b h * d')
        all_masks, _ = pack(all_masks, 'b *')

        q, k, v = all_qkvs
        
        taus = None if self.gen_taus is None else self.gen_taus(q.reshape(B, self.token_num, -1)).reshape(B, self.token_num, self.token_num, -1)

        outs = self.attend(q=q, k=k, v=v, mask=all_masks, taus=taus, attn_bias=attn_dist)

        # merge heads and then separate by modality for combine heads projection

        outs = self.merge_heads(outs)
        outs = unpack(outs, packed_shape, 'b * d')

        # separate combination of heads for each modality

        all_outs = []

        for out, to_out in zip(outs, self.out_proj):
            out = to_out(out)
            all_outs.append(out)

        return tuple(all_outs)



class AdaptiveLayerNorm(nn.Module):
    def __init__(self, dim, dim_cond):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.to_gamma_beta = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim_cond, dim * 2)
        )

    def forward(self, x, cond):
        gamma, beta = self.to_gamma_beta(cond).chunk(2, dim=-1)
        return self.norm(x) * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.1):
        super().__init__()
        hidden = int(dim * mult)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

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

class PostFusion(nn.Module):
    def __init__(self, hidden_dim, heads, action_num, mlp_hidden_dim=256, dropout=0.1):
        '''
        Further fusing the tokens after MMDiT.
        '''
        super().__init__()
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.action_num = action_num
        self.attend = SelfAttentionBlock(dim=hidden_dim, heads=heads)
        self.mlp = Mlp(in_features=hidden_dim, hidden_features=mlp_hidden_dim, act_layer=nn.GELU, drop=dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x_token, kv_token, kv_mask):
        total_token = torch.cat([kv_token, x_token], dim=1)

        total_mask = torch.cat([kv_mask, torch.ones_like(kv_mask[:, :self.action_num], dtype=bool, device=kv_mask.device)], dim=-1)
        fused_token = self.attend(total_token, ~total_mask)
        pooled_token = fused_token.mean(dim=1)[:, None, :]
        x_token = x_token + self.mlp(self.norm(pooled_token))
        return x_token


class DriftSegJointBlock(nn.Module):
    def __init__(self, hidden_dim=192, heads=6, dropout=0.1, ff_mult=4, enable_attn_dist=False, token_num=118):
        super().__init__()

        self.attn_layernorms = nn.ModuleList([
            AdaptiveLayerNorm(hidden_dim, hidden_dim),  # agent/static
            AdaptiveLayerNorm(hidden_dim, hidden_dim),  # lane
            AdaptiveLayerNorm(hidden_dim, hidden_dim),  # ego segment
        ])

        self.joint_attn = JointAttention(
            dim_inputs=(hidden_dim, hidden_dim, hidden_dim),
            dim_head=hidden_dim // heads,
            heads=heads,
            enable_attn_dist=enable_attn_dist,
            token_num=token_num,
        )

        self.ff_layernorms = nn.ModuleList([
            AdaptiveLayerNorm(hidden_dim, hidden_dim),
            AdaptiveLayerNorm(hidden_dim, hidden_dim),
            AdaptiveLayerNorm(hidden_dim, hidden_dim),
        ])

        self.feedforwards = nn.ModuleList([
            FeedForward(hidden_dim, mult=ff_mult, dropout=dropout),
            FeedForward(hidden_dim, mult=ff_mult, dropout=dropout),
            FeedForward(hidden_dim, mult=ff_mult, dropout=dropout),
        ])

        self.gates = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 2)),
            nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 2)),
            nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 2)),
        ])

        for g in self.gates:
            nn.init.zeros_(g[-1].weight)
            nn.init.constant_(g[-1].bias, 1.0)

    def forward(self, agent_tokens, lane_tokens, ego_tokens, conds, masks=None, attn_dist=None):
        modality_tokens = [agent_tokens, lane_tokens, ego_tokens]

        attn_gammas = []
        ff_gammas = []
        for gate_proj, cond in zip(self.gates, conds):
            g_attn, g_ff = gate_proj(cond).chunk(2, dim=-1)
            attn_gammas.append(g_attn)
            ff_gammas.append(g_ff)

        res = [t for t in modality_tokens]
        attn_in = [ln(t, cond) for ln, t, cond in zip(self.attn_layernorms, modality_tokens, conds)]
        attn_out = self.joint_attn(inputs=tuple(attn_in), masks=masks, attn_dist=attn_dist)
        modality_tokens = [r + o * g.unsqueeze(1) for r, o, g in zip(res, attn_out, attn_gammas)]

        res = [t for t in modality_tokens]
        ff_in = [ln(t, cond) for ln, t, cond in zip(self.ff_layernorms, modality_tokens, conds)]
        ff_out = [ff(t) for ff, t in zip(self.feedforwards, ff_in)]
        modality_tokens = [r + o * g.unsqueeze(1) for r, o, g in zip(res, ff_out, ff_gammas)]

        return tuple(modality_tokens)
    
from hdp_nuplan.model.module.mixer import MixerBlock
class RouteEncoder(nn.Module):
    def __init__(self, route_num, lane_len, drop_path_rate=0.3, hidden_dim=192, tokens_mlp_dim=32, channels_mlp_dim=64):
        super().__init__()

        self._channel = channels_mlp_dim

        self.channel_pre_project = Mlp(
            in_features=4, hidden_features=channels_mlp_dim,
            out_features=channels_mlp_dim, act_layer=nn.GELU, drop=0.
        )
        self.token_pre_project = Mlp(
            in_features=route_num * lane_len, hidden_features=tokens_mlp_dim,
            out_features=tokens_mlp_dim, act_layer=nn.GELU, drop=0.
        )

        self.Mixer = MixerBlock(tokens_mlp_dim, channels_mlp_dim, drop_path_rate)
        self.norm = nn.LayerNorm(channels_mlp_dim)
        self.emb_project = Mlp(
            in_features=channels_mlp_dim, hidden_features=hidden_dim,
            out_features=hidden_dim, act_layer=nn.GELU, drop=drop_path_rate
        )

    def forward(self, x):
        """
        x: [B, P, V, D]
        """
        x = x[..., :4]

        B, P, V, _ = x.shape
        mask_v = torch.sum(torch.ne(x[..., :4], 0), dim=-1).to(x.device) == 0
        mask_p = torch.sum(~mask_v, dim=-1) == 0
        mask_b = torch.sum(~mask_p, dim=-1) == 0
        x = x.view(B, P * V, -1)

        valid_indices = ~mask_b.view(-1)
        x = x[valid_indices]

        x = self.channel_pre_project(x)
        x = x.permute(0, 2, 1)
        x = self.token_pre_project(x)
        x = x.permute(0, 2, 1)
        x = self.Mixer(x)

        x = torch.mean(x, dim=1)
        x = self.emb_project(self.norm(x))

        x_result = torch.zeros((B, x.shape[-1]), device=x.device)
        x_result[valid_indices] = x
        return x_result.view(B, -1)