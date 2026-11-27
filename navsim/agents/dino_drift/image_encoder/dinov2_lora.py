"""Four-view DINOv2 registers and Q/V LoRA, adapted from DrivoR and World4Scorer."""
import logging
import math
from pathlib import Path

import torch
from torch import nn

LOG = logging.getLogger(__name__)


def reference_state(path):
    if not path or not Path(path).is_file():
        raise FileNotFoundError(f"Set the pretrained NAVSIM checkpoint path (received {path!r})")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    result = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        while name.startswith(("module.", "agent.", "_drivor_model.")):
            name = name.split(".", 1)[1]
        result[name] = value
    return result


class LoRAQKV(nn.Module):
    """Keep the published parameter names, including the nested base qkv."""
    def __init__(self, qkv, rank):
        super().__init__()
        self.qkv = qkv
        dim = qkv.in_features
        self.linear_a_q = nn.Linear(dim, rank, bias=False)
        self.linear_b_q = nn.Linear(rank, dim, bias=False)
        self.linear_a_v = nn.Linear(dim, rank, bias=False)
        self.linear_b_v = nn.Linear(rank, dim, bias=False)
        for a, b in ((self.linear_a_q, self.linear_b_q), (self.linear_a_v, self.linear_b_v)):
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
            nn.init.zeros_(b.weight)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return torch.cat((q + self.linear_b_q(self.linear_a_q(x)), k, v + self.linear_b_v(self.linear_a_v(x))), -1)


def grid_mask(images):
    """Training-only GridMask with shared stripes, ratio=.5, mode=1, rotation=0."""
    height, width = images.shape[-2:]
    if torch.rand(()).item() >= .7:
        return images
    spacing = torch.randint(2, height, ()).item()
    offsets = torch.randint(spacing, (2,)).tolist()
    thickness = min(max(int(.5 * spacing + .5), 1), spacing - 1)
    def stripes(length, offset):
        extent = int(1.5 * length)
        coord = torch.arange(length, device=images.device) + (extent - length) // 2 - offset
        return (coord >= 0) & (coord < extent // spacing * spacing) & (coord.remainder(spacing) < thickness)
    keep = stripes(height, offsets[0])[:, None] | stripes(width, offsets[1])[None, :]
    return images * keep


class FourViewEncoder(nn.Module):
    def __init__(self, config, *, official_pretrained=False):
        super().__init__()
        import timm
        size = tuple(reversed(config.image_size))
        kwargs = {}
        if official_pretrained and config.dino_weights_path:
            if not Path(config.dino_weights_path).is_file():
                raise FileNotFoundError(config.dino_weights_path)
            kwargs["pretrained_cfg_overlay"] = {"file": str(config.dino_weights_path)}
        self.backbone = timm.create_model(config.backbone_name.removeprefix("timm/"),
                                          pretrained=official_pretrained, num_classes=0, img_size=size, **kwargs)
        self.backbone.requires_grad_(False)
        if config.use_lora:
            for block in self.backbone.blocks:
                block.attn.qkv = LoRAQKV(block.attn.qkv, config.lora_rank)
        self.scene_embeds = nn.Parameter(torch.randn(1, 4, config.num_scene_tokens_per_cam, 384) * 1e-6)
        self.neck = nn.Linear(384, config.scene_dim)
        self.use_grid_mask = config.use_grid_mask
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def reference_keys(self, state):
        visual = {}
        for name, value in state.items():
            if name == "scene_embeds":
                visual[name] = value
            elif name.startswith("image_backbone.neck."):
                visual[name.removeprefix("image_backbone.")] = value
            elif name.startswith("image_backbone.model."):
                name = name.removeprefix("image_backbone.model.").removeprefix("lora_vit.")
                visual["backbone." + name] = value
        position = visual.get("backbone.pos_embed")
        target_grid = tuple(self.backbone.patch_embed.grid_size)
        source_grid = (48, 82)  # Released W4S and DrivoR training grid, height first.
        if position is not None and source_grid != target_grid:
            prefixes = 0 if self.backbone.no_embed_class else self.backbone.num_prefix_tokens
            if position.shape[1] == math.prod(source_grid) + prefixes:
                from timm.layers import resample_abs_pos_embed
                visual["backbone.pos_embed"] = resample_abs_pos_embed(
                    position, new_size=target_grid, old_size=source_grid, num_prefix_tokens=prefixes)
        return visual

    def load_reference(self, state, path):
        weights = self.reference_keys(state)
        self.load_state_dict(weights, strict=True)
        LOG.info("Loaded %d DINOv2/LoRA/scene/neck tensors from %s for F0,B0,L0,R0", len(weights), path)

    def forward(self, image):
        if image.ndim != 5 or image.shape[1:3] != (4, 3) or image.dtype != torch.uint8:
            raise ValueError("DINO encoder expects uint8 [B,4,3,H,W] in F0,B0,L0,R0 order")
        batch = image.shape[0]
        pixels = (image.flatten(0, 1).float() / 255. - self.mean) / self.std
        if self.training and self.use_grid_mask:
            pixels = grid_mask(pixels)
        vit = self.backbone
        tokens = vit._pos_embed(vit.patch_embed(pixels))
        registers = self.scene_embeds.expand(batch, -1, -1, -1).flatten(0, 1).to(tokens.dtype)
        tokens = vit.norm_pre(vit.patch_drop(torch.cat((registers, tokens), dim=1)))
        tokens = vit.norm(vit.blocks(tokens)[:, :registers.shape[1]])
        return self.neck(tokens).reshape(batch, -1, self.neck.out_features)
