"""Frozen NAVSIM-v1 teacher inference, adapted from World4Scorer 7814310 and DrivoR fc6e5aa.

Only this adapter owns the reference scoring trunk. Its runtime is kept outside
the student's module tree, optimizer, EMA and state dictionary.
"""
import os
from dataclasses import replace

import torch
from torch import nn

from .image_encoder.dinov2_lora import FourViewEncoder, reference_state
from .selector import SUBSCORE_NAMES
from .targets import pack_world4scorer_targets


class ReferenceAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(256, 1, batch_first=True)

    def forward(self, query, memory):
        return self.attn(query, memory, memory, need_weights=False)[0]


class ReferenceBlock(nn.Module):
    def __init__(self):
        super().__init__()
        from timm.layers import Mlp
        self.self_attn_norm = nn.LayerNorm(256)
        self.self_attn = ReferenceAttention()
        self.cross_attn_norm_kv = nn.LayerNorm(256)
        self.cross_attn_norm_q = nn.LayerNorm(256)
        self.cross_attn = ReferenceAttention()
        self.mlp_norm = nn.LayerNorm(256)
        self.mlp = Mlp(256, 1024)

    def forward(self, x, memory):
        q = self.self_attn_norm(x)
        x = x + self.self_attn(q, q)
        x = x + self.cross_attn(self.cross_attn_norm_q(x), self.cross_attn_norm_kv(memory))
        return x + self.mlp(self.mlp_norm(x))


class ReferenceDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(ReferenceBlock() for _ in range(4))

    def forward(self, x, memory):
        for layer in self.layers:
            x = layer(x, memory)
        return x


def teacher_vision(config):
    return FourViewEncoder(replace(config, scene_dim=256, num_scene_tokens_per_cam=16,
                                   use_lora=True, lora_rank=32, use_grid_mask=False))


class ReferencePlanner(nn.Module):
    """Inference operations and state keys of the released 64-candidate models."""
    def __init__(self, config, *, scoring_only=False):
        super().__init__()
        self.world = config.teacher_type == "world4scorer"
        self.hist_encoding = nn.Linear(11, 256)
        self.scoring_only = scoring_only
        if not scoring_only:
            self.vision = teacher_vision(config)
            self.init_feature = nn.Embedding(64, 256)
            self.trajectory_decoder = ReferenceDecoder()
            self.traj_head = nn.ModuleList()
            for _ in range(1 if self.world else 5):
                head = nn.Module()
                head.mlp = nn.Sequential(nn.Linear(256, 1024), nn.LayerNorm(1024), nn.ReLU(),
                                         nn.Linear(1024, 1024), nn.LayerNorm(1024), nn.ReLU(), nn.Linear(1024, 24))
                self.traj_head.append(head)
        self.pos_embed = nn.Sequential(nn.Linear(24, 1024), nn.ReLU(), nn.Linear(1024, 256))
        if self.world:
            self.future_predictor = nn.Module()
            self.future_predictor.predictor = ReferenceDecoder()
            self.future_predictor.out_norm = nn.LayerNorm(256)
        else:
            self.scorer_attention = ReferenceDecoder()
        self.scorer = nn.Module()
        self.scorer.pred_score = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(256, 1024), nn.ReLU(), nn.Linear(1024, 1))
            for name in SUBSCORE_NAMES
        })

    def load_reference(self, path):
        state = reference_state(path)
        excluded = ("image_backbone.", "future_predictor.realized_head.")
        if self.scoring_only:
            excluded += ("init_feature.", "trajectory_decoder.", "traj_head.")
        params = {k: v for k, v in state.items() if k != "scene_embeds" and not k.startswith(excluded)}
        if not self.scoring_only:
            params.update({"vision." + k: v for k, v in self.vision.reference_keys(state).items()})
        self.load_state_dict(params, strict=True)

    def score(self, poses, scene, ego, return_latent=False):
        q = self.pos_embed(poses.detach().flatten(2))
        if self.world:
            q = self.future_predictor.out_norm(self.future_predictor.predictor(q, scene))
        else:
            q = self.scorer_attention(q, scene)
        features = q + ego
        logits = torch.cat([self.scorer.pred_score[name](features) for name in SUBSCORE_NAMES], dim=-1)
        return (logits, q) if return_latent else logits

    def generate(self, scene, ego):
        tokens = self.trajectory_decoder(self.init_feature.weight[None] + ego, scene)
        return self.traj_head[-1].mlp(tokens).reshape(len(scene), 64, 8, 3)


class TeacherAdapter:
    def __init__(self, config):
        self.config = config
        self._model = None
        self._pid = None

    def __getstate__(self):
        return {"config": self.config, "_model": None, "_pid": None}

    def device_for(self, source):
        if self.config.teacher_device != "auto":
            return torch.device(self.config.teacher_device)
        if source.type == "cpu" and torch.utils.data.get_worker_info() is None and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return source

    @torch.no_grad()
    def label(self, features, *, candidates=None, prior_candidates=None, native=True, return_latent=False,
              scene_tokens=None, scene_valid=None):
        """Score complete groups independently, sharing one clean image encoding."""
        device = self.device_for(features["image"].device)
        scoring_only = scene_tokens is not None and not native
        if (self._model is None or self._pid != os.getpid()
                or getattr(self._model, "scoring_only", False) != scoring_only):
            model = ReferencePlanner(self.config, scoring_only=scoring_only)
            model.load_reference(self.config.teacher_checkpoint_path)
            self._model = model.requires_grad_(False).eval().to(device)
            self._pid = os.getpid()
        model = self._model
        if model.hist_encoding.weight.device != device:
            model.to(device)
        # Keep teacher labels independent of the student's mixed-precision policy.
        with torch.autocast(device_type=device.type, enabled=False):
            if scene_tokens is None:
                scene = model.vision(features["image"].to(device))
            else:
                if scene_tokens.shape != (len(features["ego_status"]), 64, 256) or scene_tokens.dtype != torch.float32:
                    raise ValueError("Cached teacher_scene_tokens must be FP32 [B,64,256]")
                scene = scene_tokens.detach().to(device)
                if scene_valid is not None:
                    if scene_valid.shape != scene.shape[:1] or scene_valid.dtype != torch.bool:
                        raise ValueError("teacher_scene_valid must be boolean [B]")
                    missing = (~scene_valid).nonzero().flatten()
                    if missing.numel():
                        if not hasattr(model, "vision"):
                            vision = teacher_vision(self.config)
                            path = self.config.teacher_checkpoint_path
                            vision.load_reference(reference_state(path), path)
                            model.vision = vision.requires_grad_(False).eval().to(device)
                        images = features["image"].index_select(0, missing.to(features["image"].device))
                        scene = scene.index_copy(0, missing.to(device), model.vision(images.to(device)))
            ego = model.hist_encoding(features["ego_status"][:, -1].to(device).float())[:, None]
            result = {}
            if native:
                poses = model.generate(scene, ego)
                logits = model.score(poses, scene, ego)
                result.update(pack_world4scorer_targets(poses, logits, to_cpu=False))
            for name, group in (("prior", prior_candidates), ("student", candidates)):
                if group is None:
                    continue
                poses = group.detach().float().to(device)
                if return_latent:
                    logits, result[name + "_teacher_latent"] = model.score(poses, scene, ego, return_latent=True)
                else:
                    logits = model.score(poses, scene, ego)
                result[name + "_subscore_logits"] = logits
                if name == "student":
                    result["student_trajectories"] = poses
        if any(not tensor.isfinite().all() for tensor in result.values()):
            raise ValueError("Non-finite teacher candidate geometry or scores")
        return {k: v.to(features["image"].device) for k, v in result.items()}

    def score_external_candidates(self, features, candidates):
        return self.label(features, candidates=candidates, native=False)["student_subscore_logits"]
