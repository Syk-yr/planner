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

    def forward(self, query, memory, attn_mask=None):
        return self.attn(query, memory, memory, attn_mask=attn_mask, need_weights=False)[0]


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

    def forward(self, x, memory, attn_mask=None):
        q = self.self_attn_norm(x)
        x = x + self.self_attn(q, q, attn_mask)
        x = x + self.cross_attn(self.cross_attn_norm_q(x), self.cross_attn_norm_kv(memory))
        return x + self.mlp(self.mlp_norm(x))


class ReferenceDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(ReferenceBlock() for _ in range(4))

    def forward(self, x, memory, attn_mask=None):
        for layer in self.layers:
            x = layer(x, memory, attn_mask)
        return x


def shepard_attention_mask(anchors, queries):
    """One-way self-attention on native rows followed by independent ghost rows."""
    # Direct coordinate differences preserve exact matches, including duplicate anchors.
    d2 = torch.cdist(queries.flatten(2).double(), anchors.flatten(2).double(),
                     compute_mode="donot_use_mm_for_euclid_dist").square()
    nearest_d2, nearest = d2.min(-1, keepdim=True)
    matches = d2 == 0
    mass = torch.where(nearest_d2 == 0, matches.to(d2.dtype), nearest_d2 / d2.masked_fill(matches, 1.))
    total = mass.sum(-1, keepdim=True)
    log_prior = torch.log1p(-mass / total)
    # Avoid cancelling a tiny positive complement at a nearly coincident anchor.
    other_mass = mass.scatter(-1, nearest, 0.).sum(-1, keepdim=True)
    log_prior.scatter_(-1, nearest, other_mass.log() - total.log())
    batch, count, native = d2.shape
    mask = anchors.new_full((batch, native + count, native + count), -torch.inf)
    mask[:, :native, :native] = 0.
    mask[:, native:, :native] = log_prior.to(mask.dtype)
    mask[:, native:, native:].diagonal(dim1=1, dim2=2).zero_()
    return mask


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

    def score(self, poses, scene, ego, return_latent=False, attn_mask=None):
        q = self.pos_embed(poses.detach().flatten(2))
        if self.world:
            q = self.future_predictor.out_norm(self.future_predictor.predictor(q, scene, attn_mask))
        else:
            q = self.scorer_attention(q, scene, attn_mask)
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
              scene_tokens=None, scene_valid=None, ghost_candidates=None, native_anchors=None):
        """Score complete groups independently, sharing one clean image encoding."""
        source_device = features["image"].device if "image" in features else features["ego_status"].device
        device = self.device_for(source_device)
        generate_anchors = native or (ghost_candidates is not None and native_anchors is None)
        scoring_only = scene_tokens is not None and not generate_anchors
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
            if generate_anchors:
                native_anchors = model.generate(scene, ego)
            if ghost_candidates is not None:
                anchors = native_anchors.detach().to(device=device, dtype=torch.float32)
                queries = ghost_candidates.detach().to(device=device, dtype=torch.float32)
                check_finite = getattr(self.config, "debug_check_finite", False)
                if anchors.shape != (len(scene), 64, 8, 3) or (check_finite and not anchors.isfinite().all()):
                    raise ValueError("Ghost scoring requires the teacher's 64 finite native trajectories")
                mask = shepard_attention_mask(anchors, queries)
                logits, latent = model.score(torch.cat((anchors, queries), 1), scene, ego,
                                             return_latent=True, attn_mask=mask)
                count = anchors.shape[1]
                result.update(teacher_trajectories=anchors, teacher_subscore_logits=logits[:, :count],
                              native_teacher_latent=latent[:, :count], student_subscore_logits=logits[:, count:],
                              student_teacher_latent=latent[:, count:])
            elif native:
                logits = model.score(native_anchors, scene, ego)
                result.update(pack_world4scorer_targets(native_anchors, logits, to_cpu=False))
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
        if getattr(self.config, "debug_check_finite", False) and any(not tensor.isfinite().all() for tensor in result.values()):
            raise ValueError("Non-finite teacher candidate geometry or scores")
        return {k: v.to(source_device) for k, v in result.items()}

    def score_external_candidates(self, features, candidates):
        return self.label(features, candidates=candidates, native=False)["student_subscore_logits"]
