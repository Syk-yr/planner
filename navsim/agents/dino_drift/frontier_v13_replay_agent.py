"""Frozen W10/C11/CRZR scorer with the W4S context used in the original v13 replay."""

import torch
from torch.nn.functional import linear

from .dino_drift_agent import DinoDriftAgent


class V13ReplayAgent(DinoDriftAgent):
    """Build the v6 auxiliary trajectories from current images without a disk cache."""

    def initialize(self):
        super().initialize()
        if getattr(self, "_context_loaded", None) == self._loaded_path:
            return
        if self.requires_metric_cache or self.requires_scene or self._teacher is not None:
            raise ValueError("The v13 replay agent requires sensor-only inference")
        bundle = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        context = bundle["v6_context"]
        if context["version"] != 1:
            raise ValueError("Unknown v13 context format")
        encoding = self._model.manifold_ensemble_scorer.w11_a.ref.hist_encoding
        for key in ("weight", "bias"):
            v = context[key]
            if v.shape != getattr(encoding, key).shape:
                raise ValueError("Auxiliary ego projection shape mismatch")
            self.register_buffer("anchor_" + key, v.to(encoding.weight.device))
        self._context_loaded = self._loaded_path

    def context(self, visual, ego):
        # v6 generated anchors in FP32 before recording both arrays independently in FP16.
        ref = self._model.manifold_ensemble_scorer.w11_a.ref
        anchor_ego = linear(ego.float(), self.anchor_weight, self.anchor_bias)[:, None]
        native = ref.generate(visual.float(), anchor_ego).float()
        return visual.half().float(), native.half().float()

    @torch.no_grad()
    def forward(self, features, targets=None):
        if targets is not None:
            raise ValueError("This frozen checkpoint is inference-only")
        scene, ego, poses, _ = self._model.fixed_candidates(features)
        ref = self._model.manifold_ensemble_scorer.w11_a.ref
        visual = ref.vision(features["image"]).float()
        w, anchors = self.context(visual, ego)
        # Keep v13's own history embedding for the scoring trunk. Only the 64
        # auxiliary trajectories use the v6 embedding. The 20 CRZR poses are unchanged.
        out = self._model.select_frontier_candidates(
            poses, scene, ego, scene_w4s=w, anchors_w4s=anchors
        )
        out["trajectory_candidates"] = poses
        return out

