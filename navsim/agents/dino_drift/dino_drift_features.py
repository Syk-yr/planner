"""Four-camera NAVSIM feature and target builders; all cache fields are tensors."""
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
import torch
from PIL import Image

from .image_codec import (
    PACKED_CODECS,
    WEBP_LOSSLESS_METHOD,
    _CachedImageTensor,
    _decode_cached_views,
    encode_four_view_image,
    pack_cached_image,
    peek_cached_image_codec,
)
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder


def size_suffix(config):
    return "" if tuple(config.image_size) == (1148, 672) else "_%dx%d" % tuple(config.image_size)


class DinoDriftFeatureBuilder(AbstractFeatureBuilder):
    def __init__(self, config):
        self.config = config

    def get_unique_name(self):
        if self.config.use_cached_teacher_scene and self.config.teacher_checkpoint_path and not hasattr(self, "_scene_filename"):
            from .teacher_scene_cache import scene_filename
            self._scene_filename = scene_filename(self.config)
        return "dino_drift_feature_v1" + size_suffix(self.config) + ("" if self.config.save_calibration else "_nocalib")

    def load_cached_extras(self, pixel_path):
        if not self.config.use_cached_teacher_scene or not self.config.teacher_checkpoint_path:
            return {}
        from .teacher_scene_cache import read_scene
        self.get_unique_name()
        tokens = read_scene(pixel_path, self._scene_filename)
        valid = tokens is not None
        return {"teacher_scene_tokens": tokens if valid else torch.zeros(64, 256, dtype=torch.float32),
                "teacher_scene_valid": torch.tensor(valid)}

    def compute_features(self, agent_input):
        images, intrinsics, transforms = [], [], []
        for name in self.config.camera_names:
            cam = getattr(agent_input.cameras[-1], name)
            if cam is None or cam.image is None:
                raise ValueError(f"Missing required current-frame camera {name}")
            image = Image.fromarray(cam.image)
            if image.mode != "RGB":
                raise ValueError(f"Expected RGB pixels for {name}, got {image.mode}")
            width, height = self.config.image_size
            if self.config.save_calibration:
                k = np.asarray(cam.intrinsics, dtype=np.float32).copy()
                k[0] *= width / image.width
                k[1] *= height / image.height
                camera_to_lidar = np.eye(4)
                camera_to_lidar[:3, :3] = cam.sensor2lidar_rotation
                camera_to_lidar[:3, 3] = cam.sensor2lidar_translation
                intrinsics.append(k)
                transforms.append(np.linalg.inv(camera_to_lidar).astype(np.float32))
            images.append(torch.from_numpy(np.array(image.resize((width, height), resample=Image.Resampling.BICUBIC), copy=True)).permute(2, 0, 1))
        ego = np.stack([np.concatenate((s.ego_pose, s.ego_velocity, s.ego_acceleration, s.driving_command))
                        for s in agent_input.ego_statuses]).astype(np.float32)
        if ego.shape != (4, 11) or not np.isfinite(ego).all():
            raise ValueError("Expected four finite [pose, velocity, acceleration, command] ego states")
        stacked = pack_cached_image(torch.stack(images), getattr(self.config, "image_cache_codec", "raw"))
        result = {"image": stacked, "ego_status": torch.from_numpy(ego)}
        if self.config.save_calibration:
            result.update(cam_K=torch.from_numpy(np.stack(intrinsics)), lidar2cam=torch.from_numpy(np.stack(transforms)))
        return result


class DinoDriftTargetBuilder(AbstractTargetBuilder):
    def get_unique_name(self):
        return "dino_drift_target_v1"

    def compute_targets(self, scene):
        poses = torch.as_tensor(scene.get_future_trajectory(num_trajectory_frames=8).poses, dtype=torch.float32)
        if poses.shape != (8, 3) or not poses.isfinite().all():
            raise ValueError(f"Invalid eight-pose GT for {scene.scene_metadata.initial_token}")
        return {"trajectory": poses}


@lru_cache(maxsize=1)
def _future_embedding_bank(path, pid):
    """Share one read-only bank per cache worker, including after a fork."""
    bank = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(bank, dict):
        raise ValueError("Expected a token-to-embedding dictionary in realized_future_emb_path")
    return bank


class DinoDriftFutureEmbTargetBuilder(AbstractTargetBuilder):
    def __init__(self, config):
        self.config = config

    def get_unique_name(self):
        return "dino_drift_future_emb_v1"

    def compute_targets(self, scene):
        path = self.config.realized_future_emb_path
        if not path:
            raise ValueError("Building the +2s target cache requires realized_future_emb_path")
        bank = _future_embedding_bank(path, os.getpid())
        embedding = bank.get(scene.scene_metadata.initial_token)
        if isinstance(embedding, torch.Tensor) and embedding.shape == (384,):
            # A row view can own an entire batch's storage when pickled into a per-token cache.
            embedding = embedding.detach().to(device="cpu", dtype=torch.float16, copy=True)
            if embedding.isfinite().all() and embedding.float().norm() > 1e-6:
                return {"future_emb_2s": embedding, "future_emb_valid": torch.tensor(True)}
        return {"future_emb_2s": torch.zeros(384, dtype=torch.float16), "future_emb_valid": torch.tensor(False)}


class DinoDriftTeacherTargetBuilder(AbstractTargetBuilder):
    def __init__(self, config, snapshot=False):
        self.config = config
        self.snapshot = snapshot
        self._runtime = None
        self._student = None
        self._pid = None

    def __getstate__(self):
        return {"config": self.config, "snapshot": self.snapshot, "_runtime": None, "_student": None, "_pid": None}

    def get_unique_name(self):
        kind = "w4s" if self.config.teacher_type == "world4scorer" else "drivor"
        tag = "_" + self.config.teacher_cache_tag if self.config.teacher_cache_tag else ""
        name = "dino_drift_teacher_" + kind + "_v1" + size_suffix(self.config) + tag
        return name + "_student_" + self.config.snapshot_tag if self.snapshot else name

    @torch.no_grad()
    def label_features(self, features):
        from .teacher_adapter import TeacherAdapter
        if self._pid != os.getpid():
            self._student = None
            self._runtime = TeacherAdapter(self.config)
            self._pid = os.getpid()
        batched = {k: v.unsqueeze(0) for k, v in features.items()}
        candidates = None
        if self.snapshot:
            if not self.config.snapshot_checkpoint_path:
                raise ValueError("Generating student labels requires snapshot_checkpoint_path")
            if self._student is None:
                from .dino_drift_agent import DinoDriftAgent
                student = DinoDriftAgent(self.config, checkpoint_path=self.config.snapshot_checkpoint_path)
                device = self._runtime.device_for(features["image"].device)
                self._student = student.eval().to(device)
            device = next(self._student.parameters()).device
            batched = {k: v.to(device) for k, v in batched.items()}
            candidates = self._student(batched)["trajectory_candidates"]
        labels = self._runtime.label(batched, native=not self.snapshot, candidates=candidates)
        return {k: v.squeeze(0).cpu() for k, v in labels.items()}

    def compute_targets(self, scene):
        builder = DinoDriftFeatureBuilder(self.config)
        if self.config.feature_cache_path:
            from navsim.planning.training.dataset import load_feature_target_from_pickle
            metadata = scene.scene_metadata
            path = (Path(self.config.feature_cache_path) / metadata.log_name / metadata.initial_token
                    / (builder.get_unique_name() + ".gz"))
            if path.is_file():
                return self.label_features(load_feature_target_from_pickle(path))
            if not self.config.cache_features_enabled:
                raise FileNotFoundError(f"Teacher-only cache pass requires four-camera pixels in {path}")
        features = builder.compute_features(scene.get_agent_input())
        return self.label_features(features)
