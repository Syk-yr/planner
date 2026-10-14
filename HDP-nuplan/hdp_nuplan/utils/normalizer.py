from copy import copy, deepcopy
import torch

from hdp_nuplan.utils.train_utils import openjson

class StateNormalizer:
    @staticmethod
    def pose_to_drift_features(pose: torch.Tensor) -> torch.Tensor:
        if pose.ndim not in (3, 4) or pose.shape[-1] != 3:
            raise ValueError(f"Expected [B,T,3] or [B,R,T,3], got {tuple(pose.shape)}")
        xy = pose[..., :2]
        increments = torch.cat([xy[..., :1, :], xy[..., 1:, :] - xy[..., :-1, :]], dim=-2)
        yaw = pose[..., 2]
        return torch.cat([increments, yaw.cos().unsqueeze(-1), yaw.sin().unsqueeze(-1)], dim=-1)

    def normalize_pose_trajectories(self, pose: torch.Tensor) -> torch.Tensor:
        return self(self.pose_to_drift_features(pose))

    def __init__(self, mean, std):
        self.mean = torch.as_tensor(mean)
        self.std = torch.as_tensor(std)
        if not torch.isfinite(self.std).all() or torch.any(self.std <= 0):
            raise ValueError("StateNormalizer std must be finite and strictly positive")
        self._cache = {}

    @classmethod
    def from_json(cls, args):
        data = openjson(args.normalization_file_path)
        mean = [data["ego"]["mean"]]
        std = [data["ego"]["std"]]
        return cls(mean, std)

    def _get_stats(self, data: torch.Tensor):
        key = (data.device.type, data.device.index, data.dtype)
        if key not in self._cache:
            self._cache[key] = (
                self.mean.to(device=data.device, dtype=data.dtype, non_blocking=True),
                self.std.to(device=data.device, dtype=data.dtype, non_blocking=True),
            )
        return self._cache[key]

    def __call__(self, data):
        mean, std = self._get_stats(data)
        return (data - mean) / std

    def inverse(self, data):
        mean, std = self._get_stats(data)
        return data * std + mean

    def to_dict(self):
        return {
            "mean": self.mean.detach().cpu().numpy().tolist(),
            "std": self.std.detach().cpu().numpy().tolist()
        }


class ObservationNormalizer:
    def __init__(self, normalization_dict):
        self._normalization_dict = normalization_dict

    @classmethod
    def from_json(cls, args):
        if isinstance(args, str):
            path = args
        else:
            path = args.normalization_file_path

        data = openjson(path)
        ndt = {}
        for k, v in data.items():
            if k not in ["ego", "neighbor"]:
                ndt[k]= {"mean": torch.tensor(v["mean"], dtype=torch.float32), "std": torch.tensor(v["std"], dtype=torch.float32)}
        return cls(ndt)

    def __call__(self, data):
        norm_data = copy(data)
        scene_loc_raw = self._build_raw_scene_loc(data)
        if scene_loc_raw is not None:
            norm_data["_scene_loc_raw"] = scene_loc_raw

        for k, v in self._normalization_dict.items():
            if k not in data:  # Check if key `k` exists in `data`
                continue
            mask = torch.sum(torch.ne(data[k], 0), dim=-1) == 0
            try:
                mean = v["mean"].to(device=data[k].device, dtype=data[k].dtype)
                std = v["std"].to(device=data[k].device, dtype=data[k].dtype)
                norm_data[k] = (data[k] - mean) / std
            except Exception as e:
                raise RuntimeError(f"Error processing key '{k}': {str(e)}") from e
            norm_data[k][mask] = 0
        return norm_data

    def inverse(self, data):
        norm_data = copy(data)
        for k, v in self._normalization_dict.items():
            if k not in data:  # Check if key `k` exists in `data`
                continue
            mask = torch.sum(torch.ne(data[k], 0), dim=-1) == 0
            norm_data[k] = data[k] * v["std"].to(data[k].device) + v["mean"].to(data[k].device)
            norm_data[k][mask] = 0
        return norm_data

    def to_dict(self):
        return {k: {kk: vv.detach().cpu().numpy().tolist() for kk, vv in v.items()} for k, v in self._normalization_dict.items()}
    
    @staticmethod
    def _build_raw_scene_loc(data):
        """
        Build raw meter scene locations before observation normalization.

        Return:
            scene_loc_raw: [B, N_scene, 2]
                order = neighbors, static_objects, lanes
        """
        required = ["neighbor_agents_past", "static_objects", "lanes"]
        if not all(k in data for k in required):
            return None

        neighbors = data["neighbor_agents_past"]   # [B, A, T, D]
        static = data["static_objects"]            # [B, S, D]
        lanes = data["lanes"]                      # [B, L, V, D]

        lanes_mid_idx = lanes.shape[2] // 2

        neighbors_loc = neighbors[:, :, -1, :2].clone()          # [B, A, 2]
        static_loc = static[:, :, :2].clone()                    # [B, S, 2]
        lanes_loc = lanes[:, :, lanes_mid_idx, :2].clone()       # [B, L, 2]

        return torch.cat([neighbors_loc, static_loc, lanes_loc], dim=1)