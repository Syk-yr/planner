from copy import copy, deepcopy
import torch

from hdp_nuplan.utils.train_utils import openjson

class StateNormalizer:
    def __init__(self, mean, std):
        self.mean = torch.as_tensor(mean)
        self.std = torch.as_tensor(std)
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
        for k, v in self._normalization_dict.items():
            if k not in data:  # Check if key `k` exists in `data`
                continue
            mask = torch.sum(torch.ne(data[k], 0), dim=-1) == 0
            try:
                norm_data[k] = (data[k] - torch.tensor(v["mean"]).to(data[k].device)) / torch.tensor(v["std"]).to(data[k].device)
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