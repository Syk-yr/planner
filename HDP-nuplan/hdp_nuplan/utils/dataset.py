import os
from contextlib import contextmanager
import numpy as np
from torch.utils.data import Dataset

from hdp_nuplan.utils.train_utils import openjson, opendata

@contextmanager
def _open_scene(path):
    if os.fspath(path).lower().endswith('.npz'):
        with np.load(path, allow_pickle=False) as src:
            yield src
    else:
        yield opendata(path)


class DiffusionPlannerData(Dataset):
    _REFINED_KEYS = (
        'refined_trajectories',
        'refined_only_valid_mask',
        'refined_source_code',
        'refined_physics_valid_mask',
    )

    def __init__(
        self, data_dir, data_list, past_neighbor_num, predicted_neighbor_num,
        future_len, use_refine=False,
    ):
        self.data_dir = data_dir
        self.data_list = openjson(data_list)
        self._past_neighbor_num = past_neighbor_num
        self._predicted_neighbor_num = predicted_neighbor_num
        self._future_len = int(future_len)
        self.use_refine = bool(use_refine)

    def __len__(self):
        return len(self.data_list)

    @staticmethod
    def _binary_mask(src, key, rel_path):
        values = np.asarray(src[key])
        if values.shape != (7,) or not np.isin(values, (0, 1)).all():
            raise ValueError(f'{rel_path}: {key} must be [7] of binary values')
        return values.astype(np.bool_, copy=True)

    def _read_refined(self, src, gt_future, rel_path):
        # Called only when self.use_refine is True.
        found = tuple(key in src for key in self._REFINED_KEYS)
        if not any(found):
            raise KeyError(f'{rel_path}: required refined labels are missing')
        if not all(found):
            missing = [key for key, exists in zip(self._REFINED_KEYS, found) if not exists]
            raise KeyError(f'{rel_path}: incomplete refined labels: {missing}')

        traj = np.asarray(src['refined_trajectories'], dtype=np.float32)
        if (traj.ndim != 3 or traj.shape[0] != 7 or
                traj.shape[1] < self._future_len or traj.shape[2] != 3):
            raise ValueError(f'{rel_path}: invalid refined_trajectories shape: {traj.shape}')
        traj = traj[:, :self._future_len].copy()
        valid = self._binary_mask(src, 'refined_only_valid_mask', rel_path)
        physical = self._binary_mask(src, 'refined_physics_valid_mask', rel_path)
        raw_code = np.asarray(src['refined_source_code'])
        if raw_code.shape != (7,) or not np.isin(raw_code, (0, 1, 2, 3)).all():
            raise ValueError(f'{rel_path}: refined_source_code must contain 7 codes in [0,3]')
        code = raw_code.astype(np.uint8, copy=True)

        finite = np.isfinite(traj).all(axis=(1, 2))
        valid &= finite
        traj[~finite] = 0.0

        # Verify GT-reuse/fallback labels whenever refine is enabled.
        gt = np.asarray(gt_future)[:self._future_len]
        if gt.shape != (self._future_len, 3) or not np.isfinite(gt).all():
            raise ValueError(f'{rel_path}: invalid GT for refined verification')
        for slot in np.flatnonzero(((code == 1) | (code == 2)) & finite):
            if not np.allclose(traj[slot], gt, atol=2e-3, rtol=0):
                raise ValueError(f'{rel_path}: reused GT mismatch at refined slot {slot}')

        # Keep source 0 and 3 as successful candidates. The train stage
        # combines these codes with the physics/validity masks.
        return traj, valid, code, physical

    def __getitem__(self, idx):
        rel_path = self.data_list[idx]
        with _open_scene(os.path.join(self.data_dir, rel_path)) as src:
            # Original eleven-slot return order. In the OFF branch no code
            # accesses refined_* arrays, keys, masks or verification routines.
            original = (
                src['ego_current_state'][..., :10],
                src['ego_agent_future'],
                src['neighbor_agents_past'][:self._past_neighbor_num],
                src['neighbor_agents_future'][:self._predicted_neighbor_num],
                src['lanes'],
                src['lanes_speed_limit'],
                src['lanes_has_speed_limit'],
                src['route_lanes'],
                src['route_lanes_speed_limit'],
                src['route_lanes_has_speed_limit'],
                src['static_objects'],
            )
            if not self.use_refine:
                return original
            return original + self._read_refined(src, original[1], rel_path)
