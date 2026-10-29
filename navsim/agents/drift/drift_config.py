"""DiffusionDrive sensor configuration and active HDP decoder parameters."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import math
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig

DEFAULT_ANCHOR_PATH = str(Path(__file__).resolve().parent / 'drift_assets' / 'anchor_traj_20.pt')


@dataclass
class DriftConfig(TransfuserConfig):
    # Drift owns these fields; baseline DiffusionDrive need not define them.
    image_pretrained: bool = True
    pdm_refined_cache_path: Optional[str] = None
    refined_supervision: str = 'none'  # none | multimodal
    future_len: int = 40  # NAVSIM: four seconds, HDP: 0.1 s increments
    drift_dt: float = 0.1
    hidden_dim: int = 192
    decoder_depth: int = 3
    num_heads: int = 6
    encoder_drop_path_rate: float = 0.1
    decoder_drop_path_rate: float = 0.1
    route_num: int = 25
    lane_len: int = 20
    anchor_path: str = DEFAULT_ANCHOR_PATH  # exact anchor_traj_20_3.pt payload
    num_modes: int = 20
    noise_std: float = 0.1
    max_refined_trajectories: int = 8
    prior_type: str = 'anchor_gaussian2'
    use_bridge_prior: bool = True
    use_refine: bool = True
    use_matched_loss: bool = True
    use_drift_obj: bool = True
    rec_weight: float = 1.0
    drift_weight: float = 0.05
    planning_hybrid_loss: float = 0.01
    selection_label_source: str = 'anchor'  # DiffusionDrive fixed-anchor GT matching only.
    planning_hybrid_gt_weight: float = 0.5  # Extra GT-winner mass; remaining mass is uniform over modes.
    temperatures: Tuple[float, ...] = (0.02, 0.05, 0.2)
    is_seg_decoder: bool = True
    seg_tokenization: str = 'vector'
    action_len: int = 20
    action_overlap: int = 10
    consistency_weight: float = 0.1
    assemble_method: str = 'linear'
    state_mean: Tuple[float, float, float, float] = (0., 0., 0., 0.)
    state_std: Tuple[float, float, float, float] = (.5, .5, 1., 1.)
    train_epochs: int = 10
    warm_up_epoch: int = 5
    use_ema: bool = True
    # Drift consumes the shared low-resolution BEV/query encoder, not the FPN.
    detect_boxes: bool = False
    use_bev_semantic: bool = False

    def __post_init__(self):
        if self.selection_label_source != 'anchor':
            raise ValueError("selection_label_source must be 'anchor': DiffusionDrive Select uses fixed-anchor GT labels")
        if self.latent or not self.transformer_decoder_join:
            raise ValueError('Drift requires camera/LiDAR spatial fusion')
        if self.detect_boxes or self.use_bev_semantic:
            raise ValueError('Drift does not train detection/semantic heads; disable their FPN')
        if self.prior_type != 'anchor_gaussian2' or not self.use_matched_loss:
            raise ValueError('The migrated heads use anchor_gaussian2 and matched loss')
        if self.num_modes < 2 or self.hidden_dim % self.num_heads:
            raise ValueError('Need at least two modes and hidden_dim divisible by num_heads')
        if self.max_refined_trajectories < 1:
            raise ValueError('Refined capacity must be positive')
        if not 0 < self.warm_up_epoch < self.train_epochs:
            raise ValueError('Require 0 < warm_up_epoch < train_epochs')
        if any(not math.isfinite(s) or s <= 0 for s in self.state_std):
            raise ValueError('state_std must be finite and positive')
        for name in ('rec_weight', 'drift_weight', 'planning_hybrid_loss', 'consistency_weight', 'noise_std',
                     'trajectory_weight', 'trajectory_cls_weight'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and non-negative')
        if not math.isfinite(self.planning_hybrid_gt_weight) or not 0 <= self.planning_hybrid_gt_weight <= 1:
            raise ValueError('planning_hybrid_gt_weight must be finite and in [0,1]')
        if self.drift_dt != .1 or abs(self.trajectory_sampling.interval_length - .5) > 1e-6:
            raise ValueError('Drift increments use 0.1 s; NAVSIM output uses 0.5 s')
        if self.future_len != round(self.trajectory_sampling.time_horizon / self.drift_dt):
            raise ValueError('future_len must match the output trajectory horizon')
        if self.is_seg_decoder:
            stride = self.action_len - self.action_overlap
            if self.seg_tokenization != 'vector' or self.assemble_method != 'linear':
                raise ValueError('SegModeDecoder23 uses vector tokens and linear assembly')
            if self.action_overlap < 0 or stride <= 0 or self.action_len > self.future_len:
                raise ValueError('Require 0 <= action_overlap < action_len <= future_len')
            if (self.future_len - self.action_len) % stride:
                raise ValueError('Segments must tile the complete trajectory')
