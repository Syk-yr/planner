"""DiffusionDrive sensor configuration and active HDP decoder parameters."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import math

from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
from nuplan.common.maps.abstract_map import SemanticMapLayer
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

DEFAULT_ANCHOR_PATH = str(Path(__file__).resolve().parent / 'drift_assets' / 'anchor_traj_20.pt')
DEFAULT_BKB_PATH = str(Path(__file__).resolve().parent / 'drift_assets' / 'pytorch_model.bin')

@dataclass
class TransfuserConfig:
    """Global TransFuser config."""

    trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5)

    image_architecture: str = "resnet34"
    lidar_architecture: str = "resnet34"
    bkb_path: str = DEFAULT_BKB_PATH

    latent: bool = False
    latent_rad_thresh: float = 4 * np.pi / 9

    max_height_lidar: float = 100.0
    pixels_per_meter: float = 4.0
    hist_max_per_pixel: int = 5

    lidar_min_x: float = -32
    lidar_max_x: float = 32
    lidar_min_y: float = -32
    lidar_max_y: float = 32

    lidar_split_height: float = 0.2
    use_ground_plane: bool = False

    # new
    lidar_seq_len: int = 1

    camera_width: int = 1024
    camera_height: int = 256
    lidar_resolution_width = 256
    lidar_resolution_height = 256

    img_vert_anchors: int = 256 // 32
    img_horz_anchors: int = 1024 // 32
    lidar_vert_anchors: int = 256 // 32
    lidar_horz_anchors: int = 256 // 32

    block_exp = 4
    n_layer = 2  # Number of transformer layers used in the vision backbone
    n_head = 4
    n_scale = 4
    embd_pdrop = 0.1
    resid_pdrop = 0.1
    attn_pdrop = 0.1
    # Mean of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_mean = 0.0
    # Std of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_std = 0.02
    # Initial weight of the layer norms in the gpt.
    gpt_layer_norm_init_weight = 1.0

    perspective_downsample_factor = 1
    transformer_decoder_join = True
    detect_boxes = True
    use_bev_semantic = True
    use_semantic = False
    use_depth = False
    add_features = True

    # Transformer
    tf_d_model: int = 256
    tf_d_ffn: int = 1024
    tf_num_layers: int = 3
    tf_num_head: int = 8
    tf_dropout: float = 0.0

    # detection
    num_bounding_boxes: int = 30

    use_ema: bool = False
    # BEV mapping
    bev_semantic_classes = {
        1: ("polygon", [SemanticMapLayer.LANE, SemanticMapLayer.INTERSECTION]),  # road
        2: ("polygon", [SemanticMapLayer.WALKWAYS]),  # walkways
        3: ("linestring", [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]),  # centerline
        4: (
            "box",
            [
                TrackedObjectType.CZONE_SIGN,
                TrackedObjectType.BARRIER,
                TrackedObjectType.TRAFFIC_CONE,
                TrackedObjectType.GENERIC_OBJECT,
            ],
        ),  # static_objects
        5: ("box", [TrackedObjectType.VEHICLE]),  # vehicles
        6: ("box", [TrackedObjectType.PEDESTRIAN]),  # pedestrians
    }

    bev_pixel_width: int = lidar_resolution_width
    bev_pixel_height: int = lidar_resolution_height // 2
    bev_pixel_size: float = 0.25

    num_bev_classes = 7
    bev_features_channels: int = 64
    bev_down_sample_factor: int = 4
    bev_upsample_factor: int = 2


    # optmizer
    weight_decay: float = 1e-4
    lr_steps = [70]
    optimizer_type = "AdamW"
    scheduler_type = "MultiStepLR"
    cfg_lr_mult = 0.5
    opt_paramwise_cfg = {
        "name":{
            "image_encoder":{
                "lr_mult": cfg_lr_mult
            }
        }
    }

    @property
    def bev_semantic_frame(self) -> Tuple[int, int]:
        return (self.bev_pixel_height, self.bev_pixel_width)

    @property
    def bev_radius(self) -> float:
        values = [self.lidar_min_x, self.lidar_max_x, self.lidar_min_y, self.lidar_max_y]
        return max([abs(value) for value in values])

@dataclass
class DriftConfig(TransfuserConfig):
    # Drift owns these fields; baseline DiffusionDrive need not define them.
    image_pretrained: bool = True
    pdm_refined_cache_path: Optional[str] = None
    refined_supervision: str = 'none'  # none | multimodal
    future_len: int = 8  # Native NAVSIM observations: 0.5, 1.0, ..., 4.0 s
    drift_dt: float = 0.5
    hidden_dim: int = 192
    decoder_depth: int = 3
    num_heads: int = 6
    encoder_drop_path_rate: float = 0.1
    decoder_drop_path_rate: float = 0.1
    anchor_path: str = DEFAULT_ANCHOR_PATH  # exact anchor_traj_20_3.pt payload
    num_modes: int = 20
    noise_std: float = 0.1
    max_refined_trajectories: int = 8
    prior_type: str = 'anchor_gaussian2'
    use_bridge_prior: bool = False
    use_refine: bool = True
    use_matched_loss: bool = True
    use_drift_obj: bool = True
    rec_weight: float = 1.0
    drift_weight: float = 0.05
    temperatures: Tuple[float, ...] = (0.02, 0.05, 0.2)
    is_seg_decoder: bool = True
    seg_tokenization: str = 'vector'
    action_len: int = 4
    action_overlap: int = 2
    consistency_weight: float = 0.1
    assemble_method: str = 'linear'
    state_mean: Tuple[float, float, float, float] = (0., 0., 0., 0.)
    state_std: Tuple[float, float, float, float] = (.5, .5, 1., 1.)
    train_epochs: int = 10
    warm_up_epoch: int = 5
    use_ema: bool = True
    # Disable perception heads and labels when using historical Drift caches.
    use_perception_supervision: bool = True
    # loss weights
    trajectory_weight: float = 12.0
    trajectory_cls_weight: float = 0.5 # 10.0
    # trajectory_reg_weight: float = 8.0
    # diff_loss_weight: float = 20.0
    agent_class_weight: float = 0.5 # 10.0
    agent_box_weight: float = 0.05 # 1.0
    bev_semantic_weight: float = 0.7 # 14.0
    # Same perception tasks and spatial features as DiffusionDrive.
    detect_boxes: bool = True
    use_bev_semantic: bool = True

    def __post_init__(self):
        if self.latent or not self.transformer_decoder_join:
            raise ValueError('Drift requires camera/LiDAR spatial fusion')
        if not self.detect_boxes or not self.use_bev_semantic:
            raise ValueError('Native Drift requires the DiffusionDrive detection and BEV semantic heads')
        if self.tf_d_model != 256:
            raise ValueError('DiffusionDrive spatial BEV attention requires tf_d_model=256')
        if self.use_bridge_prior:
            raise ValueError('Native Drift uses the same GT-free anchor prior in training and inference')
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
        for name in ('rec_weight', 'drift_weight', 'consistency_weight', 'noise_std',
                     'trajectory_weight', 'trajectory_cls_weight'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and non-negative')
        if (self.future_len != 8 or self.drift_dt != .5 or
                abs(self.trajectory_sampling.interval_length - .5) > 1e-6):
            raise ValueError('Native Drift uses eight poses at 0.5 s, without interpolated GT')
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
