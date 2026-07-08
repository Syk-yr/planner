from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Any

import numpy as np
from nuplan.common.maps.abstract_map import SemanticMapLayer
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


@dataclass
class DriftConfig:
    """Global config for Drifting-TransFuser."""

    # =========================
    # Trajectory
    # =========================
    trajectory_sampling: TrajectorySampling = TrajectorySampling(
        time_horizon=4, interval_length=0.5
    )

    # =========================
    # Backbone / sensor encoder
    # =========================
    image_architecture: str = "resnet34"
    lidar_architecture: str = "resnet34"
    bkb_path: str = "/home/syk/workspace/Planner/DiffusionDriveV2/ckpts/resnet34/pytorch_model.bin"
    plan_anchor_path: str = "/home/syk/workspace/Planner/DiffusionDriveV2/kmeans_navsim_traj_20.npy"  # kept for compatibility, not used in drifting head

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
    lidar_seq_len: int = 1

    camera_width: int = 1024
    camera_height: int = 256
    lidar_resolution_width: int = 256
    lidar_resolution_height: int = 256

    img_vert_anchors: int = 256 // 32
    img_horz_anchors: int = 1024 // 32
    lidar_vert_anchors: int = 256 // 32
    lidar_horz_anchors: int = 256 // 32

    block_exp: int = 4
    n_layer: int = 2
    n_head: int = 4
    n_scale: int = 4
    embd_pdrop: float = 0.1
    resid_pdrop: float = 0.1
    attn_pdrop: float = 0.1

    gpt_linear_layer_init_mean: float = 0.0
    gpt_linear_layer_init_std: float = 0.02
    gpt_layer_norm_init_weight: float = 1.0

    perspective_downsample_factor: int = 1
    transformer_decoder_join: bool = True
    detect_boxes: bool = True
    use_bev_semantic: bool = True
    use_semantic: bool = False
    use_depth: bool = False
    add_features: bool = True

    # =========================
    # Transformer
    # =========================
    tf_d_model: int = 256
    tf_d_ffn: int = 1024
    tf_num_layers: int = 3
    tf_num_head: int = 8
    tf_dropout: float = 0.0

    # =========================
    # Detection
    # =========================
    num_bounding_boxes: int = 30

    # =========================
    # Loss weights
    # =========================
    trajectory_weight: float = 12.0
    agent_class_weight: float = 10.0
    agent_box_weight: float = 1.0
    bev_semantic_weight: float = 14.0

    # kept for compatibility with old codepaths
    trajectory_cls_weight: float = 10.0
    trajectory_reg_weight: float = 8.0
    diff_loss_weight: float = 0.0

    planning_hybrid_loss: float = 0.1
    hybrid_detach_window_size: int = 10
    rec_weight: float = 1.0
    drift_weight: float = 1.0
    drift_temp: float = 0.05
    use_feature_drift: bool = False
    drift_feature_hidden_dim: int = 256
    drift_feature_dim: int = 256
    trajectory_mean: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    trajectory_std: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)

    # =========================
    # EMA / training misc
    # =========================
    use_ema: bool = False
    grad_clip_norm: float = 5.0

    # =========================
    # Optimizer / scheduler
    # =========================
    weight_decay: float = 1e-4
    optimizer_type: str = "AdamW"
    scheduler_type: str = "WarmupCosLR"
    lr_steps: List[int] = field(default_factory=lambda: [70, 90])

    # optional param-wise lr multiplier
    # example:
    # {
    #   "name": {
    #       "_backbone.image_encoder": {"lr_mult": 0.1},
    #       "_backbone.lidar_encoder": {"lr_mult": 0.1},
    #   }
    # }
    opt_paramwise_cfg: Dict[str, Any] = field(default_factory=lambda: {"name": {}})

    # =========================
    # BEV semantic settings
    # =========================
    bev_semantic_classes: Dict[int, Tuple[str, List[Any]]] = field(
        default_factory=lambda: {
            1: ("polygon", [SemanticMapLayer.LANE, SemanticMapLayer.INTERSECTION]),
            2: ("polygon", [SemanticMapLayer.WALKWAYS]),
            3: ("linestring", [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]),
            4: (
                "box",
                [
                    TrackedObjectType.CZONE_SIGN,
                    TrackedObjectType.BARRIER,
                    TrackedObjectType.TRAFFIC_CONE,
                    TrackedObjectType.GENERIC_OBJECT,
                ],
            ),
            5: ("box", [TrackedObjectType.VEHICLE]),
            6: ("box", [TrackedObjectType.PEDESTRIAN]),
        }
    )

    bev_pixel_width: int = 256
    bev_pixel_height: int = 128
    bev_pixel_size: float = 0.25

    num_bev_classes: int = 7
    bev_features_channels: int = 64
    bev_down_sample_factor: int = 4
    bev_upsample_factor: int = 2
    
    @property
    def bev_semantic_frame(self) -> Tuple[int, int]:
        return (self.bev_pixel_height, self.bev_pixel_width)

    @property
    def bev_radius(self) -> float:
        values = [self.lidar_min_x, self.lidar_max_x, self.lidar_min_y, self.lidar_max_y]
        return max([abs(value) for value in values])