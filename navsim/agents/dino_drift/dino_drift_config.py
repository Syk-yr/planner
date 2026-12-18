"""Configuration of the four-camera, eight-pose NAVSIM-v1 agent."""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class DinoDriftConfig:
    trajectory_sampling: object = None
    camera_names: Tuple[str, ...] = ("cam_f0", "cam_b0", "cam_l0", "cam_r0")
    image_size: Tuple[int, int] = (1148, 672)
    backbone_name: str = "timm/vit_small_patch14_reg4_dinov2.lvd142m"
    visual_init_mode: str = "world4scorer"
    visual_pretrained_ckpt: Optional[str] = None
    dino_weights_path: Optional[str] = None
    use_lora: bool = True
    lora_rank: int = 32
    num_scene_tokens_per_cam: int = 16
    scene_dim: int = 256
    ego_dim: int = 11
    use_grid_mask: bool = True
    full_history_status: bool = False
    save_calibration: bool = True
    image_cache_codec: str = "raw" # "webp_lossless"
    hidden_dim: int = 192
    decoder_depth: int = 3
    num_heads: int = 6
    num_modes: int = 20
    is_seg_decoder: bool = True
    action_len: int = 4
    action_overlap: int = 2
    prior_context_type: str = "token_cross_attn"
    anchor_path: Optional[str] = None
    supervision_mode: str = "offline_teacher"
    online_teacher_mode: str = "off"
    teacher_type: str = "world4scorer"
    teacher_checkpoint_path: Optional[str] = None
    use_cached_teacher_scene: bool = False
    teacher_device: str = "auto"
    cache_features_enabled: bool = True
    feature_cache_path: Optional[str] = None
    cache_teacher_targets: bool = True
    teacher_cache_tag: Optional[str] = None
    pdm_refined_cache_path: Optional[str] = None
    snapshot_checkpoint_path: Optional[str] = None
    snapshot_tag: Optional[str] = None
    max_teacher_positives: int = 8
    gt_majority_mass: float = 0.6
    positive_weight_mode: str = "uniform"
    positive_temperature: float = 1.
    gate_nc: float = .90
    gate_dac: float = .90
    gate_ttc: float = .80
    gate_ddc: float = .85
    min_pairwise_distance: float = .25
    dedup_lat_scale: float = .9
    dedup_lon_ratio: float = .10
    dedup_lon_min: float = 1.
    max_step_distance: float = 15.
    max_speed_change: float = 6.
    selector_type: str = "drivor_quality"
    selector_num_layers: int = 2
    use_aux_quality_loss: Optional[bool] = None
    validate_student_scores: bool = False
    rec_weight: float = 1.
    drift_weight: float = .05
    consistency_weight: float = .1
    quality_weight: float = 1.
    anchor_cls_weight: float = 6.
    temperatures: Tuple[float, ...] = (.02, .05, .2)
    train_epochs: int = 20
    warm_up_epoch: Optional[int] = None
    visual_lr_multiplier: float = 0.5
    weight_decay: float = .0001
    use_ema: bool = True
    architecture_mode: str = "baseline"
    use_future_emb_loss: bool = False
    realized_future_emb_path: Optional[str] = None
    future_loss_weight: float = 1.0
    rank_loss_weight: float = 0.5
    rank_temperature: float = 1.0
    repair_weight: float = 0.0  # Accepted for compatibility with old Hydra configs.
    relaxed_wta_eps: float = .05
    latent_distill_weight: float = .5
    freeze_proposal_frontend: bool = False
    frontier_weight: float = 1.
    hard_negative_count: int = 4
    hard_negative_weight: float = .25
    latent_utility_weight: float = 1.
    pdm_aux_weight: float = .1
    pdm_failure_weight: float = 4.
    pdm_prior_anchor_weight: float = .5
    pdm_trunk_lr_multiplier: float = .1
    pdm_patience: int = 10
    frontier_folds: int = 3
    frontier_metric_cache_path: Optional[str] = None
    frontier_ready_file: Optional[str] = None
    frontier_step: str = "build"
    frontier_device: str = "cuda"
    frontier_producer_epochs: int = 20
    frontier_prior_weight: float = 1.2
    frontier_regret_weight: float = 1.5
    frontier_regret_temperature: float = 0.04
    frontier_safe_scene_weight: float = 0.25
    frontier_sasc_weight: float = 0.4
    frontier_distill_weight: float = 1.0
    frontier_ref_lr_multiplier: float = 0.15
    frontier_adapter_lr_multiplier: float = 2.0
    frontier_consensus_weight: float = 1.0
    frontier_val_bins: int = 4
    freeze_vision: bool = False
    scene_tokens_cache_path: Optional[str] = None
    debug_check_finite: bool = False

    def __post_init__(self):
        import math
        import re
        if self.train_epochs < 1:
            raise ValueError("train_epochs must be positive")
        if self.warm_up_epoch is None:
            self.warm_up_epoch = min(3, self.train_epochs - 1)
        if not 0 <= self.warm_up_epoch < self.train_epochs:
            raise ValueError("warm_up_epoch must be in [0, train_epochs)")
        if self.selector_num_layers < 1 or not math.isfinite(self.visual_lr_multiplier) or self.visual_lr_multiplier <= 0:
            raise ValueError("Invalid selector depth or visual learning rate multiplier")
        for name in ("rec_weight", "drift_weight", "consistency_weight", "quality_weight",
                     "anchor_cls_weight", "weight_decay", "future_loss_weight", "rank_loss_weight", "repair_weight",
                     "latent_distill_weight", "dedup_lat_scale", "dedup_lon_ratio",
                     "frontier_weight", "hard_negative_weight", "latent_utility_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        choices = {
            "architecture_mode": ("baseline", "crzr"),
            "visual_init_mode": ("world4scorer", "drivor", "dinov2"),
            "prior_context_type": ("token_cross_attn", "cam_projective_attn"),
            "supervision_mode": ("offline_teacher", "online_teacher", "offline_pdm", "pdm_selector", "frontier_pdm", "gt_only"),
            "online_teacher_mode": ("off", "score_student_only", "full_online"),
            "teacher_type": ("world4scorer", "drivor"),
            "positive_weight_mode": ("uniform", "utility_softmax"),
            "selector_type": ("drivor_quality", "anchor_cls"),
            "image_cache_codec": ("webp_lossless", "jpeg95", "jpeg92", "raw"),
            "frontier_step": ("plan", "vision", "w4s-scene", "build", "smoke"),
        }
        for field, values in choices.items():
            if getattr(self, field) not in values:
                raise ValueError(f"{field} must be one of {values}")
        if tuple(self.camera_names) != ("cam_f0", "cam_b0", "cam_l0", "cam_r0") or self.ego_dim != 11:
            raise ValueError("Released four-camera weights require F0/B0/L0/R0 and 11 ego features")
        if self.backbone_name.removeprefix("timm/") != "vit_small_patch14_reg4_dinov2.lvd142m":
            raise ValueError("Expected the released DINOv2 ViT-S/14 with four registers")
        if len(self.image_size) != 2 or any(n <= 0 or n % 14 for n in self.image_size):
            raise ValueError("image_size must contain positive multiples of the DINOv2 patch size (14)")
        if self.trajectory_sampling is not None and (
            self.trajectory_sampling.num_poses != 8 or self.trajectory_sampling.interval_length != .5
        ):
            raise ValueError("DinoDrift uses eight poses at 0.5 s")
        if not (2 <= self.num_modes <= 20 and self.decoder_depth >= 1 and self.lora_rank > 0
                and self.hidden_dim > 0 and self.scene_dim > 0 and self.num_heads > 0
                and self.num_scene_tokens_per_cam > 0 and self.hidden_dim % self.num_heads == 0
                and self.hidden_dim % 2 == 0 and self.scene_dim % 4 == 0):
            raise ValueError("Invalid number of modes or incompatible attention dimensions")
        if not 0 <= self.action_overlap < self.action_len <= 8 or (8-self.action_len) % (self.action_len-self.action_overlap):
            raise ValueError("Segments must tile eight poses with the configured overlap")
        if self.prior_context_type == "cam_projective_attn" and not self.save_calibration:
            raise ValueError("Projected attention requires camera calibration")
        if self.max_teacher_positives < 0 or not 0 < self.gt_majority_mass < 1:
            raise ValueError("Invalid teacher pool size or GT mass")
        if not all(0 <= v <= 1 for v in (self.gate_nc, self.gate_dac, self.gate_ttc, self.gate_ddc)):
            raise ValueError("Safety gate probabilities must be in [0,1]")
        if not math.isfinite(self.rank_temperature) or self.rank_temperature <= 0:
            raise ValueError("rank_temperature must be finite and positive")
        if not isinstance(self.hard_negative_count, int) or not 0 <= self.hard_negative_count <= 32:
            raise ValueError("hard_negative_count must be an integer from 0 to 32")
        if self.freeze_proposal_frontend and (
            self.supervision_mode not in ("offline_teacher", "online_teacher") or self.snapshot_tag
        ):
            raise ValueError("Frozen-proposal distillation requires native or online teacher supervision")
        if self.use_future_emb_loss and self.architecture_mode != "crzr":
            raise ValueError("use_future_emb_loss requires architecture_mode='crzr'")
        if self.freeze_vision and self.architecture_mode != "crzr":
            raise ValueError("freeze_vision requires architecture_mode='crzr'")
        if self.supervision_mode == "frontier_pdm":
            if self.architecture_mode != "crzr" or self.num_modes != 20:
                raise ValueError("Frontier PDM mode requires the 20-mode CRZR configuration")
            if self.frontier_folds < 2 or self.frontier_producer_epochs < 1:
                raise ValueError("frontier_folds must be >= 2 and frontier_producer_epochs must be positive")
            if (not math.isfinite(self.frontier_prior_weight) or self.frontier_prior_weight < 0
                    or not math.isfinite(self.frontier_regret_weight) or self.frontier_regret_weight < 0
                    or not math.isfinite(self.frontier_regret_temperature) or self.frontier_regret_temperature <= 0
                    or not 0.0 <= self.frontier_safe_scene_weight <= 1.0
                    or not math.isfinite(self.frontier_sasc_weight) or self.frontier_sasc_weight < 0
                    or not math.isfinite(self.frontier_distill_weight) or self.frontier_distill_weight < 0
                    or not math.isfinite(self.frontier_ref_lr_multiplier) or self.frontier_ref_lr_multiplier <= 0
                    or not math.isfinite(self.frontier_adapter_lr_multiplier) or self.frontier_adapter_lr_multiplier <= 0
                    or not 0.0 <= self.frontier_consensus_weight <= 1.0
                    or self.frontier_val_bins < 2):
                raise ValueError("Invalid Frontier prior, regret, sasc, distill, consensus, val_bins or LR parameters")
        if self.supervision_mode == "pdm_selector":
            if self.architecture_mode != "crzr" or self.teacher_type != "world4scorer" or self.num_modes != 20:
                raise ValueError("Fixed-pool PDM training requires the 20-mode CRZR World4Scorer configuration")
            if not math.isfinite(self.pdm_failure_weight) or self.pdm_failure_weight <= 0:
                raise ValueError("pdm_failure_weight must be positive and finite")
            if (not math.isfinite(self.pdm_aux_weight) or self.pdm_aux_weight < 0 or self.pdm_patience < 1
                    or not math.isfinite(self.pdm_prior_anchor_weight) or self.pdm_prior_anchor_weight < 0
                    or not math.isfinite(self.pdm_trunk_lr_multiplier) or self.pdm_trunk_lr_multiplier <= 0):
                raise ValueError("Invalid PDM auxiliary weight, anchor weight, trunk LR multiplier, or patience")
        if self.architecture_mode == "crzr":
            if (self.selector_type != "drivor_quality" or self.selector_num_layers != 2 or
                    not self.is_seg_decoder or (self.action_len, self.action_overlap) != (4, 2)):
                raise ValueError("CRZR requires the two-layer quality selector and length-4 segments with overlap 2")
            if self.snapshot_tag:
                raise ValueError("CRZR requires online teacher scoring or native cache, not snapshot labels")
        if any(not math.isfinite(v) or v <= 0 for v in (
            self.max_step_distance, self.max_speed_change, self.positive_temperature, self.dedup_lon_min, *self.temperatures
        )) or not self.temperatures or not self.min_pairwise_distance >= 0 or not 0 <= self.relaxed_wta_eps <= 1:
            raise ValueError("Invalid temperature or trajectory filter thresholds")
        for tag in (self.teacher_cache_tag, self.snapshot_tag):
            if tag and not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
                raise ValueError("Cache tags must be filename components")
        if self.snapshot_checkpoint_path and not self.snapshot_tag:
            raise ValueError("Set snapshot_tag to identify the student checkpoint in the cache")
        if self.snapshot_tag and (self.full_online or self.online_teacher_mode != "off"):
            raise ValueError("Select cached snapshots or online student labels for a training run")

    @property
    def full_online(self):
        return self.supervision_mode == "online_teacher" or self.online_teacher_mode == "full_online"

    @property
    def need_native_labels(self):
        return self.supervision_mode in ("offline_teacher", "online_teacher") or self.use_quality

    @property
    def online_native_labels(self):
        return self.full_online and self.need_native_labels

    @property
    def use_quality(self):
        if self.selector_type == "drivor_quality":
            return True
        if self.use_aux_quality_loss is not None:
            return self.use_aux_quality_loss
        return self.supervision_mode in ("offline_teacher", "online_teacher") or self.online_teacher_mode != "off"

    def score_student_online(self, training):
        online = self.online_teacher_mode in ("score_student_only", "full_online")
        if self.architecture_mode == "crzr" and self.full_online:
            online = True
        return self.use_quality and online and (training or self.validate_student_scores)
