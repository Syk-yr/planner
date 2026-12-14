"""NAVSIM adapter for the independent four-camera Drift planner."""
import math
from pathlib import Path

import torch

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SensorConfig, Trajectory
from navsim.planning.training.abstract_feature_target_builder import AbstractTargetBuilder

from .dino_drift_config import DinoDriftConfig
from .training import TrainableEMA, WarmupCosine, SetScheduleDuration, optimizer_groups
from .dino_drift_features import (
    DinoDriftFeatureBuilder, DinoDriftFutureEmbTargetBuilder, DinoDriftTargetBuilder, DinoDriftTeacherTargetBuilder,
)


class _CachedPdmTarget(AbstractTargetBuilder):
    def __init__(self, config):
        self.config = config

    def get_unique_name(self):
        return "pdm_refined_target_v3_8x0.5_k8"

    def compute_targets(self, scene):
        from navsim.planning.training.dataset import load_feature_target_from_pickle
        root = self.config.pdm_refined_cache_path or self.config.feature_cache_path
        if not root:
            raise ValueError("offline_pdm requires a root containing the existing eight-pose PDM target caches")
        metadata = scene.scene_metadata
        path = Path(root) / metadata.log_name / metadata.initial_token / (self.get_unique_name() + ".gz")
        payload = load_feature_target_from_pickle(path)
        poses, valid = payload["refined_trajectories"], payload["refined_trajectories_valid"]
        if poses.shape != (8, 8, 3) or valid.shape != (8,) or not poses[valid.bool()].isfinite().all():
            raise ValueError(f"Invalid padded eight-pose PDM targets in {path}")
        return payload


def _model_keys(state):
    trimmed = {}
    for name, value in state.items():
        while name.startswith(("module.", "agent.", "_model.")):
            name = name.split(".", 1)[1]
        trimmed[name] = value
    return trimmed


def _detect_frontier_arch(raw):
    if any(k.startswith("final_selector.ref.vision.") for k in raw):
        return "wm_dual_vit"
    if any(k.startswith("final_selector.ref.") for k in raw):
        return "wm_shared_vit"
    if "final_selector.delta_head.weight" in raw:
        return "crzr_res"
    if "final_selector.pdm_head.weight" in raw:
        return "pointwise"
    return None


class DinoDriftAgent(AbstractAgent):
    def __init__(self, config: DinoDriftConfig, builders_only=False, pdm_selection=False,
                 teacher_selection=False, checkpoint_path=None, resume_path=None, lr=2e-4):
        # NAVSIM's evaluation-only scene interface excludes teacher diagnostics from sensor-only submissions.
        super().__init__(requires_scene=teacher_selection)
        import os
        if os.environ.get("DINO_CPU_AFFINITY"):
            from .cache_by_log import apply_cpu_affinity
            apply_cpu_affinity(os.environ["DINO_CPU_AFFINITY"])
        self.config = config
        self.builders_only = builders_only
        self.requires_metric_cache = pdm_selection
        self.teacher_selection = teacher_selection
        self.checkpoint_path = checkpoint_path
        self._resume_dir = str(Path(resume_path).resolve().parent) if resume_path else None
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be positive and finite")
        self.lr = lr
        self._loaded_path = None
        self._legacy_optimizer = False
        if pdm_selection and teacher_selection:
            raise ValueError("Choose the PDM oracle or the teacher for this evaluation")
        self._teacher = None
        self._model = None
        self.frontier_audit_bundle = None
        if not builders_only:
            from .dino_drift_model import DinoDriftModel
            if checkpoint_path or resume_path:
                self._load_checkpoint(resume_path or checkpoint_path, resume=bool(resume_path))
            elif config.freeze_proposal_frontend:
                raise ValueError("Frozen-proposal distillation needs a trained planner checkpoint_path")
            elif config.supervision_mode in ("pdm_selector", "frontier_pdm"):
                raise ValueError(f"{config.supervision_mode} training needs the frozen CRZR source checkpoint")
            elif config.freeze_vision:
                raise ValueError("freeze_vision training needs the frozen CRZR source checkpoint_path")
            elif config.visual_init_mode == "dinov2" or config.visual_pretrained_ckpt or config.teacher_checkpoint_path:
                self._model = DinoDriftModel(config)
            # Deployment code may set checkpoint_path immediately before initialize().

    def name(self):
        return type(self).__name__

    def _load_checkpoint(self, path, *, resume=False):
        from dataclasses import replace
        from .dino_drift_model import DinoDriftModel

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        raw = _model_keys(checkpoint.get("state_dict", checkpoint))
        legacy = "decoder.context.query.weight" in raw
        architecture = "crzr" if "selector.prefix_encoder.0.weight" in raw else "baseline"
        detected_frontier_arch = _detect_frontier_arch(raw)
        pointwise_pdm = detected_frontier_arch is not None
        frontier_pdm = pointwise_pdm or self.config.supervision_mode == "frontier_pdm"
        saved_frontier = (not pointwise_pdm) and ("final_selector.q_null_1" in raw)
        frontier = (not frontier_pdm) and (saved_frontier or self.config.freeze_proposal_frontend)
        saved_pool = any(k.startswith("prior_selector.") for k in raw)
        fixed_pool = (not frontier_pdm) and (saved_pool or self.config.supervision_mode == "pdm_selector")
        if self.config.architecture_mode == "crzr" and architecture != "crzr":
            raise ValueError("Configured architecture_mode='crzr', but checkpoint contains baseline weights")
        frozen_vision_init = self.config.freeze_vision and not frontier_pdm and not frontier and not fixed_pool
        if frozen_vision_init and not resume:
            # Load ONLY frozen vision + view_embedding from full CRZR EMA; keep decoder & selector freshly initialized.
            ema = _model_keys(checkpoint["ema_state_dict"]) if "ema_state_dict" in checkpoint else None
            if not ema:
                raise ValueError("freeze_vision requires a source CRZR checkpoint with EMA state")
            raw.update(ema)
            self._model = DinoDriftModel(self.config, initialize_visual=False)
            vision_keys = {k for k in self._model.state_dict() if k.startswith("vision.") or k == "view_embedding"}
            missing = vision_keys - raw.keys()
            if missing:
                raise ValueError(f"Source checkpoint missing frozen vision keys: {sorted(missing)[:5]}")
            self._model.load_state_dict({k: raw[k] for k in vision_keys}, strict=False)
            self._model.vision.requires_grad_(False)
            if self._model.view_embedding is not None:
                self._model.view_embedding.requires_grad_(False)
            self._model.train(self._model.training)
            self._loaded_path = str(path)
            return
        readout_keys = ("selector.future_readout_2s.weight", "selector.future_readout_2s.bias",
                        "selector.latent_readout.weight")
        with_future = (not frontier and not frontier_pdm) and (resume or fixed_pool) and readout_keys[0] in raw
        with_latent = (not frontier and not frontier_pdm) and (resume or fixed_pool) and readout_keys[2] in raw
        if fixed_pool and not frontier and self.config.latent_distill_weight and not with_latent:
            raise ValueError("PDM latent distillation requires the training checkpoint with selector.latent_readout")
        legacy_prefix = architecture == "crzr" and "selector.scene_attention.0.self_attn.in_proj_weight" in raw
        ego_key = "selector.ego_projection.weight" if "selector.ego_projection.weight" in raw else "decoder.ego_projection.weight"
        ego_width = raw[ego_key].shape[1]
        if ego_width not in (self.config.ego_dim, 4 * self.config.ego_dim):
            raise ValueError(f"Unsupported checkpoint ego input width {ego_width}")
        frontier_readouts = "final_selector.base_readout.weight" in raw
        use_latent = with_latent or (frontier and (not saved_frontier or frontier_readouts))
        source_selector = self.config.selector_type
        source_aux = self.config.use_aux_quality_loss
        if frontier:
            source_selector = "anchor_cls" if "anchor_selector.0.weight" in raw else "drivor_quality"
            source_aux = any(k.startswith("selector.") for k in raw)
        mode = "frontier_pdm" if frontier_pdm else ("pdm_selector" if fixed_pool and not frontier else self.config.supervision_mode)
        resolved_arch = detected_frontier_arch or self.config.frontier_arch
        self.config = replace(self.config, architecture_mode=architecture, freeze_proposal_frontend=frontier,
                              selector_type=source_selector, use_aux_quality_loss=source_aux,
                              supervision_mode=mode, frontier_arch=resolved_arch,
                              full_history_status=ego_width == 4 * self.config.ego_dim,
                              use_future_emb_loss=with_future,
                              latent_distill_weight=self.config.latent_distill_weight if use_latent else 0.)
        if legacy and self.config.selector_type == "anchor_cls" and self.config.use_aux_quality_loss is None:
            self.config = replace(self.config, use_aux_quality_loss=any(key.startswith("selector.") for key in raw))
        source_config = replace(self.config, freeze_proposal_frontend=False) if frontier else self.config
        self._model = DinoDriftModel(source_config, initialize_visual=False, legacy=legacy,
                                     legacy_prefix=legacy_prefix, with_latent_readout=with_latent)
        self._model.config = self.config
        if saved_pool and not frontier_pdm:
            self._model.enable_fixed_pool()
        if pointwise_pdm:
            self._model.enable_pointwise_frontier_scorer(load_w4s=False)
        elif saved_frontier:
            self._model.enable_frontier_selector(with_readouts=frontier_readouts)
        if resume:
            if frontier and not saved_frontier:
                raise ValueError("Use agent.checkpoint_path to start from a source planner and ckpt_path to resume distillation")
            if fixed_pool and not saved_pool:
                raise ValueError("Use checkpoint_path to warm-start from CRZR and ckpt_path to resume a PDM run")
            if frontier_pdm and not pointwise_pdm:
                raise ValueError("Use agent.checkpoint_path to start from CRZR and ckpt_path to resume a Frontier run")
            if self.config.freeze_vision:
                self._model.vision.requires_grad_(False)
                if self._model.view_embedding is not None:
                    self._model.view_embedding.requires_grad_(False)
            # Lightning restores live weights, optimizer, scheduler, and callback state together.
            self._legacy_optimizer = bool(checkpoint.get("optimizer_states") and
                                          len(checkpoint["optimizer_states"][0]["param_groups"]) == 1 and legacy)
            return
        need_source_ema = (fixed_pool and not saved_pool) or (frontier_pdm and not pointwise_pdm)
        use_ema = self.config.use_ema or need_source_ema
        ema = _model_keys(checkpoint["ema_state_dict"]) if use_ema and "ema_state_dict" in checkpoint else None
        if need_source_ema and not ema:
            raise ValueError("The frozen CRZR producer needs the source EMA state")
        if architecture == "crzr" and (not fixed_pool or frontier or frontier_pdm):
            unused = list(readout_keys)
            if frontier and saved_pool:
                unused.extend("prior_" + key for key in readout_keys)
            for key in unused:
                raw.pop(key, None)
                if ema is not None:
                    ema.pop(key, None)
        if ema is not None:
            learned = {name for name, p in self._model.named_parameters() if p.requires_grad}
            frozen_vision_learned = {name for name in learned if not name.startswith("vision.") and name != "view_embedding"}
            if ema.keys() not in (raw.keys(), learned, frozen_vision_learned) or not ema.keys() <= raw.keys():
                raise ValueError("Incomplete student EMA checkpoint")
            raw.update(ema)
        self._model.load_state_dict(raw, strict=True)
        if fixed_pool and not saved_pool:
            self._model.enable_fixed_pool()
        if frontier_pdm and not pointwise_pdm:
            self._model.enable_pointwise_frontier_scorer(load_w4s=True)
        elif frontier and not saved_frontier:
            self._model.enable_frontier_selector(with_readouts=self.config.latent_distill_weight > 0)
        self._loaded_path = str(path)

    def initialize(self):
        if self.builders_only or not self.checkpoint_path:
            raise ValueError("NAVSIM evaluation requires a trained DinoDrift checkpoint_path")
        if self._loaded_path != str(self.checkpoint_path):
            self._load_checkpoint(self.checkpoint_path)
        final_selector = getattr(self._model, "final_selector", None)
        if final_selector is not None:
            self._teacher = None
            if hasattr(final_selector, "base_readout"):
                del final_selector.base_readout, final_selector.diff_readout
        self.eval()
        if torch.cuda.is_available():
            self.to(torch.device("cuda", torch.cuda.current_device()))

    def get_sensor_config(self):
        cfg = self.config
        if self.builders_only and not cfg.cache_features_enabled and (
            cfg.feature_cache_path or (cfg.use_future_emb_loss and not cfg.cache_teacher_targets and not cfg.snapshot_tag)
        ):
            return SensorConfig.build_no_sensors()
        return SensorConfig(cam_f0=[3], cam_b0=[3], cam_l0=[3], cam_r0=[3],
                            cam_l1=False, cam_l2=False, cam_r1=False, cam_r2=False, lidar_pc=False)

    def get_feature_builders(self):
        if self.builders_only and not self.config.cache_features_enabled:
            return []
        return [DinoDriftFeatureBuilder(self.config)]

    def get_target_builders(self):
        cfg = self.config
        if (self.builders_only and cfg.use_future_emb_loss and not cfg.cache_features_enabled
                and not cfg.cache_teacher_targets and not cfg.snapshot_tag):
            return [DinoDriftFutureEmbTargetBuilder(cfg)]
        targets = []
        if not cfg.freeze_proposal_frontend and (not self.builders_only or cfg.cache_features_enabled):
            targets.append(DinoDriftTargetBuilder())
        if cfg.supervision_mode == "offline_pdm":
            targets.append(_CachedPdmTarget(cfg))
        need_native = cfg.need_native_labels and not cfg.full_online
        if need_native and (not self.builders_only or cfg.cache_teacher_targets):
            targets.append(DinoDriftTeacherTargetBuilder(cfg))
        if cfg.snapshot_tag and (self.builders_only or cfg.use_quality):
            targets.append(DinoDriftTeacherTargetBuilder(cfg, snapshot=True))
        if cfg.use_future_emb_loss and not self.builders_only:
            targets.append(DinoDriftFutureEmbTargetBuilder(cfg))
        if self.builders_only and not targets and not self.get_feature_builders():
            raise ValueError("No feature or target builder enabled for this cache pass")
        return targets

    def forward(self, features, targets=None):
        if self._model is None:
            raise RuntimeError("Planning requires initialized student weights or a configured visual initialization checkpoint")
        from .dino_drift_model import is_frontier_replay_batch
        frontier_replay = self.config.freeze_proposal_frontend and is_frontier_replay_batch(features, targets)
        needs_teacher = (
            not frontier_replay
            and self.config.supervision_mode not in ("pdm_selector", "frontier_pdm")
            and targets is not None
            and (self.config.freeze_proposal_frontend or self.config.online_native_labels
                 or self.config.score_student_online(self.training))
        )
        eval_teacher = targets is None and self.teacher_selection
        if (needs_teacher or eval_teacher) and self._teacher is None:
            from .teacher_adapter import TeacherAdapter
            self._teacher = TeacherAdapter(self.config)
        return self._model(features, targets, self._teacher, teacher_selection=eval_teacher)

    def compute_loss(self, features, targets, predictions):
        return predictions["losses"]

    @torch.no_grad()
    def _predict(self, agent_input):
        if self._model is None:
            raise RuntimeError("Initialize the agent with a trained student checkpoint before inference")
        self.eval()
        device = next(self._model.parameters()).device
        features = DinoDriftFeatureBuilder(self.config).compute_features(agent_input)
        return self.forward({k: v.unsqueeze(0).to(device) for k, v in features.items()})

    def _trajectory(self, poses):
        sampling = self.config.trajectory_sampling
        return Trajectory(poses, sampling) if sampling is not None else Trajectory(poses)

    def compute_trajectory(self, agent_input, scene=None):
        if self.requires_metric_cache:
            raise RuntimeError("PDM oracle evaluation requires compute_trajectory_candidates and the metric cache")
        if self.teacher_selection and scene is None:
            raise RuntimeError("Teacher reranking is available only in offline scene evaluation")
        poses = self._predict(agent_input)["trajectory"][0].float().cpu().numpy()
        return self._trajectory(poses)

    def compute_trajectory_candidates(self, agent_input):
        poses = self._predict(agent_input)["trajectory_candidates"][0].float().cpu().numpy()
        return [self._trajectory(p) for p in poses]

    def get_optimizers(self):
        if self._model is None:
            raise ValueError("Set a visual initialization or student checkpoint before training")
        if not self._legacy_optimizer:
            groups = optimizer_groups(self._model, self.lr, self.config)
            optimizer = torch.optim.AdamW(groups, lr=self.lr)
            scheduler = WarmupCosine(optimizer, min(1., 1e-6 / self.lr))
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
        # Pre-migration Lightning optimizer states have a single group and an epoch schedule.
        optimizer = torch.optim.AdamW((p for p in self.parameters() if p.requires_grad),
                                      lr=self.lr, weight_decay=self.config.weight_decay)
        epochs = max(1, self.config.train_epochs)
        warm = min(self.config.warm_up_epoch, epochs)
        floor = min(1., 1e-6 / self.lr)
        def factor(epoch):
            if epoch < warm:
                return (epoch + 1) / warm
            progress = min(1., (epoch - warm) / max(1, epochs - warm))
            return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
        return {"optimizer": optimizer, "lr_scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, factor)}

    def get_training_callbacks(self):
        callbacks = [] if self._legacy_optimizer else [SetScheduleDuration()]
        if self.config.use_ema:
            callbacks.append(TrainableEMA())
        if self.config.supervision_mode == "frontier_pdm":
            from pytorch_lightning.callbacks import ModelCheckpoint
            from .frontier_recording import build_frontier_audit_callback
            callbacks.extend([
                ModelCheckpoint(dirpath=self._resume_dir, monitor="val/selected_pdms", mode="max",
                                save_top_k=1, save_last=True,
                                filename="epoch={epoch:02d}-pdms={val/selected_pdms:.5f}",
                                auto_insert_metric_name=False),
                build_frontier_audit_callback(),
            ])
        elif self.config.supervision_mode == "pdm_selector":
            from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
            monitor = "val/selected_pdms"
            callbacks.extend([
                ModelCheckpoint(dirpath=self._resume_dir, monitor=monitor, mode="max", save_top_k=1, save_last=True,
                                filename="epoch={epoch:02d}-pdms={val/selected_pdms:.5f}",
                                auto_insert_metric_name=False),
                EarlyStopping(monitor=monitor, mode="max", patience=self.config.pdm_patience),
            ])
        return callbacks
