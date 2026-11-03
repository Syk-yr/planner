"""NAVSIM agent for the Drift planner.

The agent wires the DiffusionDrive sensor pipeline (camera / LiDAR / BEV
backbone, feature caching, Lightning training, PDM evaluation) to the migrated
Drift decoders (``ModeDecoder23`` / ``SegModeDecoder23``).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Union

import torch
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.drift.drift_config import DriftConfig
from navsim.agents.drift.drift_features import DriftFeatureBuilder,DriftTargetBuilder,DriftRefinedTargetBuilder
from navsim.agents.drift.drift_model import DriftModel
from navsim.agents.drift.drift_training import DriftTrainingCallback
from navsim.agents.drift.drift_loss import transfuser_loss
from navsim.agents.drift.drift_scheduler import WarmupCosLR
from navsim.common.dataclasses import Trajectory
from navsim.common.dataclasses import AgentInput
from navsim.agents.drift.drift_dataclasses import SensorConfig
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder
import torch.optim as optim


def build_from_configs(obj, cfg: DictConfig, **kwargs):
    if cfg is None:
        return None
    cfg = cfg.copy()
    if isinstance(cfg, DictConfig):
        OmegaConf.set_struct(cfg, False)
    type = cfg.pop("type")
    return getattr(obj, type)(**cfg, **kwargs)


class DriftAgent(AbstractAgent):
    """Agent interface for the Drift planner."""

    requires_metric_cache = False  # Learned mode selection uses only model inputs.

    scene_loader_class = SceneLoader

    def __init__(
        self,
        config: DriftConfig,
        lr: float,
        checkpoint_path: Optional[str] = None,
        pretrained_path: Optional[str] = None,
        pdm_selection: bool = False,
    ):
        super().__init__()
        if not isinstance(pdm_selection, bool):
            raise TypeError("pdm_selection must be a boolean")
        self.requires_metric_cache = pdm_selection
        self._config = config
        self._lr = lr
        self._checkpoint_path = checkpoint_path
        self._validate_refined_supervision()
        model_config = copy.copy(config)
        if checkpoint_path:
            model_config.image_pretrained = False  # complete checkpoints already contain the backbone
        self._model = DriftModel(model_config)
        if pretrained_path:
            self._load_checkpoint(pretrained_path, strict=False)
        self._load_checkpoint(checkpoint_path)

    def _validate_refined_supervision(self) -> None:
        mode = getattr(self._config, "refined_supervision", "none")
        if mode not in ("none", "multimodal"):
            raise ValueError(f"Unknown refined_supervision: {mode!r}")

    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def initialize(self) -> None:
        """Inherited, see superclass."""
        self._load_checkpoint(self._checkpoint_path)

    # ------------------------------------------------------------------
    # NAVSIM interface
    # ------------------------------------------------------------------
    def get_sensor_config(self) -> SensorConfig:
        """Inherited, see superclass."""
        # Drift reuses the Transfuser feature builder: three front cameras + LiDAR.
        return SensorConfig.build_front_sensors(include=[3])

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        """Inherited, see superclass."""
        return [DriftFeatureBuilder(config=self._config)]

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        """Inherited, see superclass."""
        self._validate_refined_supervision()
        builders = [DriftTargetBuilder(config=self._config)]
        if self._config.use_refine and self._config.refined_supervision == "multimodal":
            if not getattr(self._config, "pdm_refined_cache_path", None):
                raise ValueError("pdm_refined_cache_path is required when refined_supervision is enabled")
            builders.append(DriftRefinedTargetBuilder(config=self._config))
        return builders

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        targets: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        return self._model(features, targets=targets)

    def compute_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        predictions: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass.

        Lightning uses ``loss`` for back-propagation and logs every other entry.
        """
        if "loss" in predictions:
            loss_dict = {"loss": predictions["loss"]}
            for key, value in predictions.items():
                if key != 'loss' and torch.is_tensor(value) and value.ndim == 0:
                    loss_dict[key] = value.detach()
            return loss_dict

        # Same validation trajectory term as DiffusionDrive: L1 of the logit-
        # selected trajectory, with the outer trajectory_weight. ADEs are diagnostics.
        if getattr(self._config, "use_perception_supervision", True):
            losses = transfuser_loss(targets, predictions, self._config)
        else:
            trajectory_loss = self._config.trajectory_weight * torch.nn.functional.l1_loss(predictions["trajectory"], targets["trajectory"])
            losses = {"loss": trajectory_loss, "trajectory_loss": trajectory_loss}
        error = predictions["trajectory_candidates"] - targets["trajectory"][:, None]
        heading = torch.atan2(error[..., 2].sin(), error[..., 2].cos()).abs().mean()
        all_ade = error[..., :2].norm(dim=-1).mean(dim=-1)
        selected_ade = (predictions["trajectory"][..., :2] - targets["trajectory"][..., :2]).norm(dim=-1).mean()
        return {**losses,
                "selected_ade": selected_ade, "all_mode_heading_error": heading,
                "oracle_ade": all_ade.min(dim=1).values.mean(), "all_mode_ade": all_ade.mean(),
                "worst_mode_ade": all_ade.max(dim=1).values.mean()}

    def _compute_trajectory_outputs(self, agent_input: AgentInput) -> Dict[str, torch.Tensor]:
        """Run sensor-only inference once for either selected or candidate trajectories."""
        self.eval()
        features: Dict[str, torch.Tensor] = {}
        for builder in self.get_feature_builders():
            features.update(builder.compute_features(agent_input))
        device = next(self._model.parameters()).device
        features = {key: value.unsqueeze(0).to(device) for key, value in features.items()}
        with torch.no_grad():
            return self.forward(features)

    def compute_trajectory_candidates(self, agent_input: AgentInput) -> List[Trajectory]:
        """Return all generated trajectories without GT or metric-cache context."""
        predictions = self._compute_trajectory_outputs(agent_input)
        poses = predictions["trajectory_candidates"].squeeze(0).cpu().numpy()
        return [Trajectory(candidate, self._config.trajectory_sampling) for candidate in poses]

    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        """Return the trajectory selected by the learned classification head."""
        if self.requires_metric_cache:
            raise RuntimeError("PDM selection requires metric cache; use run_pdm_score.py")
        predictions = self._compute_trajectory_outputs(agent_input)
        poses = predictions["trajectory"].squeeze(0).cpu().numpy()
        return Trajectory(poses, self._config.trajectory_sampling)

    # ------------------------------------------------------------------
    # optimisation
    # ------------------------------------------------------------------
    def get_optimizers(self) -> Union[Optimizer, Dict[str, Union[Optimizer, LRScheduler]]]:
        """Inherited, see superclass."""
        return self.get_coslr_optimizers()

    def get_coslr_optimizers(self):
        optimizer_cfg = DictConfig(
            dict(
                type=self._config.optimizer_type,
                lr=self._lr,
                weight_decay=self._config.weight_decay,
                paramwise_cfg=self._config.opt_paramwise_cfg,
            )
        )
        with open_dict(optimizer_cfg):
            paramwise_cfg = optimizer_cfg.pop("paramwise_cfg", None)

        if paramwise_cfg:
            params = []
            param_groups = [[] for _ in paramwise_cfg["name"]]
            for name, value in self._model.named_parameters():
                if not value.requires_grad:
                    continue
                in_param_group = True
                for i, (pattern, _) in enumerate(paramwise_cfg["name"].items()):
                    if pattern in name:
                        param_groups[i].append(value)
                        in_param_group = False
                        break
                if in_param_group:
                    params.append(value)
        else:
            params = self._model.parameters()

        optimizer = build_from_configs(optim, optimizer_cfg, params=params)
        optimizer.param_groups[0]["lr_scale"] = 1.0
        if paramwise_cfg:
            for group, (_, group_cfg) in zip(param_groups, paramwise_cfg["name"].items()):
                cfg = {}
                if "lr_mult" in group_cfg:
                    cfg["lr"] = optimizer_cfg["lr"] * group_cfg["lr_mult"]
                cfg["lr_scale"] = group_cfg.get("lr_mult", 1.0)
                optimizer.add_param_group({"params": group, **cfg})

        scheduler = WarmupCosLR(
            optimizer=optimizer,
            lr=self._lr,
            min_lr=1e-6,
            epochs=self._config.train_epochs,
            warmup_epochs=self._config.warm_up_epoch,
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def get_training_callbacks(self) -> List[pl.Callback]:
        """Inherited, see superclass."""
        return [DriftTrainingCallback(self._config.use_ema)]

    # ------------------------------------------------------------------
    # checkpoint loading
    # ------------------------------------------------------------------
    def _load_checkpoint(self, checkpoint_path: Optional[str], strict: bool = True) -> None:
        if not checkpoint_path:
            return
        checkpoint: Any = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict):
            if self._config.use_ema and "ema_state_dict" in checkpoint:
                checkpoint = checkpoint["ema_state_dict"]
            elif "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]
            elif "ema_state_dict" in checkpoint:
                checkpoint = checkpoint["ema_state_dict"]
            elif "model" in checkpoint:
                checkpoint = checkpoint["model"]

        state_dict = self._remap_state_dict(checkpoint)
        if strict:
            # Evaluation/resume must never silently leave the backbone or decoder random.
            try:
                self.load_state_dict(state_dict, strict=True)
            except RuntimeError as error:
                raise RuntimeError(
                    "Native eight-pose Drift requires a newly trained checkpoint. Old 40-step "
                    "checkpoints are not valid for evaluation/resume; pretrained_path is "
                    "explicit partial initialization only.\n" + str(error)
                ) from error
            return
        own_state = self.state_dict()
        # Explicit partial initialization loads learned parameters only. Anchor
        # and normalizer buffers always come from this run's selected asset.
        state_dict = {k: v for k, v in state_dict.items()
                      if k.rsplit('.', 1)[-1] not in ('mode_bank', 'mode_bank_std', 'state_mean', 'state_std', 'representation_version')}
        compatible = {key: value for key, value in state_dict.items() if key in own_state and own_state[key].shape == value.shape}
        if not compatible:
            raise ValueError(f"No compatible Drift parameters in {checkpoint_path}")
        skipped = sorted(key for key, value in state_dict.items() if key in own_state and own_state[key].shape != value.shape)
        missing, unexpected = self.load_state_dict(compatible, strict=False)

        print(
            f"Drift checkpoint loaded: {len(compatible)} tensors, "
            f"skipped-shape {len(skipped)}, missing {len(missing)}, unexpected {len(unexpected)}"
        )
        if skipped:
            print(f"Skipped tensors with incompatible shapes: {skipped}")

    @staticmethod
    def _remap_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Map HDP / DiffusionDrive checkpoint keys onto the Drift agent."""
        remapped: Dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            while key.startswith(("agent.", "module.")):
                key = key.split(".", 1)[1]
            if key.startswith('_transfuser_model.'):
                key = '_model.' + key[len('_transfuser_model.'):]
            if key.startswith("decoder.decoder."):
                key = "_model._head." + key[len("decoder.decoder.") :]
            elif key.startswith("decoder."):
                # HDP vector encoder: no counterpart in the sensor model.
                continue
            remapped[key] = value
        return remapped
