from typing import Any, List, Dict, Optional, Union

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
import pytorch_lightning as pl
import torch.optim as optim

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.driftingdrive.drift_config import DriftConfig
from navsim.agents.driftingdrive.drift_model_v2 import DriftModel
from navsim.agents.driftingdrive.drift_callback import DriftCallback
from navsim.agents.driftingdrive.drift_loss import drift_loss
from navsim.agents.driftingdrive.drift_features import (
    DriftFeatureBuilder,
    DriftTargetBuilder,
)
from navsim.common.dataclasses import SensorConfig
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder,
    AbstractTargetBuilder,
)
from navsim.agents.diffusiondrive.modules.scheduler import WarmupCosLR

from omegaconf import DictConfig, OmegaConf, open_dict


def build_from_configs(obj, cfg: DictConfig, **kwargs):
    if cfg is None:
        return None
    cfg = cfg.copy()
    if isinstance(cfg, DictConfig):
        OmegaConf.set_struct(cfg, False)
    type_name = cfg.pop("type")
    return getattr(obj, type_name)(**cfg, **kwargs)


class DriftAgent(AbstractAgent):
    """Agent interface for Drifting-TransFuser."""

    def __init__(
        self,
        config: DriftConfig,
        lr: float,
        checkpoint_path: Optional[str] = None,
    ):
        super().__init__()

        self._config = config
        self._lr = lr
        self._checkpoint_path = checkpoint_path

        self._transfuser_model = DriftModel(config)
        self.init_from_pretrained()

    def init_from_pretrained(self):
        if not self._checkpoint_path:
            print("No checkpoint path provided. Initializing from scratch.")
            return

        if torch.cuda.is_available():
            checkpoint = torch.load(self._checkpoint_path)
        else:
            checkpoint = torch.load(self._checkpoint_path, map_location=torch.device("cpu"))

        state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
        state_dict = {k.replace("agent.", ""): v for k, v in state_dict.items()}

        missing_keys, unexpected_keys = self.load_state_dict(state_dict, strict=False)

        if missing_keys:
            print(f"Missing keys when loading pretrained weights: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys when loading pretrained weights: {unexpected_keys}")

    def name(self) -> str:
        return self.__class__.__name__

    def initialize(self) -> None:
        if self._checkpoint_path is None:
            return

        if torch.cuda.is_available():
            state_dict: Dict[str, Any] = torch.load(self._checkpoint_path)["state_dict"]
        else:
            state_dict = torch.load(
                self._checkpoint_path, map_location=torch.device("cpu")
            )["state_dict"]

        self.load_state_dict({k.replace("agent.", ""): v for k, v in state_dict.items()}, strict=False)

    def get_sensor_config(self) -> SensorConfig:
        return SensorConfig.build_all_sensors(include=[3])

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        return [DriftTargetBuilder(config=self._config)]

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        return [DriftFeatureBuilder(config=self._config)]

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self._transfuser_model(features, targets=targets)

    def compute_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        predictions: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return drift_loss(targets, predictions, self._config)

    def get_optimizers(self) -> Union[Optimizer, Dict[str, Union[Optimizer, LRScheduler]]]:
        return self.get_coslr_optimizers()

    def get_step_lr_optimizers(self):
        optimizer = torch.optim.AdamW(
            self._transfuser_model.parameters(),
            lr=self._lr,
            weight_decay=self._config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=self._config.lr_steps,
            gamma=0.1,
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def get_coslr_optimizers(self):
        optimizer_cfg = dict(
            type=self._config.optimizer_type,
            lr=self._lr,
            weight_decay=self._config.weight_decay,
            paramwise_cfg=self._config.opt_paramwise_cfg,
        )
        scheduler_cfg = dict(
            type=self._config.scheduler_type,
            milestones=self._config.lr_steps,
            gamma=0.1,
        )

        optimizer_cfg = DictConfig(optimizer_cfg)
        scheduler_cfg = DictConfig(scheduler_cfg)

        with open_dict(optimizer_cfg):
            paramwise_cfg = optimizer_cfg.pop("paramwise_cfg", None)

        if paramwise_cfg and len(paramwise_cfg.get("name", {})) > 0:
            params = []
            pgs = [[] for _ in paramwise_cfg["name"]]

            for k, v in self._transfuser_model.named_parameters():
                in_param_group = True
                for i, (pattern, pg_cfg) in enumerate(paramwise_cfg["name"].items()):
                    if pattern in k:
                        pgs[i].append(v)
                        in_param_group = False
                        break
                if in_param_group:
                    params.append(v)
        else:
            params = self._transfuser_model.parameters()
            pgs = []

        optimizer = build_from_configs(optim, optimizer_cfg, params=params)

        if paramwise_cfg and len(paramwise_cfg.get("name", {})) > 0:
            for pg, (_, pg_cfg) in zip(pgs, paramwise_cfg["name"].items()):
                if len(pg) == 0:
                    continue
                cfg = {}
                if "lr_mult" in pg_cfg:
                    cfg["lr"] = optimizer_cfg["lr"] * pg_cfg["lr_mult"]
                optimizer.add_param_group({"params": pg, **cfg})

        scheduler = WarmupCosLR(
            optimizer=optimizer,
            lr=self._lr,
            min_lr=1e-6,
            epochs=100,
            warmup_epochs=3,
        )

        if "interval" in scheduler_cfg:
            scheduler = {"scheduler": scheduler, "interval": scheduler_cfg["interval"]}

        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def get_training_callbacks(self) -> List[pl.Callback]:
        return [DriftCallback(self._config)]