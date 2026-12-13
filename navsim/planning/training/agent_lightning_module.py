import pytorch_lightning as pl
import torch

from torch import Tensor
from typing import Dict, Tuple

from navsim.agents.abstract_agent import AbstractAgent


class AgentLightningModule(pl.LightningModule):
    """Pytorch lightning wrapper for learnable agent."""

    def __init__(self, agent: AbstractAgent):
        """
        Initialise the lightning module wrapper.
        :param agent: agent interface in NAVSIM
        """
        super().__init__()
        self.agent = agent
        self._pdm_counts = None
        self.pdm_training_source = None

    def on_save_checkpoint(self, checkpoint):
        if self.pdm_training_source is not None:
            checkpoint["pdm_training_source"] = self.pdm_training_source

    def on_load_checkpoint(self, checkpoint):
        if self.pdm_training_source is not None:
            previous = checkpoint.get("pdm_training_source", {})
            if any(previous.get(key) != self.pdm_training_source[key] for key in ("sha256", "manifest_sha256")):
                raise ValueError("PDM resume requires the same source weights and candidate-group manifest")

    def _step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], logging_prefix: str) -> Tensor:
        """
        Propagates the model forward and backwards and computes/logs losses and metrics.
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param logging_prefix: prefix where to log step
        :return: scalar loss
        """
        features, targets = batch
        prediction = self.agent.forward(features, targets)
        is_val = logging_prefix == "val"
        pdm_validation = is_val and "pdm_failure_counts" in prediction
        if pdm_validation:
            counts = prediction["pdm_failure_counts"]
            self._pdm_counts = counts if self._pdm_counts is None else self._pdm_counts + counts
        # loss = self.agent.compute_loss(features, targets, prediction)
        # self.log(f"{logging_prefix}/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        # return loss
        loss_dict = self.agent.compute_loss(features, targets, prediction)
        for k, v in loss_dict.items():
            if v is not None:
                self.log(f"{logging_prefix}/{k}", v, on_step=not is_val, on_epoch=True, prog_bar=True, sync_dist=True,
                         batch_size=next(iter(features.values())).shape[0])
        # Offline CRZR validation has a separate aggregate because online labels are unavailable.
        return loss_dict["loss"] if "loss" in loss_dict else loss_dict["loss_offline"]

    def on_validation_epoch_end(self):
        if self._pdm_counts is not None:
            counts = self.trainer.strategy.reduce(self._pdm_counts, reduce_op="sum")
            for index, name in enumerate(("nc", "dac", "ttc")):
                high, failures = counts[:, index].float()
                self.log(f"val/{name}_failure_count", failures, sync_dist=False)
                rate = torch.where(failures > 0, high / failures.clamp_min(1), torch.nan)
                self.log(f"val/{name}_high_score_on_failure", rate, sync_dist=False)
            self._pdm_counts = None

    def training_step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], batch_idx: int) -> Tensor:
        """
        Step called on training samples
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param batch_idx: index of batch (ignored)
        :return: scalar loss
        """
        return self._step(batch, "train")

    def validation_step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], batch_idx: int):
        """
        Step called on validation samples
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param batch_idx: index of batch (ignored)
        :return: scalar loss
        """
        return self._step(batch, "val")

    def configure_optimizers(self):
        """Inherited, see superclass."""
        return self.agent.get_optimizers()
