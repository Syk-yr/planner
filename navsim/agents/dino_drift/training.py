"""Step-based learning rates and trainable-parameter EMA for the NAVSIM Lightning wrapper."""
import math

import pytorch_lightning as pl
import torch
from torch import nn


class WarmupCosine(torch.optim.lr_scheduler.LambdaLR):
    def __init__(self, optimizer, floor):
        self.total_steps = 1
        self.warm_steps = 0
        self.floor = floor
        super().__init__(optimizer, self.factor)

    def factor(self, step):
        if self.total_steps == 1:
            return 1.
        if step < self.warm_steps:
            return (step + 1) / self.warm_steps
        peak = max(0, self.warm_steps - 1)
        progress = min(1., (step - peak) / (self.total_steps - 1 - peak))
        return self.floor + (1 - self.floor) * (1 + math.cos(math.pi * progress)) / 2

    def set_duration(self, steps, warm_steps):
        self.total_steps = max(1, int(steps))
        self.warm_steps = min(int(warm_steps), self.total_steps - 1)
        self._last_lr = [base * self.factor(self.last_epoch) for base in self.base_lrs]
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr


class SetScheduleDuration(pl.Callback):
    def on_train_start(self, trainer, pl_module):
        steps = trainer.estimated_stepping_batches
        per_epoch = math.ceil(trainer.num_training_batches / trainer.accumulate_grad_batches)
        trainer.lr_scheduler_configs[0].scheduler.set_duration(steps, pl_module.agent.config.warm_up_epoch * per_epoch)


def optimizer_groups(model, lr, config):
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        visual = name.startswith("vision.") or name == "view_embedding"
        decay = param.ndim > 1 and id(param) not in embeddings and name not in ("view_embedding", "vision.scene_embeds")
        if config.supervision_mode == "pdm_selector":
            rate = lr if name.startswith("selector.subscore_heads.") else lr * config.pdm_trunk_lr_multiplier
        elif config.supervision_mode == "frontier_pdm" and name.startswith("final_selector.world_model."):
            rate = lr * config.frontier_ref_lr_multiplier
        elif config.supervision_mode == "frontier_pdm" and name.startswith("final_selector.scene_adapter."):
            rate = lr * config.frontier_adapter_lr_multiplier
        else:
            rate = lr * config.visual_lr_multiplier if visual else lr
        key = (rate, config.weight_decay if decay else 0.)
        groups.setdefault(key, []).append(param)
    return [{"params": params, "lr": rate, "weight_decay": decay} for (rate, decay), params in groups.items()]


class TrainableEMA(pl.Callback):
    def __init__(self, max_decay: float = 0.999):
        self.max_decay = float(max_decay)
        self.average = {}
        self.live = {}
        self.last_step = 0

    def on_train_start(self, trainer, pl_module):
        self.last_step = trainer.global_step
        for name, p in pl_module.agent._model.named_parameters():
            if p.requires_grad:
                self.average[name] = self.average[name].to(p) if name in self.average else p.detach().clone()

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step > self.last_step:
            decay = min(self.max_decay, (1 + step) / (10 + step))
            for name, p in pl_module.agent._model.named_parameters():
                if p.requires_grad:
                    self.average[name].lerp_(p.detach(), 1 - decay)
            self.last_step = step

    @torch.no_grad()
    def on_validation_start(self, trainer, pl_module):
        for name, p in pl_module.agent._model.named_parameters():
            if name in self.average:
                self.live[name] = p.detach().clone()
                p.copy_(self.average[name])

    @torch.no_grad()
    def on_validation_end(self, trainer, pl_module):
        for name, p in pl_module.agent._model.named_parameters():
            if name in self.live:
                p.copy_(self.live.pop(name))

    def on_exception(self, trainer, pl_module, exception):
        if self.live:
            self.on_validation_end(trainer, pl_module)

    def state_dict(self):
        return {"average": self.average}

    def load_state_dict(self, state_dict):
        self.average = state_dict["average"]

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        if self.average:
            # These reference the callback tensors, so torch.save writes each EMA storage once.
            checkpoint["ema_state_dict"] = {"_model." + name: value for name, value in self.average.items()}
