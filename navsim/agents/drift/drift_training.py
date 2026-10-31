"""Drift EMA lifecycle using the existing Lightning callback interface."""
import logging
import pytorch_lightning as pl
from timm.utils import ModelEmaV2

logger = logging.getLogger(__name__)


class DriftTrainingCallback(pl.Callback):
    def __init__(self, use_ema=True):
        self.use_ema = use_ema
        self.ema = None
        self._pending = None
        self._last_step = 0

    def on_fit_start(self, trainer, pl_module):
        if self.use_ema:
            self.ema = ModelEmaV2(pl_module.agent._model, decay=0.999)
            if self._pending is not None:
                self.ema.module.load_state_dict(self._pending, strict=True)
                self._pending = None
        self._last_step = trainer.global_step

    def on_train_start(self, trainer, pl_module):
        # Optimizer/global-step restoration happens after on_fit_start.
        self._last_step = trainer.global_step
        batch = trainer.train_dataloader.batch_size
        accumulation = trainer.accumulate_grad_batches
        logger.info('Drift batch: per-device=%s, devices=%s, accumulation=%s, effective-global=%s',
                    batch, trainer.world_size, accumulation, batch * trainer.world_size * accumulation)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Update once per optimizer step, not once per accumulated micro-batch.
        if self.ema is not None and trainer.global_step > self._last_step:
            self.ema.update(pl_module.agent._model)
            # EMA arithmetic can round immutable floating buffers. Keep the
            # selected anchor and normalization identity exact in checkpoints.
            head = getattr(pl_module.agent._model, '_head', None)
            if head is not None:
                for name in ('mode_bank', 'mode_bank_std', 'state_mean', 'state_std', 'representation_version'):
                    getattr(self.ema.module._head, name).copy_(getattr(head, name))
        self._last_step = trainer.global_step

    def state_dict(self):
        return {'ema': self.ema.module.state_dict() if self.ema is not None else self._pending}

    def load_state_dict(self, state_dict):
        self._pending = state_dict.get('ema')
        if self.ema is not None and self._pending is not None:
            self.ema.module.load_state_dict(self._pending, strict=True)
            self._pending = None

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        if self.ema is not None:
            # Standalone evaluation can select EMA without loading optimizer state.
            checkpoint['ema_state_dict'] = {'_model.' + k: v for k, v in self.ema.module.state_dict().items()}
