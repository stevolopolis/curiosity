"""Hanqi's world-model updaters for the online phase: conf/online/updater/*_hanqi.yaml.

- full_ema_hanqi (EMAFullFinetuner): updater=full, with the world model holding an exponential
  moving average (EMA) of the weights that full trains, between updates."""

import torch

from online.updaters import FullFinetuner


class EMAFullFinetuner(FullFinetuner):
    """FullFinetuner whose world model holds the EMA of the trained weights between updates.

    It keeps two copies of every adapted parameter: the raw weights, which the optimizers step,
    and their EMA, which starts at the released weights. Each finetune call loads the raw weights
    into the model, runs FullFinetuner's steps on them, then sets
    ema <- ema_decay * ema + (1 - ema_decay) * raw and loads the EMA back. So the checkpoints, the
    held-out losses, the policies and the success eval all read the EMA, and the optimizers'
    state follows the raw weights alone. drift() measures the EMA's distance from the release."""

    def __init__(self, wm, ema_decay: float, **kwargs):
        super().__init__(wm, **kwargs)
        self.ema_decay = ema_decay
        self._raw = None  # the raw weights; None until the first update

    def finetune(self, obs_seqs: list, act_seqs: list, merge: bool = True) -> list:
        """FullFinetuner's steps on the raw weights, then one EMA step; the model ends on the
        EMA. Returns the raw weights' per-step losses."""
        params = [p for _, ps in self._adapted() for p in ps]
        with torch.no_grad():
            if self._raw is None:
                self._raw = [p.detach().clone() for p in params]  # raw starts at the release
            ema = [p.detach().clone() for p in params]
            for p, raw in zip(params, self._raw):
                p.copy_(raw)
        losses = super().finetune(obs_seqs, act_seqs, merge)
        with torch.no_grad():
            for p, raw, avg in zip(params, self._raw, ema):
                raw.copy_(p)
                if losses:  # a step was taken: move the EMA toward the raw weights
                    avg.lerp_(raw, 1 - self.ema_decay)  # avg + (1 - d) (raw - avg)
                p.copy_(avg)
        return losses
