"""The online loop's world-model updaters, picked by conf/online/updater/<name>.yaml:
- adajepa (planning/adajepa.py's AdaJEPATrainer): the predictor's last transformer layer and its
  final norm at lr, the encoder's last submodule at encoder_lr, on AdaJEPA's loss: the
  sliding-window one-step latent MSE on the obs tokens, targets detached;
- full_layers (AdaJEPATrainer too): the same loss on the whole predictor and the whole encoder;
- full (FullFinetuner, the default): every module pretraining trained, with train.py's optimizers,
  on pretraining's loss; its config starts them fresh at a hundredth of train.py's lrs, on windows
  drawn from the whole stream (stream_replay_hanqi; ckpt_path resumes a checkpoint's optimizer
  states instead).
None of them trains the decoder."""

import copy
import itertools
import logging

import torch

from planning.adajepa import AdaJEPATrainer

log = logging.getLogger(__name__)


def wm_windows(trainer, obs, act):
    """A segment's stride-1 (num_hist + num_pred)-frame windows, batched, as wm(obs, act) takes
    them. The dummy last action that _prepare_segment pads enters no loss term."""
    wm = trainer.wm
    obs, act = trainer._prepare_segment(obs, act)
    n = wm.num_hist + wm.num_pred
    starts = range(act.shape[1] - n + 1)
    obs = {k: torch.cat([v[:, t : t + n] for t in starts]) for k, v in obs.items()}
    act = torch.cat([act[:, t : t + n] for t in starts])
    return obs, act


class FullFinetuner(AdaJEPATrainer):
    """Full finetuning on pretraining's objective, as train.py trains.

    Parameters: the encoder's (less a frozen backbone), the predictor's, and the action and
    proprio encoders'. Optimizers, as train.py builds them: Adam on the encoder at encoder_lr,
    AdamW on the predictor at predictor_lr, one AdamW on the action and proprio encoders at
    action_encoder_lr. Each resumes its state from ckpt_path where the checkpoint holds one.
    Loss: the world model's own, wm(obs, act), over each segment's windows (wm_windows), with the
    decoder's forward skipped, as train.py does before decoder_start_epoch."""

    def __init__(
        self,
        wm,
        predictor_lr: float,
        encoder_lr: float,
        action_encoder_lr: float,
        steps: int = 1,
        persistent_optimizer: bool = False,  # keep the optimizers across finetune() until reset()
        ckpt_path: str = None,  # resume its saved optimizer states; None: all start fresh
        microbatch: int = None,  # split independent windows; preserve one optimizer step
    ):
        super().__init__(
            wm,
            predictor_lr,
            steps=steps,
            encoder_lr=encoder_lr,
            last_layer_only=False,  # adapt the whole predictor
            persistent_optimizer=persistent_optimizer,
        )
        self.action_encoder_lr = action_encoder_lr
        if microbatch is not None and microbatch < 1:
            raise ValueError("microbatch must be positive")
        self.microbatch = microbatch
        if microbatch is not None and self._ada_encoder_params:
            raise ValueError("microbatch requires a frozen encoder")
        if microbatch is not None and wm.vcreg:
            raise ValueError("microbatch would change VCReg batch statistics")
        self._saved_states = {}
        if ckpt_path is not None:
            payload = torch.load(ckpt_path, map_location="cpu")  # load modules too: no weights_only
            self._saved_states = {k: payload[k] for k in self._specs() if k in payload}

    def _select_encoder_params(self):
        """Every encoder parameter train.py trains: all but a frozen backbone's."""
        encoder = self.wm.encoder
        return [p for name, p in encoder.named_parameters() if not name.startswith("base_model.")]

    def _adapted(self):
        """(module, adapted params) per module the update trains."""
        wm = self.wm
        return [
            (wm.predictor, self._ada_predictor_params),
            (wm.encoder, self._ada_encoder_params),
            (wm.action_encoder, list(wm.action_encoder.parameters())),
            (wm.proprio_encoder, list(wm.proprio_encoder.parameters())),
        ]

    def _take_snapshot(self):
        """Snapshot every adapted parameter and its module's buffers."""
        tensors = [t for module, params in self._adapted() for t in (*params, *module.buffers())]
        return [(t, t.detach().clone()) for t in tensors]

    @torch.no_grad()
    def drift(self) -> float:
        """L2 distance of every adapted parameter from its pre-adaptation value."""
        params = {id(p) for _, ps in self._adapted() for p in ps}
        sq = sum(((t - s) ** 2).sum() for t, s in self._snapshot if id(t) in params)
        return float(sq) ** 0.5

    def _specs(self):
        """train.py's optimizers by their checkpoint keys: (class, modules, lr)."""
        wm = self.wm
        return {
            "encoder_optimizer": (torch.optim.Adam, [wm.encoder], self.encoder_lr),
            "predictor_optimizer": (torch.optim.AdamW, [wm.predictor], self.lr),
            "action_encoder_optimizer": (
                torch.optim.AdamW,
                [wm.action_encoder, wm.proprio_encoder],
                self.action_encoder_lr,
            ),
        }

    def predictor_optimizer(self, params):
        """A new optimizer over params, of the class and lr the update gives the predictor."""
        cls, _, lr = self._specs()["predictor_optimizer"]
        return cls(params, lr=lr)

    def _make_optimizer(self):
        """train.py's optimizers, each over its modules' parameters() in train.py's order; each
        resumes its saved state, at the config's lr."""
        optimizers = {}
        for key, (cls, modules, lr) in self._specs().items():
            optimizer = cls(itertools.chain(*(m.parameters() for m in modules)), lr=lr)
            if key in self._saved_states:
                optimizer.load_state_dict(copy.deepcopy(self._saved_states[key]))  # keep the saved
                for group in optimizer.param_groups:
                    group["lr"] = lr  # set the config's lr over the saved one
                log.info("FullFinetuner: %s resumes the checkpoint's state, lr=%.2e", key, lr)
            else:
                log.info("FullFinetuner: %s starts fresh (none saved), lr=%.2e", key, lr)
            optimizers[key] = optimizer
        return optimizers

    def finetune(self, obs_seqs: list, act_seqs: list, merge: bool = True) -> list:
        """Run `steps` steps of every optimizer on the world model's loss, averaged over the
        segments that hold a full window; none while no segment does.

        merge=True concatenates temporally contiguous segments into one sequence.
        Returns the per-step losses.
        """
        if not obs_seqs or self.steps <= 0:
            return []
        if merge and len(obs_seqs) > 1:
            obs_seqs, act_seqs = self._merge_segments(obs_seqs, act_seqs)
        n = self.wm.num_hist + self.wm.num_pred
        windows = [
            wm_windows(self, o, a) for o, a in zip(obs_seqs, act_seqs) if a.shape[1] + 1 >= n
        ]
        if not windows:
            return []

        for module, params in self._adapted():
            self._set_requires_grad(module, params, True)
            module.train()
        base_model = getattr(self.wm.encoder, "base_model", None)
        if base_model is not None:
            base_model.eval()  # keep the frozen backbone in eval mode
        optimizers = self._optimizer if self._optimizer is not None else self._make_optimizer()
        if self.persistent_optimizer:
            self._optimizer = optimizers  # keep their state (Adam's moments, step) for next call
        train_decoder, self.wm.train_decoder = self.wm.train_decoder, False  # skip the decoder
        step_losses = []
        for step in range(self.steps):
            for optimizer in optimizers.values():
                optimizer.zero_grad()
            if self.microbatch is None:
                loss = torch.stack([self.wm(o, a)[3] for o, a in windows]).mean()
                loss.backward()
                loss_value = loss.item()
            else:
                loss_value = 0.0
                for obs, act in windows:
                    for start in range(0, len(act), self.microbatch):
                        end = min(start + self.microbatch, len(act))
                        weight = (end - start) / len(act) / len(windows)
                        loss = self.wm(
                            {k: v[start:end] for k, v in obs.items()}, act[start:end]
                        )[3] * weight
                        loss.backward()
                        loss_value += loss.item()
            for optimizer in optimizers.values():
                optimizer.step()
            step_losses.append(loss_value)
            log.info("Full finetune step %d/%d  loss=%.6f", step + 1, self.steps, step_losses[-1])

        self.wm.train_decoder = train_decoder  # restore it: the evals' terms keep the decoder's
        for module, params in self._adapted():
            module.eval()
            self._set_requires_grad(module, params, False)
        return step_losses
