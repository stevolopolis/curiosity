"""Data-collection policies for the online phase: how each env step's action is chosen.

A policy gets each target as its task (set_task: the goal frame obs_g) and returns one env
action (env units, float32) per env step (act). online_train.py instantiates the class in
conf/online/policy/ with the runtime objects as keyword arguments (wm, preprocessor, frameskip,
action_dim, seed); each policy takes the ones it needs and drops the rest through **kwargs.
"""

from pathlib import Path

import hydra
import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf

from plan import DummyWandbRun


class _ChunkPolicy:
    """Picks one model step (frameskip env actions) at each chunk start and returns them in
    turn. Subclasses implement _plan(obs) -> (1, 1, frameskip * action dim), normalized."""

    def __init__(self, preprocessor, frameskip):
        self.preprocessor = preprocessor
        self.frameskip = frameskip
        self._queue = []

    def set_task(self, task):
        self._queue = []

    def act(self, env, obs):
        if not self._queue:
            planned = rearrange(self._plan(obs), "b t (f d) -> (b t f) d", f=self.frameskip)
            self._queue = list(self.preprocessor.denormalize_actions(planned).numpy())
        return self._queue.pop(0).astype(np.float32)  # one dtype: saved actions replay


class GoalPolicy(_ChunkPolicy):
    """CEM toward the target's goal frame, replanned from the current frame at each chunk start
    and warm-started from the unexecuted tail, as MPCPlanner does. The CEM is the plan config's
    sub_planner, with its horizon in model steps."""

    def __init__(self, wm, preprocessor, frameskip, action_dim, plan_cfg, **kwargs):
        super().__init__(preprocessor, frameskip)
        path = Path(__file__).resolve().parents[1] / "conf" / plan_cfg
        plan = OmegaConf.to_container(OmegaConf.load(path))
        sub = plan["planner"]["sub_planner"]
        sub["_target_"] = sub.pop("target")
        sub["horizon"] //= frameskip  # env steps -> model steps, as MPCPlanner gets it
        self.cem = hydra.utils.instantiate(
            sub,
            wm=wm,
            action_dim=action_dim,
            objective_fn=hydra.utils.call(plan["objective"]),
            preprocessor=preprocessor,
            evaluator=None,
            wandb_run=DummyWandbRun(),
            log_filename=None,
        )
        self.reuse_actions = plan["planner"]["reuse_actions"]

    def set_task(self, task):
        super().set_task(task)
        self._obs_g = task["obs_g"]
        self._memo = None
        self._chunk = 0

    def _plan(self, obs):
        actions, _ = self.cem.plan(
            obs_0={k: v[None, None] for k, v in obs.items()},
            obs_g=self._obs_g,
            actions=self._memo,
            step=self._chunk,
        )
        self._memo = actions.detach()[:, 1:] if self.reuse_actions else None
        self._chunk += 1
        return actions.detach()[:, :1].cpu()


class RandomPolicy(_ChunkPolicy):
    """N(0, 1) model actions in normalized space, one draw per chunk."""

    def __init__(self, preprocessor, frameskip, action_dim, seed, **kwargs):
        super().__init__(preprocessor, frameskip)
        self.action_dim = action_dim
        self.generator = torch.Generator().manual_seed(seed)

    def _plan(self, obs):
        return torch.randn(1, 1, self.action_dim, generator=self.generator)
