"""GoalPolicy: CEM toward the target's goal frame (online/explorers/base.py has the interface)."""

from pathlib import Path

import hydra
from omegaconf import OmegaConf

from online.explorers.base import _ChunkPolicy
from plan import DummyWandbRun


class GoalPolicy(_ChunkPolicy):
    """CEM toward the target's goal frame, replanned from the current frame at each chunk start
    and warm-started from the unexecuted tail, as MPCPlanner does. The CEM is the plan config's
    sub_planner, with its horizon in model steps."""

    def __init__(
        self, wm, preprocessor, frameskip, action_dim, plan_cfg, arena_clip=False,
        max_action=None, **kwargs
    ):
        super().__init__(preprocessor, frameskip, arena_clip, max_action)
        path = Path(__file__).resolve().parents[2] / "conf" / plan_cfg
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
        obs_0 = {k: v[None, None] for k, v in obs.items()}
        self.cem.record_score_map(obs_0, self._obs_g, self._project, step=self._chunk)
        actions, _ = self.cem.plan(
            obs_0=obs_0,
            obs_g=self._obs_g,
            actions=self._memo,
            step=self._chunk,
            project=self._project,
        )
        self._memo = actions.detach()[:, 1:] if self.reuse_actions else None
        self._chunk += 1
        return actions.detach()[:, :1].cpu()
