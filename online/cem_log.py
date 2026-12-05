"""CEM's candidates, call by call (record_cem): what each plan scored and what it returned.

A CEMPlanner with a recorder (cem.recorder) hands it every batch it scores (record: the goals,
their candidates as scored, the losses) and the plan it returns (planned). Per goal planned, a
call holds:
- pos, target: (iters, samples, T, 2) float16 px, each candidate's agent position and PD target
  at the end of each model step, from the agent at the call (_agent_path);
- score: (iters, samples), minus the loss CEM ranked, in its dtype;
- plan: (T, frameskip * 2) float32, the plan returned (normalized); plan_path, plan_target:
  (T * frameskip, 2) float32 px, its agent position and PD target per env step;
- agent: (4,) float64, the agent's position and velocity at the call;
- step: the caller's (online_train.py: the loop step; online_eval.py: the replan); goal: the
  goal's index among the plan's (0 in training).
Recording copies tensors off CEM's path: it draws from no RNG and runs no model.
"""

import numpy as np
import torch
from einops import rearrange

from online.policies import _agent_path


class CEMRecorder:
    """Records a CEMPlanner's calls. env gives the PD constants _agent_path reads; where() gives
    the call's step and every goal's agent position and velocity, (goals, 2) each; clip: whether
    the env's actions are clipped into the arena (_agent_path)."""

    def __init__(self, env, preprocessor, frameskip, where, clip):
        self.env, self.frameskip, self.where, self.clip = env, frameskip, where, clip
        self.mean = torch.as_tensor(preprocessor.action_mean, dtype=torch.float64)
        self.std = torch.as_tensor(preprocessor.action_std, dtype=torch.float64)
        self.calls = []
        self._scored = []

    def record(self, goals, action, loss):
        """Keep a scored batch: goals (g,), their candidates (g, samples, T, action dim) and
        losses (g, samples)."""
        self._scored.append((goals, action.detach().clone(), loss.detach().clone()))

    def planned(self, plan, goals):
        """Close the call: a call per goal planned (goals), from the batches kept since the last,
        which cover the goals in order once per iteration, and plan (all goals')."""
        step, position, velocity = self.where()
        g = torch.cat([s[0] for s in self._scored])
        iters = len(g) // len(goals)
        assert torch.equal(g, goals.repeat(iters)), "the batches do not cover the goals in order"
        action, loss = (torch.cat([s[i] for s in self._scored]) for i in (1, 2))
        action = action.unflatten(0, (iters, len(goals))).transpose(0, 1)  # (goals, iters, ...)
        loss = loss.unflatten(0, (iters, len(goals))).transpose(0, 1)
        self._scored = []
        idx = goals.cpu().numpy()
        start = [torch.as_tensor(np.asarray(x)[idx], dtype=torch.float64, device=plan.device)
                 for x in (position, velocity)]  # (goals, 2) each
        path, target = self._paths(action, [x[:, None, None] for x in start])
        plan_path, plan_target = self._paths(plan[goals], start)
        ends = slice(self.frameskip - 1, None, self.frameskip)  # each model step's last env step
        arrays = {
            "pos": path[..., ends, :].cpu().numpy().astype(np.float16),
            "target": target[..., ends, :].cpu().numpy().astype(np.float16),
            "score": (-loss).cpu().numpy(),
            "plan": plan[goals].detach().cpu().numpy().astype(np.float32),
            "plan_path": plan_path.cpu().numpy().astype(np.float32),
            "plan_target": plan_target.cpu().numpy().astype(np.float32),
            "agent": torch.cat(start, dim=-1).cpu().numpy(),
        }
        for j, goal in enumerate(idx):
            self.calls.append({"step": step, "goal": int(goal),
                               **{k: v[j] for k, v in arrays.items()}})

    def pop(self):
        """The calls so far, each field stacked over them, and forget them."""
        calls, self.calls = self.calls, []
        return {k: np.stack([c[k] for c in calls]) for k in calls[0]}

    def _paths(self, action, start):
        """The agent's path and PD targets, (..., T * frameskip, 2) px float64, under normalized
        actions (..., T, frameskip * 2), from start's (position, velocity)."""
        a = rearrange(action, "... t (f d) -> ... (t f) d", f=self.frameskip).double()
        env_a = a * self.std.to(a.device) + self.mean.to(a.device)
        executed, path = _agent_path(self.env, env_a, start=start, clip=self.clip)
        p0 = start[0].unsqueeze(-2).expand_as(path[..., :1, :])
        prev = torch.cat([p0, path[..., :-1, :]], dim=-2)  # the agent before each env step
        return path, prev + executed * self.env.action_scale
