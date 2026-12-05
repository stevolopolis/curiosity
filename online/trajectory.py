"""A run's trajectory (record_trajectory): a row per model step, the frameskip env steps one CEM
call plans. With the run's config it replays the env bit for bit from an episode's start.

online_train.py writes trajectory/steps<first>-<last>.npz; online_eval.py writes
success/step<k>.trajectory.npz. Per row (D: the state's width, 7 for one object, 10 for two):
- episode: in training the task (its stream.jsonl line); in the eval the goal;
- step: in training the loop step; in the eval the replan;
- stage: the curriculum stage;
- goal (D,) float32: the episode's goal state;
- start (D,) float32 and seed: the state and seed prepare(seed, start) took at the episode's
  start. With reset=never only the first task is prepared: a later task's start is the last
  one's end, its states[0];
- states (frameskip + 1, D) float32: the state before the step's first action, then after each
  of its actions (and put_back);
- actions (frameskip, 2) float32: the env actions env.step took, after the arena clip;
- reached: the goal is met at the step's end, by the env's own check (eval_state);
- contacts (frameskip, objects) int32: per env step, the agent's contact count with each object
  (PushTEnv's agent_contacts). In training only;
- kicks (frameskip, objects, 2) float32: per env step, each object's kick, its direction (rad)
  and speed (px/s); (0, 0) for none. In training only, beside contacts;
- planned: CEM planned the step (not contact play, a warm-up or a random draw);
- cem_pos (iters, samples, T, 2) float16 px: each candidate's agent position at the end of each
  model step (_agent_path, from the agent in states[0]);
- cem_score (iters, samples) float32: minus the loss CEM ranked;
- cem_plan (T, frameskip * 2) float32: the plan returned, normalized;
- cem_plan_path (T * frameskip, 2) float32 px: its agent position after each env step.
The cem_* fields hold the planned rows alone, in order: cem_*[j] is row flatnonzero(planned)[j]'s.
A file without a planned row (contact) has none.
A replay starts only where prepare ran, at an episode's start: the state lacks the blocks'
velocities, the kick RNG's position and pymunk's contact state.
Recording copies tensors off CEM's path and runs the env's success check: it draws from no RNG,
steps no env and runs no model.
"""

import json
from pathlib import Path

import gym
import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf

from online.environment import stage_world
from online.policies import _agent_path


class CEMRecorder:
    """Records a CEMPlanner's calls (cem.recorder). env gives the PD constants _agent_path reads;
    where() gives the call's step and every goal's proprio as the env runs from it, (goals, 4):
    the agent's position and velocity, as in its row's states[0]; clip: whether the env's actions
    are clipped into the arena (_agent_path)."""

    def __init__(self, env, preprocessor, frameskip, where, clip):
        self.env, self.frameskip, self.where, self.clip = env, frameskip, where, clip
        self.mean = torch.as_tensor(preprocessor.action_mean, dtype=torch.float64)
        self.std = torch.as_tensor(preprocessor.action_std, dtype=torch.float64)
        self._calls = []
        self._scored = []

    def record(self, goals, action, loss):
        """Keep a scored batch: goals (g,), their candidates (g, samples, T, action dim) and
        losses (g, samples)."""
        self._scored.append((goals, action.detach().clone(), loss.detach().clone()))

    def planned(self, plan, goals):
        """Close the call: a call per goal planned (goals), from the batches kept since the last,
        which cover the goals in order once per iteration, and plan (all goals')."""
        step, proprio = self.where()
        g = torch.cat([s[0] for s in self._scored])
        iters = len(g) // len(goals)
        assert torch.equal(g, goals.repeat(iters)), "the batches do not cover the goals in order"
        action, loss = (torch.cat([s[i] for s in self._scored]) for i in (1, 2))
        action = action.unflatten(0, (iters, len(goals))).transpose(0, 1)  # (goals, iters, ...)
        loss = loss.unflatten(0, (iters, len(goals))).transpose(0, 1)
        self._scored = []
        idx = goals.cpu().numpy()
        agent = torch.as_tensor(np.asarray(proprio)[idx], dtype=torch.float64, device=plan.device)
        if agent.shape[-1] != 4:
            raise ValueError("recording CEM needs the agent's velocity in the proprio")
        start = agent[:, :2], agent[:, 2:]
        path = self._path(action, [x[:, None, None] for x in start])
        ends = slice(self.frameskip - 1, None, self.frameskip)  # each model step's last env step
        arrays = {
            "cem_pos": path[..., ends, :].cpu().numpy().astype(np.float16),
            "cem_score": (-loss).cpu().numpy().astype(np.float32),
            "cem_plan": plan[goals].detach().cpu().numpy().astype(np.float32),
            "cem_plan_path": self._path(plan[goals], start).cpu().numpy().astype(np.float32),
        }
        for j, goal in enumerate(idx):
            self._calls.append({"step": step, "goal": int(goal),
                                **{k: v[j] for k, v in arrays.items()}})

    def pop(self):
        """The calls since the last pop, one per goal planned (step, goal and the cem_* fields),
        and forget them."""
        calls, self._calls = self._calls, []
        return calls

    def _path(self, action, start):
        """The agent's position after each env step, (..., T * frameskip, 2) px float64, under
        normalized actions (..., T, frameskip * 2), from start's (position, velocity)."""
        a = rearrange(action, "... t (f d) -> ... (t f) d", f=self.frameskip).double()
        env_a = a * self.std.to(a.device) + self.mean.to(a.device)
        return _agent_path(self.env, env_a, start=start, clip=self.clip)[1]


def stack(rows):
    """The rows as one table: each field stacked over the rows that hold it (cem_*: the planned
    rows)."""
    keys = dict.fromkeys(k for row in rows for k in row)
    return {k: np.stack([row[k] for row in rows if k in row]) for k in keys}


def load(path):
    """One table, field -> stacked rows: from an eval's success/step<k>.trajectory.npz; from a
    training run dir's trajectory/ files, in step order; or, for a run dir without them, from its
    stream.jsonl: every field but planned and cem_*, which it lacks."""
    path = Path(path)
    if path.is_file():
        with np.load(path) as f:
            return dict(f)
    files = sorted((path / "trajectory").glob("steps*.npz"),
                   key=lambda f: int(f.stem[len("steps"):].split("-")[0]))
    if not files:
        return _from_stream(path)
    tables = []
    for file in files:
        with np.load(file) as f:
            tables.append(dict(f))
    keys = dict.fromkeys(k for t in tables for k in t)
    return {k: np.concatenate([t[k] for t in tables if k in t]) for k in keys}


def _from_stream(run_dir):
    """The rows from a run's stream.jsonl and config: reached by the env's eval_state, in the
    stage's world; the kicks, which the stream lists by env step, made dense."""
    model_cfg = OmegaConf.load(run_dir / "hydra.yaml")
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    env = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs).unwrapped
    fs = model_cfg.frameskip
    rows = []
    with open(run_dir / "stream.jsonl") as f:
        for episode, line in enumerate(f):
            task = json.loads(line)
            world = stage_world(cfg.environment, task["stage"])
            env.update_env(world)  # its objects: eval_state's shapes
            states = np.asarray(task["states"], np.float32)
            actions = np.asarray(task["actions"], np.float32)
            goal = np.asarray(task["goal_state"], np.float32)
            start = np.asarray(task.get("init_state", task.get("start_state")), np.float32)
            kicks = np.zeros((len(actions), len(world["objects"]), 2), np.float32)
            before = (task["steps"][0] - 1) * fs  # the run's env steps before the task's
            for k in task["kicks"]:
                kicks[k["env_step"] - 1 - before, k["object"]] = k["direction"], k["speed"]
            for c, step in enumerate(range(task["steps"][0], task["steps"][1] + 1)):
                e = c * fs
                row = {
                    "episode": episode,
                    "step": step,
                    "stage": task["stage"],
                    "goal": goal,
                    "start": start,
                    "seed": cfg.seed,
                    "states": states[e : e + fs + 1],
                    "actions": actions[e : e + fs],
                    "reached": bool(env.eval_state(goal, states[e + fs])["success"]),
                }
                if None not in task["agent_contacts"]:  # PushTEnv's
                    row["contacts"] = np.asarray(task["agent_contacts"][e : e + fs], np.int32)
                    row["kicks"] = kicks[e : e + fs]
                rows.append(row)
    return stack(rows)
