"""Success of an online run's checkpoints: frozen MPC on its environment's eval goals, and a
paired sign test of each step against step 0 on the same goals."""

import copy
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

from online.environment import to_prepare
from plan import PlanWorkspace


class _PairWorkspace(PlanWorkspace):
    """PlanWorkspace on (start, goal) state pairs in a world of the given objects (an
    environment's setup.objects): each pair's start and goal frames show its states
    (to_prepare)."""

    def __init__(self, pairs, objects, **kwargs):
        self._pairs, self._objects = pairs, objects
        super().__init__(**kwargs)

    def prepare_targets(self):
        self.state_0 = np.asarray([p["start"] for p in self._pairs], dtype=np.float32)
        self.state_g = np.asarray([p["goal"] for p in self._pairs], dtype=np.float32)
        self.env.update_env([{"objects": self._objects}] * len(self._pairs))
        obs_0, _ = self.env.prepare(self.eval_seed, self.state_0)
        sim_hz = self.env.get_env_attr("sim_hz")[0]
        obs_g, _ = self.env.prepare(self.eval_seed, to_prepare(self.state_g, sim_hz))
        self.obs_0 = {k: v[:, None] for k, v in obs_0.items()}
        self.obs_g = {k: v[:, None] for k, v in obs_g.items()}
        self.gt_actions = None


def make_workspace(plan_dict, wm, dset, env, model_cfg, pairs, objects, seed):
    """plan.py's MPC workspace on the (start, goal) state pairs of a world of the given objects
    (plain dicts, {shape}), sharing the live wm; env holds one env per pair."""
    cfg_dict = copy.deepcopy(plan_dict)  # PlanWorkspace rescales the planner config in place
    cfg_dict.update(seed=seed, n_evals=len(pairs), goal_source="pairs")
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)  # PlanWorkspace dumps plan_targets.pkl into the cwd; keep it out
        try:
            ws = _PairWorkspace(
                pairs,
                objects,
                cfg_dict=cfg_dict,
                wm=wm,
                dset=dset,
                env=env,
                env_name=model_cfg.env.name,
                frameskip=model_cfg.frameskip,
                wandb_run=None,
            )
        finally:
            os.chdir(cwd)
    ws.planner.log_filename = None  # keep MPC's per-replan logs out of the cwd
    return ws


def success_eval(ws, seed):
    """MPC with the current weights: success per goal, in goal order. CEM's draws restart from
    `seed` on a forked RNG, so every checkpoint plans with the same draws."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        actions, action_len = ws.planner.plan(obs_0=ws.obs_0, obs_g=ws.obs_g)
    _, succ, _, _ = ws.evaluator.eval_actions(actions.detach(), action_len)
    return [bool(s) for s in succ]


def read_successes(run_dir):
    """The run's evaluated steps, in order: {step: its success/step<k>.json row}."""
    rows = [json.loads(p.read_text()) for p in (Path(run_dir) / "success").glob("step*.json")]
    return {r["step"]: r for r in sorted(rows, key=lambda r: r["step"])}


def sign_test(base, other):
    """Paired exact sign test of two success lists on the same goals: (lost, gained, two-sided p)
    over the goals that differ."""
    assert len(base) == len(other), (len(base), len(other))
    lost = sum(b and not o for b, o in zip(base, other))
    gained = sum(o and not b for b, o in zip(base, other))
    p = binomtest(gained, lost + gained).pvalue if lost + gained else 1.0
    return lost, gained, p


def compare_to_step0(rows):
    """Per evaluated step: successes of n goals, and the sign test against step 0 on the same
    goals (None before step 0 is evaluated, or on another stage's goals)."""
    base, table = rows.get(0), []
    for step, row in rows.items():
        lost = gained = p = None
        if base is not None and base["stage"] == row["stage"]:
            lost, gained, p = sign_test(base["successes"], row["successes"])
        table.append(
            {"step": step, "stage": row["stage"], "successes": sum(row["successes"]),
             "n": len(row["successes"]), "lost": lost, "gained": gained, "p": p}
        )
    return table
