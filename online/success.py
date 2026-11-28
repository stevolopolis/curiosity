"""Success of an online run's checkpoints: frozen MPC on the run's eval goals, and a paired sign
test of each step against step 0 on the same goals."""

import copy
import json
import os
import tempfile
from pathlib import Path

import torch
from scipy.stats import binomtest

from plan import PlanWorkspace


def make_workspace(plan_dict, wm, dset, env, model_cfg, data_root, shape, goals):
    """plan.py's MPC workspace on the shape's eval goals (goals.seed, goals.n_goals: plan.py's
    draw, which online_train.py keeps out of the stream), sharing the live wm."""
    cfg_dict = copy.deepcopy(plan_dict)  # PlanWorkspace rescales the planner config in place
    cfg_dict.update(
        seed=goals.seed,
        n_evals=goals.n_goals,
        eval_data_path=os.path.join(data_root, f"val_{shape}", "plan_targets.pkl"),
    )
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)  # PlanWorkspace dumps plan_targets.pkl into the cwd; keep it out
        try:
            ws = PlanWorkspace(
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


def success_eval(workspaces, seed):
    """MPC with the current weights: success per goal, by shape, in goal order. Each shape's CEM
    draws restart from `seed` on a forked RNG, so every checkpoint plans with the same draws."""
    successes = {}
    for shape, ws in workspaces.items():
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            actions, action_len = ws.planner.plan(obs_0=ws.obs_0, obs_g=ws.obs_g)
        _, succ, _, _ = ws.evaluator.eval_actions(actions.detach(), action_len)
        successes[shape] = [bool(s) for s in succ]
    return successes


def read_successes(run_dir):
    """The run's evaluated steps, in order: {step: {shape: successes}} from success/step<k>.json."""
    rows = [json.loads(p.read_text()) for p in (Path(run_dir) / "success").glob("step*.json")]
    return {r["step"]: r["successes"] for r in sorted(rows, key=lambda r: r["step"])}


def sign_test(base, other):
    """Paired exact sign test of two success lists on the same goals: (lost, gained, two-sided p)
    over the goals that differ."""
    assert len(base) == len(other), (len(base), len(other))
    lost = sum(b and not o for b, o in zip(base, other))
    gained = sum(o and not b for b, o in zip(base, other))
    p = binomtest(gained, lost + gained).pvalue if lost + gained else 1.0
    return lost, gained, p


def compare_to_step0(successes, shape_groups):
    """Per step and shape group: successes of n goals (its shapes' goals pooled), and the sign
    test against step 0 on those goals (None before step 0 is evaluated)."""
    table = []
    for step, by_shape in successes.items():
        for group, shapes in shape_groups.items():
            pooled = [x for s in shapes for x in by_shape[s]]
            lost = gained = p = None
            if 0 in successes:
                lost, gained, p = sign_test([x for s in shapes for x in successes[0][s]], pooled)
            table.append(
                {"step": step, "group": group, "successes": sum(pooled), "n": len(pooled),
                 "lost": lost, "gained": gained, "p": p}
            )
    return table
