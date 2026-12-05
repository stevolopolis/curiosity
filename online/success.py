"""Success of an online run's checkpoints: frozen MPC on its environment's eval goals, and a
paired sign test of each step against step 0 on the same goals."""

import copy
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from einops import rearrange
from scipy.stats import binomtest

from online.environment import to_prepare
from online.trajectory import CEMRecorder, stack
from plan import PlanWorkspace

PD = ("sim_hz", "control_hz", "k_p", "k_v", "action_scale")  # the env's constants _agent_path reads


class _PairWorkspace(PlanWorkspace):
    """PlanWorkspace on (start, goal) state pairs in one world (stage_world's: its objects):
    each pair's start and goal frames show its states (to_prepare)."""

    def __init__(self, pairs, world, **kwargs):
        self._pairs, self._world = pairs, world
        super().__init__(**kwargs)

    def prepare_targets(self):
        self.state_0 = np.asarray([p["start"] for p in self._pairs], dtype=np.float32)
        self.state_g = np.asarray([p["goal"] for p in self._pairs], dtype=np.float32)
        self.env.update_env([self._world] * len(self._pairs))
        obs_0, _ = self.env.prepare(self.eval_seed, self.state_0)
        sim_hz = self.env.get_env_attr("sim_hz")[0]
        obs_g, _ = self.env.prepare(self.eval_seed, to_prepare(self.state_g, sim_hz))
        self.obs_0 = {k: v[:, None] for k, v in obs_0.items()}
        self.obs_g = {k: v[:, None] for k, v in obs_g.items()}
        self.gt_actions = None


def make_workspace(plan_dict, wm, dset, env, model_cfg, pairs, world, seed):
    """plan.py's MPC workspace on the (start, goal) state pairs of one world (stage_world's, plain
    dicts: sent to the workers), sharing the live wm; env holds one env per pair."""
    cfg_dict = copy.deepcopy(plan_dict)  # PlanWorkspace rescales the planner config in place
    cfg_dict.update(seed=seed, n_evals=len(pairs), goal_source="pairs")
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)  # PlanWorkspace dumps plan_targets.pkl into the cwd; keep it out
        try:
            ws = _PairWorkspace(
                pairs,
                world,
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


def success_eval(ws, seed, record=False):
    """MPC with the current weights, per goal in goal order: success, the final env state the
    check scored (at the goal's success, else after the last action) and the check's log margin
    (eval_state; < 0 iff success). CEM's draws restart from `seed` on a forked RNG, so every
    checkpoint plans with the same draws. With record, also the trajectory, else None: a row
    per goal and replan that ran, by goal, then replan (online/trajectory.py's fields but stage,
    which the caller knows); its states are those of eval_actions' replay, which the result
    scores."""
    cem = ws.planner.sub_planner
    if record:
        if ws.planner.n_taken_actions != 1:
            raise ValueError("record_trajectory takes a row per replan: one model step each")
        env = SimpleNamespace(**{k: ws.env.get_env_attr(k, 0)[0] for k in PD})

        def where():
            """The replan and the agents' proprio as the env runs from them: the evaluator's
            start observations'. At the first replan its start states are the pairs', before
            prepare's physics step moved the agents."""
            return ws.planner.iter, ws.evaluator.obs_0["proprio"][:, 0]

        recorder = CEMRecorder(env, ws.data_preprocessor, ws.frameskip, where, clip=False)
        cem.recorder = recorder
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        actions, action_len = ws.planner.plan(obs_0=ws.obs_0, obs_g=ws.obs_g)
    if record:  # the planner outlives the eval; a GD sub-planner has no recorder
        cem.recorder = None
    ev = ws.evaluator
    _, succ, _, e_states = ev.eval_actions(actions.detach(), action_len)
    final = ev._get_traj_last(e_states, action_len * ev.frameskip + 1)[:, 0]  # as eval_actions
    result = {
        "successes": [bool(s) for s in succ],
        "final_states": final.tolist(),
        "margin": ws.env.eval_state(ws.state_g, final)["margin"].tolist(),
    }
    if not record:
        return result, None
    fs = ev.frameskip
    executed = ev.preprocessor.denormalize_actions(  # as eval_actions steps the envs
        rearrange(actions.detach().cpu(), "b t (f d) -> b (t f) d", f=fs)
    ).numpy()
    ends = e_states[:, fs::fs]  # each replan's last state
    reached = [ws.env.eval_state(ws.state_g, ends[:, r])["success"] for r in range(ends.shape[1])]
    rows = []
    for call in sorted(recorder.pop(), key=lambda c: (c["goal"], c["step"])):
        g, r = call["goal"], call["step"]
        rows.append(
            {
                "episode": g,
                "step": r,
                "goal": ws.state_g[g],
                "start": ev.state_0[g],  # prepare's, as eval_actions replays from it
                "seed": ev.seed[g],
                "states": e_states[g, r * fs : (r + 1) * fs + 1],
                "actions": executed[g, r * fs : (r + 1) * fs],
                "reached": bool(reached[r][g]),
                "planned": True,
                **{k: v for k, v in call.items() if k.startswith("cem_")},
            }
        )
    return result, stack(rows)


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
    """Per evaluated step: successes of n goals, their mean log margin (None in a row from before
    margins), and the sign test against step 0 on the same goals (None before step 0 is
    evaluated, or on another stage's goals)."""
    base, table = rows.get(0), []
    for step, row in rows.items():
        lost = gained = p = None
        if base is not None and base["stage"] == row["stage"]:
            lost, gained, p = sign_test(base["successes"], row["successes"])
        margin = float(np.mean(row["margin"])) if "margin" in row else None
        table.append(
            {"step": step, "stage": row["stage"], "successes": sum(row["successes"]),
             "n": len(row["successes"]), "margin": margin, "lost": lost, "gained": gained,
             "p": p}
        )
    return table
