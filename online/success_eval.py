"""Success of an online run's checkpoints: frozen MPC on its environment's eval goals, and a
paired sign test of each step against step 0 on the same goals. Each state's latent distance to
its goal as the planner scores it (goal_latent_dist), live, or replayed for an older eval's rows;
live, the latents of each state and of the goal (z_*)."""

import copy
import os
import tempfile
from types import SimpleNamespace

import hydra
import numpy as np
import torch
from einops import rearrange
from scipy.stats import binomtest

from online.environment import to_prepare
from online.trajectory import CEMRecorder, latent_columns
from plan import PlanWorkspace
from utils import move_to_device

CHUNK = 256  # frames encoded at once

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
    """MPC with the current weights, per goal in goal order: success and the check's log margin
    (eval_state; < 0 iff success) at the final env state the check scored (at the goal's
    success, else after the last action). CEM's draws restart from `seed` on a forked RNG, so
    every checkpoint plans with the same draws. Also the rows (online/trajectory.py's eval rows,
    but stage, which the caller knows): a row per goal and replan that ran, by goal, then
    replan, each goal's up to its success; their states are those of eval_actions' replay,
    which the result scores, each state's goal_latent_dist and latents (z_visual, z_proprio),
    and the goal's (z_goal_visual, z_goal_proprio). With record, the rows hold CEM's candidates
    (cem_*)."""
    if ws.planner.n_taken_actions != 1:
        raise ValueError("the eval's rows are its replans: one model step each")
    if record and not ws.planner.skip_done:  # rows stop at a goal's success; CEM would not
        raise ValueError("a recorded eval needs planner.skip_done: rows end at each success")
    cem = ws.planner.sub_planner
    if record:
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
    _, succ, e_obs, e_states = ev.eval_actions(actions.detach(), action_len)
    latents = _latents(ws, e_obs)
    final = ev._get_traj_last(e_states, action_len * ev.frameskip + 1)[:, 0]  # as eval_actions
    result = {
        "success": [bool(s) for s in succ],
        "margin": ws.env.eval_state(ws.state_g, final)["margin"].tolist(),
    }
    fs = ev.frameskip
    executed = ev.preprocessor.denormalize_actions(  # as eval_actions steps the envs
        rearrange(actions.detach().cpu(), "b t (f d) -> b (t f) d", f=fs)
    ).numpy()
    ends = e_states[:, fs::fs]  # each replan's last state
    reached = [ws.env.eval_state(ws.state_g, ends[:, r])["success"] for r in range(ends.shape[1])]
    replans = [int(n) if np.isfinite(n) else ws.planner.iter for n in action_len]  # each goal's
    calls = {(c["goal"], c["step"]): c for c in recorder.pop()} if record else {}
    objective = _objective(ws.cfg_dict["objective"]["mode"], cem.horizon + 1)
    rows = []
    for g, n in enumerate(replans):
        for r in range(n):
            row = {
                "episode": g,
                "step": r,
                "goal": ws.state_g[g],
                "start": ev.state_0[g],  # prepare's, as eval_actions replays from it
                "seed": ev.seed[g],
                "states": e_states[g, r * fs : (r + 1) * fs + 1],
                **{k: v[g] if k.startswith("z_goal_") else v[g, r * fs : (r + 1) * fs + 1]
                   for k, v in latents.items()},  # z_goal_*: the goal's; else each state's
                "actions": executed[g, r * fs : (r + 1) * fs],
                "reached": bool(reached[r][g]),
                "planned": True,
            }
            if record:
                call = calls.pop((g, r))
                row.update({k: v for k, v in call.items() if k.startswith("cem_")},
                           cem_objective=objective(r))
            rows.append(row)
    assert not calls, f"CEM planned past a goal's rows: {sorted(calls)}"  # skip_done stops them
    return result, rows


def _latents(ws, obs):
    """Per frame of obs (the env's: visual (goals, T, H, W, C), proprio (goals, T, P)), the
    planner's last objective (objectives.py's, with plan_cfg's alpha) between the world model's
    encoding of the frame and of its goal's (ws.obs_g), goal_latent_dist (goals, T) float32;
    and those encodings as the rows store them (online/trajectory.py's latent_columns), float16:
    the frame's, z_visual (goals, T, E) and z_proprio (goals, T, P'), and the goal's,
    z_goal_visual (goals, E) and z_goal_proprio (goals, P'). Each frame is encoded alone, as CEM
    encodes the goal; the model as it is (frozen, eval mode), without grad."""
    objective = hydra.utils.call({**ws.cfg_dict["objective"], "mode": "last"})
    pre = ws.data_preprocessor
    n, T = obs["proprio"].shape[:2]
    frames = {k: obs[k].reshape(n * T, 1, *obs[k].shape[2:]) for k in ("visual", "proprio")}
    goal = np.repeat(np.arange(n), T)  # each frame's goal
    dist, parts = [], []
    with torch.no_grad():
        z_g = ws.wm.encode_obs(move_to_device(pre.transform_obs(ws.obs_g), ws.device))
        for i in range(0, n * T, CHUNK):
            part = {k: v[i : i + CHUNK] for k, v in frames.items()}
            z = ws.wm.encode_obs(move_to_device(pre.transform_obs(part), ws.device))
            target = {k: v[goal[i : i + CHUNK]] for k, v in z_g.items()}
            dist.append(objective(z, target).float().cpu())
            parts.append(latent_columns(z))
    z = {k: np.concatenate([p[k] for p in parts]).reshape(n, T, -1) for k in parts[0]}
    return {"goal_latent_dist": torch.cat(dist).view(n, T).numpy(), **z,
            **latent_columns(z_g, "z_goal")}


def replay_goal_latent_dist(ws, table):
    """goal_latent_dist (rows, frameskip + 1) of an eval's rows written without it (table: its
    success file's columns): each goal's actions replayed from prepare(seed, start) in ws's envs,
    as eval_actions replays them, so the frames are the eval's. ws: the eval's workspace, from its
    pairs, seed and plan_cfg. Raises if a row's goal, start or seed is not ws's, or a replayed
    state is not the row's."""
    fs, goals, replans = ws.frameskip, table["episode"], table["step"]
    seeds = np.asarray(ws.eval_seed)
    if not (np.array_equal(table["goal"], ws.state_g[goals])
            and np.array_equal(table["start"], ws.state_0[goals])
            and np.array_equal(table["seed"], seeds[goals])):
        raise ValueError("the rows' goals, starts or seeds are not the eval's")
    n = len(ws.state_0)
    actions = np.zeros((n, (replans.max() + 1) * fs, 2), np.float32)
    ends = np.zeros(n, int)
    for k, (g, r) in enumerate(zip(goals, replans)):
        actions[g, r * fs : (r + 1) * fs] = table["actions"][k]
        ends[g] = max(ends[g], (r + 1) * fs)
    for g, e in enumerate(ends):  # past a goal's rows: its last action held, never read
        actions[g, e:] = actions[g, e - 1] if e else 0
    obs, states = ws.env.rollout(ws.eval_seed, ws.state_0, actions)
    windows = [np.s_[g, r * fs : (r + 1) * fs + 1] for g, r in zip(goals, replans)]
    for k, w in enumerate(windows):
        if not np.array_equal(states[w], table["states"][k]):
            raise ValueError(f"row {k}: the replay's states are not the row's")
    dist = _latents(ws, obs)["goal_latent_dist"]
    return np.stack([dist[w] for w in windows])


def _objective(mode, frames):
    """The objective CEM planned replan r on, as objectives.py picks it: eval/<mode>; staged is
    last while r < the rollout's frames - 1, then all."""
    if mode != "staged":
        return lambda r: f"eval/{mode}"
    return lambda r: "eval/last" if r < frames - 1 else "eval/all"


def sign_test(base, other):
    """Paired exact sign test of two success lists on the same goals: (lost, gained, two-sided p)
    over the goals that differ."""
    assert len(base) == len(other), (len(base), len(other))
    lost = sum(b and not o for b, o in zip(base, other))
    gained = sum(o and not b for b, o in zip(base, other))
    p = binomtest(gained, lost + gained).pvalue if lost + gained else 1.0
    return lost, gained, p


def compare_to_step0(evals):
    """Per evaluated step ({step: its success file's table}, online/trajectory.py's load_steps):
    successes of n goals, their mean log margin, and the sign test against step 0 on the same
    goals (None before step 0 is evaluated, or on another stage's goals)."""
    base, table = evals.get(0), []
    for step, ev in evals.items():
        lost = gained = p = None
        if base is not None and base["ckpt_stage"] == ev["ckpt_stage"]:
            lost, gained, p = sign_test(base["success"].tolist(), ev["success"].tolist())
        table.append(
            {"step": step, "stage": int(ev["ckpt_stage"]), "successes": int(ev["success"].sum()),
             "n": len(ev["success"]), "margin": float(np.mean(ev["margin"])), "lost": lost,
             "gained": gained, "p": p}
        )
    return table
