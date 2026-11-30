"""The success eval of an online run's checkpoints (online_eval.py's, the same goals, planner and
CEM draws), instrumented, to see where its misses come from. Per checkpoint step, one npz in
<out_dir>/step<k>.npz:
- the MPC run, per replan t and goal: the env state after the step taken (states), the model's
  one-step error on that step (err1_visual, err1_proprio: the plan's first predicted latent
  against the encoded real frame), the plan's predicted cost (pred_cost, the planner's own
  objective) and the real frame's cost (real_cost, the last-frame objective on its encoding),
  and which goals were still planned (active); then success and margin, which must equal
  success/step<k>.json's on the same GPU type;
- open loop, from each goal's start: the model's k-step latent error (k = 1..5) on three action
  sources, each run in the env and encoded: the planner's first plan (plan_*: the actions CEM
  picked against the model), CEM's initial draw N(0, 1) (random_*: the same distribution before
  the model chose), and contact play's held-out segments (heldout_*: the stream's own kind of
  data); with the first plan's predicted and realized last-frame cost, and its final state;
- the cost's geometry on fixed frames: each of the first PROBE_GOALS goals, its agent velocity
  zeroed, against copies with the agent or one object moved by PROBE_PX px, or a non-circle
  object turned by PROBE_DEG degrees: the last-frame cost of each copy to its goal (probe_cost)
  and the check's margin between their states (probe_margin), and what moved (probe_kind,
  probe_size).
With `plot`, the figures, a panel per run: <out>-gap.png (k-step error per action source at
steps 0, 200, 2000; the first plan's predicted vs realized cost), <out>-err.png (the model's
5-step error on each source and the one-step error on the MPC's own steps, against the step),
<out>-agent.png (the agent's and objects' distance to the goal over the MPC run) and
<out>-probe.png (the cost against the size of each move, at steps 0 and 2000).

usage (worktree root, ts env, GPU):
  python analysis/planner_gap.py measure <out_dir> <run_dir> [<step> ...]  (default: every
      checkpoint)
  python analysis/planner_gap.py plot <out prefix> <label>=<out_dir> ...
"""

import json
import sys
from pathlib import Path

import gym
import numpy as np
import torch
from omegaconf import OmegaConf

from env.venv import SubprocVectorEnv
from online.environment import load, stage, stage_world
from online.stream import probe_segments
from online.success import make_workspace, read_successes, success_eval
from plan import load_model, segments_dset
from planning.objectives import create_objective_fn
from utils import move_to_device

REPO = Path(__file__).resolve().parents[1]
K = 5  # open-loop model steps: the planner's horizon (25 env steps / frameskip 5)
RANDOM_SEED = 0  # CEM's initial draw for the random source, from its own generator
PROBE_GOALS = 50  # goals whose frames anchor the probes
PROBE_PX = (5, 10, 20, 30, 40, 60)  # agent and object moves
PROBE_DEG = (5, 10, 20, 30, 45)  # turns of a non-circle object


def _encode(wm, preprocessor, obs, device, chunk=150):
    """Encoded frames: obs a dict of (b, t, ...) raw env frames and proprios, chunk at a time."""
    parts = []
    for i in range(0, len(obs["visual"]), chunk):
        part = preprocessor.transform_obs({k: v[i : i + chunk] for k, v in obs.items()})
        with torch.no_grad():
            parts.append(wm.encode_obs(move_to_device(part, device)))
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def _errors(wm, z_real, act):
    """The model's open-loop error from each real first frame through act (b, K, action dim):
    per k = 1..K, the mean squared latent error, visual and proprio, (b, K) each; and the
    predicted latents."""
    z0 = {k: v[:, :1] for k, v in z_real.items()}
    with torch.no_grad():
        z_pred, _ = wm.rollout(obs_0=None, act=act, z_obs_0=z0)
    err = {k: ((z_pred[k][:, 1:] - z_real[k][:, 1:]) ** 2).flatten(2).mean(-1).cpu().numpy()
           for k in ("visual", "proprio")}
    return err, z_pred


def _open_loop(ws, last, act, z_g, raw_eval):
    """Run act (b, K, action dim, normalized) from every goal's start in the env, through the
    evaluator's own replay: the k-step errors, the predicted and realized last-frame cost, and
    the final states."""
    _, _, e_obses, e_states = raw_eval(act)
    model_frames = {k: v[:, :: ws.frameskip] for k, v in e_obses.items()}
    z_real = _encode(ws.wm, ws.data_preprocessor, model_frames, ws.device)
    err, z_pred = _errors(ws.wm, z_real, act.to(ws.device))
    with torch.no_grad():
        pred = last(z_pred, z_g).cpu().numpy()
        real = last({k: v[:, -1:] for k, v in z_real.items()}, z_g).cpu().numpy()
    return err, pred, real, e_states[:, -1]


def _heldout(ws, env_cfg, s, model_cfg):
    """The model's k-step error on contact play's held-out segments of stage s."""
    env = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs).unwrapped
    held = load(env_cfg, "heldout")
    worlds = [stage_world(env_cfg, i) for i in range(len(held["stages"]))]
    obs_seqs, act_seqs = probe_segments(env, ws.data_preprocessor, ws.frameskip, held, worlds)[
        f"stage{s}"
    ]
    z_real = {}
    for i in range(0, len(obs_seqs), 25):  # 25 segments' frames per encode
        obs = {k: torch.cat([o[k] for o in obs_seqs[i : i + 25]]).to(ws.device)
               for k in obs_seqs[0]}
        with torch.no_grad():
            for k, v in ws.wm.encode_obs(obs).items():
                z_real[k] = torch.cat([z_real[k], v]) if k in z_real else v
    err, _ = _errors(ws.wm, z_real, torch.cat(act_seqs).to(ws.device))
    return err


def _probes(env_cfg, s, pairs, model_cfg):
    """The probe frames: each anchor (a goal, its agent velocity zeroed) and its moved copies,
    rendered in the stage's world; with each copy's anchor index, what moved and by how much,
    and the check's margin between the two rendered states."""
    env = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs).unwrapped
    env.update_env(stage_world(env_cfg, s))
    objects = env.objects
    rng = np.random.default_rng(0)
    frames, proprios, anchor, kind, size, margin = [], [], [], [], [], []
    for i, pair in enumerate(pairs[:PROBE_GOALS]):
        base = np.array(pair["goal"], dtype=np.float64)
        base[-2:] = 0  # no velocity: prepare would move the agent by it
        obs, ref = env.prepare(0, base)
        copies = [("goal", 0, base)]
        for r in PROBE_PX:
            for j in range(-1, len(objects)):  # -1: the agent
                st = base.copy()
                xy = slice(0, 2) if j < 0 else slice(2 + 3 * j, 4 + 3 * j)
                phi = rng.uniform(0, 2 * np.pi)
                st[xy] += r * np.array([np.cos(phi), np.sin(phi)])
                copies.append(("agent" if j < 0 else f"pos{j}", r, st))
        for deg in PROBE_DEG:
            for j, obj in enumerate(objects):
                if obj["shape"] != "circle":
                    st = base.copy()
                    st[4 + 3 * j] += np.deg2rad(deg) * rng.choice([-1, 1])
                    copies.append((f"angle{j}", deg, st))
        for name, amount, st in copies:
            obs, state = env.prepare(0, st)
            frames.append(obs["visual"])
            proprios.append(np.asarray(obs["proprio"], np.float32))
            anchor.append(i)
            kind.append(name)
            size.append(amount)
            margin.append(env.eval_state(ref, state)["margin"])
    env.close()
    obs = {"visual": np.stack(frames)[:, None], "proprio": np.stack(proprios)[:, None]}
    return obs, np.array(anchor), np.array(kind), np.array(size), np.array(margin)


def measure(out_dir, run_dir, steps):
    out_dir, run_dir = Path(out_dir), Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    model_cfg = OmegaConf.load(run_dir / "hydra.yaml")
    eval_cfg = OmegaConf.load(REPO / "conf" / "online" / "eval.yaml")
    plan_cfg = OmegaConf.load(REPO / "conf" / eval_cfg.plan_cfg)
    plan_dict = OmegaConf.to_container(OmegaConf.merge(plan_cfg, {"planner": eval_cfg.planner}))
    for key in ("defaults", "hydra"):
        plan_dict.pop(key)
    obj = plan_dict["objective"]
    last = create_objective_fn(obj["alpha"], obj["base"], mode="last")
    env_cfg = run_cfg.environment
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = read_successes(run_dir)
    if not steps:
        steps = sorted(int(p.stem[10:]) for p in (run_dir / "checkpoints").glob("model_step*"))
    probe_obs = None
    for step in steps:
        s = stage(env_cfg.curriculum, step, run_cfg.steps)
        pairs = load(env_cfg, "goals")["stages"][s]["eval"]
        wm = load_model(run_dir / "checkpoints" / f"model_step{step}.pth", model_cfg,
                        model_cfg.num_action_repeat, device=device)
        wm.eval()
        envs = SubprocVectorEnv([
            lambda: gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs)
            for _ in pairs
        ])
        try:
            ws = make_workspace(plan_dict, wm, segments_dset(model_cfg), envs, model_cfg, pairs,
                                stage_world(env_cfg, s), eval_cfg.seed)
            row = _instrumented(ws, last)
        finally:
            envs.close()  # stop the workers, else the exit hangs
        err = _heldout(ws, env_cfg, s, model_cfg)
        row["heldout_err_visual"], row["heldout_err_proprio"] = err["visual"], err["proprio"]
        if probe_obs is None or probe_obs[0] != s:  # the probes of this stage's goals, once
            probe_obs = (s, *_probes(env_cfg, s, pairs, model_cfg))
        _, obs, anchor, kind, size, margin = probe_obs
        z = _encode(wm, ws.data_preprocessor, obs, device)
        rows = torch.as_tensor(np.flatnonzero(kind == "goal")[anchor], device=device)
        z_anchor = {k: v[rows] for k, v in z.items()}
        with torch.no_grad():
            row["probe_cost"] = last(z, z_anchor).cpu().numpy()
        row.update(probe_anchor=anchor, probe_kind=kind, probe_size=size, probe_margin=margin)
        row.update(step=step, stage=s, gpu=torch.cuda.get_device_name() if device == "cuda"
                   else "cpu")
        same = saved.get(step, {}).get("gpu") == row["gpu"]
        match = (row["success"] == np.array(saved[step]["successes"])).all() if same else None
        row["matches_saved"] = -1 if match is None else int(match)  # -1: another GPU type
        np.savez_compressed(out_dir / f"step{step}.npz", **row)
        print(f"step {step} stage {s}: success {row['success'].sum()}/{len(pairs)}"
              f" (saved {sum(saved[step]['successes']) if step in saved else '-'}, same GPU"
              f" {same}, goal for goal {match})", flush=True)
        del wm, ws
        torch.cuda.empty_cache()


def _instrumented(ws, last):
    """success_eval with the planner's and evaluator's calls recorded (module docstring)."""
    mpc, cem, ev = ws.planner, ws.planner.sub_planner, ws.evaluator
    raw_plan, raw_eval, raw_step = cem.plan, ev.eval_actions, ev.step_actions
    with torch.no_grad():
        z_g = ws.wm.encode_obs(move_to_device(ws.data_preprocessor.transform_obs(ws.obs_g),
                                              ws.device))
    rec = {"pred_cost": [], "z1": [], "active": [], "states": [], "z_real": []}
    out = {}

    def plan(obs_0, obs_g, actions=None, step=None, active=None, project=None):
        mu, length = raw_plan(obs_0, obs_g, actions=actions, step=step, active=active,
                              project=project)
        z_0 = _encode(ws.wm, ws.data_preprocessor, obs_0, ws.device)
        with torch.no_grad():
            z_pred, _ = ws.wm.rollout(obs_0=None, act=mu, z_obs_0=z_0)
            rec["pred_cost"].append(cem.objective_fn(z_pred, z_g, step=step).cpu().numpy())
        rec["z1"].append({k: v[:, 1] for k, v in z_pred.items()})
        rec["active"].append(np.ones(len(mu), bool) if active is None else np.asarray(active))
        if step == 0:  # open loop from the starts, before the MPC's own first replay
            err, pred, real, final = _open_loop(ws, last, mu.detach(), z_g, raw_eval)
            out.update(plan_err_visual=err["visual"], plan_err_proprio=err["proprio"],
                       plan_pred_cost=pred, plan_real_cost=real, plan_final=final,
                       plan_actions=mu.detach().cpu().numpy())
            gen = torch.Generator().manual_seed(RANDOM_SEED)
            draw = torch.randn(mu.shape, generator=gen) * cem.var_scale
            err, _, _, final = _open_loop(ws, last, draw.to(ws.device), z_g, raw_eval)
            out.update(random_err_visual=err["visual"], random_err_proprio=err["proprio"],
                       random_final=final)
        return mu, length

    def _record(result):
        _, _, e_obses, e_states = result
        rec["states"].append(e_states[:, -1])
        frame = {k: v[:, -1:] for k, v in e_obses.items()}
        rec["z_real"].append(_encode(ws.wm, ws.data_preprocessor, frame, ws.device))
        return result

    cem.plan = plan
    ev.eval_actions = lambda *a, **k: _record(raw_eval(*a, **k))
    ev.step_actions = lambda *a, **k: _record(raw_step(*a, **k))
    try:
        with torch.random.fork_rng():  # as success_eval: the MPC's draws restart from seed
            torch.manual_seed(ws.cfg_dict["seed"])
            actions, action_len = mpc.plan(obs_0=ws.obs_0, obs_g=ws.obs_g)
    finally:
        cem.plan, ev.eval_actions, ev.step_actions = raw_plan, raw_eval, raw_step
    _, succ, _, e_states = ev.eval_actions(actions.detach(), action_len)
    final = ev._get_traj_last(e_states, action_len * ev.frameskip + 1)[:, 0]
    with torch.no_grad():
        real_cost = [last(z, z_g).cpu().numpy() for z in rec["z_real"]]
        err1 = {k: np.stack([((z1[k] - z[k][:, 0]) ** 2).flatten(1).mean(-1).cpu().numpy()
                             for z1, z in zip(rec["z1"], rec["z_real"])])
                for k in ("visual", "proprio")}
    return {
        **out,
        "success": np.asarray(succ, bool),
        "final": final,
        "margin": ws.env.eval_state(ws.state_g, final)["margin"],
        "goal": ws.state_g,
        "start": ws.state_0,
        "states": np.stack(rec["states"]),
        "active": np.stack(rec["active"]),
        "pred_cost": np.stack(rec["pred_cost"]),
        "real_cost": np.stack(real_cost),
        "err1_visual": err1["visual"],
        "err1_proprio": err1["proprio"],
        "executed": torch.cat(mpc.planned_actions, 1).cpu().numpy(),
    }


def main():
    mode = sys.argv[1]
    if mode == "measure":
        measure(sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4:]])
    else:
        raise SystemExit(f"mode is measure or plot; got {mode}")


if __name__ == "__main__":
    main()
