"""An eval's latent distance to its goal, per env step: the sidecar of the eval video's latent
plots (readout.py video --latents).

Definition (confirmed by Hanqi, 2026-12-05 18:08 EST): the current observation against the
goal observation, both encoded by the checkpoint the eval scored, with the eval's preprocessing.
Per env step s of a goal's replay, with z = wm.encode_obs(preprocessor.transform_obs(obs)):
- visual_mse[s] = the mean over the visual latent's dims (patches x emb) of
  (z_visual(s) - z_visual(goal))^2;
- proprio_mse[s] = the same over the proprio latent's dims.
These are the two component reductions of planning/objectives.py's objective_fn_last (its
MSELoss means over every dim but the batch), raw: no alpha weight, no sum, no temporal weights.
Not a prediction error: no predictor runs, and no exploration head.

The observations are the eval's own: per goal, env.rollout(seed, start, actions) from its rows,
as PlanEvaluator.eval_actions replays the executed actions to score them (the eval's rows'
states are that replay's). The replay's states must equal the rows' (max |diff| <= TOL); the
goal frame is env.prepare(seed, to_prepare(goal)), as the eval's _PairWorkspace renders it. Each
frame is encoded alone (t = 1), as the goal frame. One value per env step: states 0..n * frameskip
of a goal with n replans, the rows' own timestamps; nothing is interpolated.

Where the eval's rows hold goal_latent_dist (#72's column: the planner's objective_fn_last,
alpha-weighted, per state), visual_mse + alpha * proprio_mse must reproduce it (alpha: the
eval's plan_cfg's objective.alpha): within REL of it plus ABS at every env step, else the
script stops; per goal its largest relative and absolute gaps are kept (NaN without the column).
ABS is there because ours and the eval's differ by ~1e-4 absolute (at most 2.9e-4 over the
tuning runs' 60 goals, 2026-12-06), which near the goal (a distance ~0.01) is over 1e-3 relative.
The likely cause is the device (the eval encodes on the GPU, this script on the CPU); not shown.
A matched CPU check (6 goals, 2026-12-06) ran the eval's own online.success.goal_latent_dist on
this script's frames: it equals ours within 2.7e-7 and moves at most 4.8e-7 between 1 and 256
frames a batch, yet misses the stored values by the same 0.9-2.9e-4. So the code, reduction and
batching are ruled out; the device and the eval's own render of the frames are not compared.
A wrong frame, step or alpha misses by far more: on those 60 goals, ours shifted by 1 env step
or 1 model step (5) against theirs passes on ~1% of steps and on 0/60 goals (all 60 fail).

Out (npz): per goal given, in order, its env steps' rows: episode (the goal id), env_step,
visual_mse, proprio_mse (float64), state (D,) float32; and fields: goals, parity_max_abs (per
goal), objective_max_rel, objective_max_abs (per goal), alpha, ckpt (path), ckpt_sha256, ckpt_step, eval_file,
eval_sha256, run_dir, commit (this repo's HEAD), definition.

usage (repo root, ts env; CPU is enough, ~1 s a frame; TORCH_HOME must hold the DINOv2 hub copy
load_ckpt builds):
  python analysis/eval_latents.py <run dir> <success .npz> <goal id,...> <out .npz> [--device cpu]
"""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import gym
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the repo root, for env, online, plan
import env  # noqa: E402,F401  registers the gym ids
from online.environment import stage_world, to_prepare  # noqa: E402
from online.trajectory import load  # noqa: E402

TOL = 1e-3  # px: a replayed state against the recorded one
REL = 1e-3  # relative gap allowed to the eval's own goal_latent_dist (float32 against float64)
ABS = 5e-4  # plus this absolute gap: the eval (GPU) against this script (CPU), see above
DEFINITION = ("current observation vs goal observation, frozen eval checkpoint encoder; "
              "mean over latent dims of the squared difference, visual and proprio apart "
              "(confirmed by Hanqi, 2026-12-05)")


def goal_rows(table, goal):
    """The eval rows of one goal (episode), in replan order: their indices."""
    rows = np.flatnonzero(table["episode"] == goal)
    if not len(rows):
        raise ValueError(f"the eval has no goal {goal}")
    return rows[np.argsort(table["step"][rows], kind="stable")]


def replay(sim, table, rows):
    """The goal's observations and states at every env step, from its first row's start and
    seed under its rows' actions, as eval_actions' env.rollout; and the largest |diff| of those
    states from the rows' recorded ones."""
    actions = np.concatenate([table["actions"][r] for r in rows])
    seed, start = int(table["seed"][rows[0]]), table["start"][rows[0]]
    obses, states = sim.rollout(seed, start, actions)
    recorded = np.concatenate([table["states"][rows[0]]]
                              + [table["states"][r][1:] for r in rows[1:]])
    if states.shape != recorded.shape:
        raise ValueError(f"replay gave {states.shape} states, the rows hold {recorded.shape}")
    return obses, states, float(np.abs(states - recorded).max())


def goal_obs(sim, table, rows):
    """The goal frame as the eval renders it: prepare(seed, to_prepare(goal))."""
    seed, goal = int(table["seed"][rows[0]]), table["goal"][rows[0]]
    obs, _ = sim.prepare(seed, to_prepare(goal, sim.sim_hz))
    return obs


def latent_mse(wm, preprocessor, obses, goal, device):
    """Per frame of obses (dict of (T, ...) arrays), the visual and proprio latent MSE to goal's
    (a dict of one frame's arrays), each frame encoded alone."""
    def encode(o):
        x = preprocessor.transform_obs({k: np.asarray(v)[:, None] for k, v in o.items()})
        x = {k: v.to(device) for k, v in x.items()}  # (T, 1, ...): each frame alone
        with torch.no_grad():
            z = wm.encode_obs(x)
        return {k: v.double().cpu() for k, v in z.items()}

    z = encode(obses)
    zg = encode({k: np.asarray(v)[None] for k, v in goal.items()})
    return {k: ((z[k] - zg[k]) ** 2).flatten(1).mean(1).numpy() for k in ("visual", "proprio")}


def eval_alpha(eval_file):
    """The objective's alpha the eval planned with: its plan_cfg's, from its variant's
    config.yaml beside the file, else conf/online/eval.yaml's."""
    variant = Path(eval_file).parent / "config.yaml"
    cfg = OmegaConf.load(variant if variant.is_file() else ROOT / "conf" / "online" / "eval.yaml")
    return float(OmegaConf.load(ROOT / "conf" / cfg.plan_cfg).objective.alpha)


def objective_gap(table, rows, mse, alpha):
    """visual + alpha * proprio against the rows' goal_latent_dist over the goal's env steps:
    (the largest relative gap, the largest absolute gap, whether every step is within
    REL * |theirs| + ABS); (NaN, NaN, True) where the rows have no such column."""
    if "goal_latent_dist" not in table:
        return float("nan"), float("nan"), True
    d = table["goal_latent_dist"]
    theirs = np.concatenate([d[rows[0]]] + [d[r][1:] for r in rows[1:]]).astype(np.float64)
    gap = np.abs(mse["visual"] + alpha * mse["proprio"] - theirs)
    rel = gap / np.maximum(np.abs(theirs), 1e-12)
    return float(rel.max()), float(gap.max()), bool((gap <= REL * np.abs(theirs) + ABS).all())


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _model(run_dir, step, device):
    """The checkpoint the eval scored, loaded as online_eval.py loads it, and its preprocessor
    as PlanWorkspace builds it."""
    from plan import load_model, segments_dset
    from preprocessor import Preprocessor

    ckpt = Path(run_dir) / "checkpoints" / f"model_step{step}.pth"
    model_cfg = OmegaConf.load(Path(run_dir) / "hydra.yaml")
    wm = load_model(ckpt, model_cfg, model_cfg.num_action_repeat, device=device)
    wm.eval()
    dset = segments_dset(model_cfg)
    pre = Preprocessor(action_mean=dset.action_mean, action_std=dset.action_std,
                       state_mean=dset.state_mean, state_std=dset.state_std,
                       proprio_mean=dset.proprio_mean, proprio_std=dset.proprio_std,
                       transform=dset.transform)
    return wm, pre, ckpt, model_cfg


def main(argv):
    p = argparse.ArgumentParser(prog="eval_latents.py", description=__doc__.split("\n\n")[0])
    p.add_argument("run_dir")
    p.add_argument("eval_file", help="the eval's success .npz (with its rows)")
    p.add_argument("goals", help="goal ids <id,id,...>")
    p.add_argument("out")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    goals = [int(g) for g in a.goals.split(",")]
    table = load(a.eval_file)
    if "ckpt_step" not in table:
        raise ValueError(f"{a.eval_file}: not an eval's success file")
    step, stage_ = int(table["ckpt_step"]), int(table["ckpt_stage"])
    run_cfg = OmegaConf.load(Path(a.run_dir) / ".hydra" / "config.yaml")
    wm, pre, ckpt, model_cfg = _model(a.run_dir, step, a.device)
    sim = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs)
    sim.update_env(stage_world(run_cfg.environment, stage_))  # the eval's world, as its envs'
    out = {k: [] for k in ("episode", "env_step", "visual_mse", "proprio_mse", "state")}
    parity, gaps, alpha = [], [], eval_alpha(a.eval_file)
    for g in goals:
        rows = goal_rows(table, g)
        obses, states, diff = replay(sim, table, rows)
        if diff > TOL:
            raise ValueError(f"goal {g}: the replay's states miss the rows' by {diff} px")
        parity.append(diff)
        mse = latent_mse(wm, pre, obses, goal_obs(sim, table, rows), a.device)
        gap, gap_abs, ok = objective_gap(table, rows, mse, alpha)
        if not ok:
            raise ValueError(f"goal {g}: visual + {alpha} * proprio misses the eval's "
                             f"goal_latent_dist by more than {REL} relative + {ABS} "
                             f"(largest: {gap:.2e} relative, {gap_abs:.2e} absolute)")
        gaps.append((gap, gap_abs))
        n = len(states)
        out["episode"].append(np.full(n, g, np.int32))
        out["env_step"].append(np.arange(n, dtype=np.int32))
        out["visual_mse"].append(mse["visual"])
        out["proprio_mse"].append(mse["proprio"])
        out["state"].append(states.astype(np.float32))
        print(f"goal {g}: {n} env steps, parity {diff:.2e} px, objective gap {gap:.1e} rel {gap_abs:.1e} abs, visual mse "
              f"{mse['visual'][0]:.4g} -> {mse['visual'][-1]:.4g}, proprio mse "
              f"{mse['proprio'][0]:.4g} -> {mse['proprio'][-1]:.4g}")
    fields = {k: np.concatenate(v) for k, v in out.items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **fields, goals=np.asarray(goals, np.int32),
             parity_max_abs=np.asarray(parity), objective_max_rel=np.asarray([r for r, _ in gaps]),
             objective_max_abs=np.asarray([b for _, b in gaps]), alpha=alpha,
             ckpt=str(ckpt), ckpt_sha256=_sha256(ckpt),
             ckpt_step=step, eval_file=str(Path(a.eval_file).resolve()),
             eval_sha256=_sha256(a.eval_file), run_dir=str(Path(a.run_dir).resolve()),
             commit=_commit(), definition=DEFINITION)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main(sys.argv[1:])
