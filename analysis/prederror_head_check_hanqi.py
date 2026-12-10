"""How well does prederror's error head predict the real prediction error, at the end of training?
(Hanqi, 2026-12-10.) Offline, on a finished prederror run; no world-model training.

The run saved the world model (checkpoints/model_step<k>.pth) but not the error head. So:

1. Head: the run's final world model, frozen. A fresh head (the run's architecture, init seed, lr,
   batch and target: PredErrorPolicy._batch) is fitted on the run's own last replay_size executed
   transitions (--history fifo, the run's replay) or on all of them (--history all), rebuilt from its trajectory files: the states rendered to frames, the windows of
   history_frames real frames the run logged. Every 10th transition is held out.
   Check: on those rows the run logged its own head's estimate (calibration/estimated_log_z_loss);
   the refit head's estimate is compared with it (MAE, correlation).
2. Candidates: at `--rows` CEM rows of the last 500 loop steps, CEM is run from the row's state
   with the refit head (the run's CEM settings and projection; no warm start). Every candidate of
   its last iteration, and the returned plan, is played in the simulator from the row's state.
   Per model step: predicted = the head on CEM's imagined rollout from the current frame
   (as _ScoreCEM scores it); realized = the log one-step prediction error of the real frames
   under the same model, with the row's real history before them (the head's own target).

Writes <out>/<run name>/: head_fit.json, transitions.npz (held-out predictions), row<k>.npz.

usage (this worktree, the run's snapshot code a84b5c5 + this file):
  python -m analysis.prederror_head_check_hanqi <run dir> --out <dir> [--rows 12] [--fit-steps 4000]
"""

import argparse
import glob
import json
import time
from pathlib import Path

import gym
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from online.environment import stage_world, to_prepare
from online.policies import clip_to_arena
from plan import load_model, segments_dset
from preprocessor import Preprocessor

EST = "policy/prederror/calibration/estimated_log_z_loss"
REAL = "policy/prederror/calibration/realized_log_z_loss"
HIST = "policy/prederror/calibration/history_frames"


class _Capture:
    def __init__(self):
        self.action = self.loss = None

    def record(self, g, action, loss):
        self.action, self.loss = action.detach().clone(), loss.detach().clone()

    def planned(self, plan, goals):
        pass


def _setup(run, device):
    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    model_cfg = OmegaConf.load(run / "hydra.yaml")
    ckpts = sorted(run.glob("checkpoints/model_step*.pth"), key=lambda p: int(p.stem[10:]))
    wm = load_model(ckpts[-1], model_cfg, model_cfg.num_action_repeat, device=device)
    wm.eval()
    wm.requires_grad_(False)
    dset = segments_dset(model_cfg)
    pre = Preprocessor(action_mean=dset.action_mean, action_std=dset.action_std,
                       state_mean=dset.state_mean, state_std=dset.state_std,
                       proprio_mean=dset.proprio_mean, proprio_std=dset.proprio_std,
                       transform=dset.transform)
    env = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs).unwrapped
    world = stage_world(cfg.environment, 0)
    env.update_env(world)
    frameskip = model_cfg.frameskip
    policy = hydra.utils.instantiate(
        cfg.policy, wm=wm, preprocessor=pre, frameskip=frameskip,
        action_dim=dset.action_dim * frameskip, seed=cfg.seed, arena_clip=cfg.reset == "never",
        max_action=cfg.max_action)
    return cfg, wm, pre, env, world, policy, frameskip, int(ckpts[-1].stem[10:])


def _load_rows(run, last):
    files = sorted(glob.glob(str(run / "trajectory" / "*.npz")),
                   key=lambda f: int(Path(f).stem.split("-")[0][5:]))
    keys = ["step", "states", "actions", "planned", EST, REAL, HIST]
    parts = [np.load(f, allow_pickle=True) for f in files]
    rows = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    keep = rows["step"] > rows["step"].max() - last - 3  # 3 more: the first windows' history
    return {k: v[keep] for k, v in rows.items()}


def _render(env, seed, state):
    obs, _ = env.prepare(seed, to_prepare(state, env.sim_hz))
    return obs


@torch.no_grad()
def _build_store(policy, pre, env, seed, rows, frameskip):
    """The policy's store and windows for the rows' executed transitions, as the run kept them:
    each row's start frame with its model action, an end frame where the next start differs
    (a put-back), and per row with history_frames n > 0 a window of its n frames and the end."""
    visual, proprio, action, end_of, n_of, start_pos = [], [], [], {}, {}, {}
    starts = rows["states"][:, 0]
    for i in range(len(starts)):
        start_pos[i] = len(visual)  # the row's start frame's index in the store
        obs = _render(env, seed, starts[i])
        visual.append(torch.as_tensor(obs["visual"]))
        proprio.append(pre.normalize_proprios(torch.tensor(obs["proprio"])))
        act = pre.normalize_actions(torch.as_tensor(rows["actions"][i], dtype=torch.float32))
        action.append(act.reshape(-1))
        end = rows["states"][i, -1]
        nxt = starts[i + 1] if i + 1 < len(starts) else None
        if nxt is None or not np.allclose(nxt, end, atol=1e-4):  # the row's end, by itself
            obs = _render(env, seed, end)
            visual.append(torch.as_tensor(obs["visual"]))
            proprio.append(pre.normalize_proprios(torch.tensor(obs["proprio"])))
            action.append(torch.zeros_like(action[-1]))
        end_of[i] = len(visual) - 1 if (nxt is None or not np.allclose(nxt, end, atol=1e-4)) \
            else len(visual)  # the next start is this row's end
        n_of[i] = int(rows[HIST][i])
    dev = policy.device
    policy._store = {"visual": torch.stack(visual).to(dev),
                     "proprio": torch.stack(proprio).float().to(dev),
                     "action": torch.stack(action).to(dev)}
    idx = [i for i in range(3, len(starts)) if n_of[i] > 0 and end_of[i] < len(visual)]
    policy._end = torch.tensor([end_of[i] for i in idx], device=dev)
    policy._len = torch.tensor([n_of[i] for i in idx], device=dev)
    policy._tokens = policy._encode_store()
    return np.array(idx), start_pos


def _fit(policy, n, steps, seed):
    """Fit the head on every transition but every 10th: the world model is frozen, so the
    inputs and targets (_batch) are computed once."""
    with torch.no_grad():
        x, y = zip(*[policy._batch(torch.arange(i, min(i + 256, n), device=policy.device))
                     for i in range(0, n, 256)])
    x, y = torch.cat(x), torch.cat(y)
    gen = torch.Generator().manual_seed(seed)
    test = np.arange(n)[::10]
    train = torch.as_tensor(np.setdiff1d(np.arange(n), test))
    for _ in range(steps):
        b = train[torch.randperm(len(train), generator=gen)[: policy.batch_size]].to(policy.device)
        loss = policy._loss(x[b], y[b])
        policy.optimizer.zero_grad()
        loss.backward()
        policy.optimizer.step()
    with torch.no_grad():
        est = policy.heads[0](x)[:, 0]
    return est.cpu().numpy(), y[:, 0].cpu().numpy(), test, train.numpy()


@torch.no_grad()
def _predicted(policy, pre, obs, acts):
    o = pre.transform_obs({k: v[None, None] for k, v in obs.items()})
    z0 = policy.wm.encode_obs({k: v.to(policy.device) for k, v in o.items()})
    z0 = {k: v.repeat_interleave(len(acts), dim=0) for k, v in z0.items()}
    z = policy.wm.rollout(obs_0=None, act=acts, z_obs_0=z0)[1]
    i_z, _ = policy.wm.separate_emb(z)
    return policy._score(i_z["visual"][:, :-1].flatten(2), acts)


def _simulate(env, world, seed, state0, acts, pre, frameskip):
    env_acts = pre.denormalize_actions(acts.cpu().reshape(len(acts), -1, frameskip, 2)).numpy()
    vis, prop, pos = [], [], []
    for seq in env_acts:
        env.update_env(world)
        env.prepare(seed, to_prepare(state0, env.sim_hz))
        v, p, s = [], [], []
        for t in range(seq.shape[0]):
            for a in seq[t]:
                o, _, _, info = env.step(clip_to_arena(env, a.astype(np.float32)))
                s.append(info["state"])
            v.append(o["visual"])
            p.append(o["proprio"])
        vis.append(np.stack(v)); prop.append(np.stack(p)); pos.append(np.stack(s))
    return np.stack(vis), np.stack(prop), np.stack(pos)


@torch.no_grad()
def _realized(policy, pre, hist, vis, prop, acts):
    """hist: the row's h real frames up to its start (store slices). (S, T) log errors."""
    n, dev = policy.wm.num_hist, policy.device
    h = len(hist["visual"])
    S, T = acts.shape[:2]
    visual = torch.cat([hist["visual"][None].expand(S, -1, -1, -1, -1),
                        torch.as_tensor(vis, device=dev)], dim=1)
    proprio = torch.cat([hist["proprio"][None].expand(S, -1, -1),
                         pre.normalize_proprios(torch.as_tensor(prop, dtype=torch.float32)).float().to(dev)],
                        dim=1)
    act = torch.cat([hist["action"][:-1][None].expand(S, -1, -1), acts,
                     acts.new_zeros(S, 1, acts.shape[-1])], dim=1)
    out = []
    for i in range(0, S, 25):
        vi = pre.transform(pre.preprocess_obs_visual(visual[i:i + 25]))
        z = policy.wm.encode({"visual": vi, "proprio": proprio[i:i + 25]}, act[i:i + 25])
        errs = []
        for t in range(T):
            p = h - 1 + t
            lo = max(0, p - n + 1)
            c = p - lo + 1
            idx = torch.arange(lo, lo + n, device=dev).clamp_max(p)
            pred = policy._predict(z[:, idx], torch.full((len(z),), c, device=dev))
            z_next = policy.wm.visual_prop(z)[:, p + 1].flatten(1)
            errs.append(F.mse_loss(pred, z_next, reduction="none").mean(dim=1).clamp_min(1e-12).log())
        out.append(torch.stack(errs, dim=1))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--fit-steps", type=int, default=4000)
    ap.add_argument("--history", choices=["fifo", "all"], default="fifo",
                    help="fifo: the run's own replay, its last replay_size transitions; all: every "
                         "transition of the run (Hanqi's separate check, 2026-12-10)")
    a = ap.parse_args()
    run = Path(a.run)
    out = Path(a.out) / (run.name + ("" if a.history == "fifo" else "-history_all"))
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg, wm, pre, env, world, policy, fs, ck = _setup(run, device)
    seed = cfg.seed
    t0 = time.time()
    rows = _load_rows(run, policy.replay_size if a.history == "fifo" else 10 ** 9)
    idx, start_pos = _build_store(policy, pre, env, seed, rows, fs)
    est, y, test, train = _fit(policy, len(idx), a.fit_steps, seed)
    logged_est, logged_real = rows[EST][idx], rows[REAL][idx]
    fin = np.isfinite(logged_est) & np.isfinite(logged_real)
    corr = lambda u, v: float(np.corrcoef(u, v)[0, 1])
    fit = {
        "run": str(run), "checkpoint_step": ck, "history": a.history, "transitions": int(len(idx)),
        "fit_steps": a.fit_steps, "t_s": time.time() - t0,
        "target_vs_logged_realized_mae": float(np.abs(y[fin] - logged_real[fin]).mean()),
        "refit_vs_logged_head_mae": float(np.abs(est[fin] - logged_est[fin]).mean()),
        "refit_vs_logged_head_corr": corr(est[fin], logged_est[fin]),
        "refit_heldout_mae": float(np.abs(est[test] - y[test]).mean()),
        "refit_heldout_corr": corr(est[test], y[test]),
        "logged_head_vs_realized_mae": float(np.abs(logged_est[fin] - logged_real[fin]).mean()),
        "logged_head_vs_realized_corr": corr(logged_est[fin], logged_real[fin]),
    }
    print(json.dumps(fit, indent=1), flush=True)
    (out / "head_fit.json").write_text(json.dumps(fit, indent=1) + "\n")
    np.savez(out / "transitions.npz", step=rows["step"][idx], refit=est, target=y, test=test,
             logged_est=logged_est, logged_real=logged_real)

    cem_rows = [i for i in range(len(rows["step"]))
                if rows["planned"][i] and rows["step"][i] > rows["step"].max() - 500
                and rows[HIST][i] > 0]
    pick = [cem_rows[j] for j in np.linspace(0, len(cem_rows) - 1, a.rows).astype(int)]
    for i in pick:
        step = int(rows["step"][i])
        state0 = rows["states"][i, 0]
        env.update_env(world)
        obs = _render(env, seed, state0)
        policy._project = policy._projection(env)
        cap = _Capture()
        policy.cem.recorder = cap
        torch.manual_seed(step)
        plan, _ = policy.cem.plan(obs_0={k: v[None, None] for k, v in obs.items()},
                                  obs_g={k: v[None, None] for k, v in obs.items()},
                                  actions=None, project=policy._project)
        acts = torch.cat([cap.action[0], plan[0][None]])  # (S + 1, T, adim): candidates, plan
        pred = _predicted(policy, pre, obs, acts)
        vis, prop, pos = _simulate(env, world, seed, state0, acts, pre, fs)
        h = int(rows[HIST][i])
        sp = start_pos[i]
        hist = {k: v[sp - h + 1: sp + 1] for k, v in policy._store.items()}
        real = _realized(policy, pre, hist, vis, prop, acts)
        np.savez_compressed(out / f"row{step}.npz", step=step, state0=state0,
                            actions=acts.cpu().numpy(), predicted=pred.cpu().numpy(),
                            realized=real.cpu().numpy(), positions=pos.astype(np.float32),
                            cem_loss=cap.loss[0].cpu().numpy())
        ps, rs = pred.sum(1).cpu().numpy(), real.sum(1).cpu().numpy()
        print(f"row {step}: corr(pred, real) {corr(ps, rs):.3f}; |pred sum + cem loss| max "
              f"{np.abs(ps[:-1] + cap.loss[0].cpu().numpy()).max():.2e}", flush=True)


if __name__ == "__main__":
    main()
