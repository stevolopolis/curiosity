"""analysis/eval_latents.py: an eval goal's replay from its rows (start, seed, actions) gives the
rows' states (a moved state fails the check); each frame's latent MSE to the goal is
planning/objectives.py's objective_fn_last components, visual and proprio apart, each frame
encoded alone; the goal frame against itself is 0.

usage (repo root, ts env, CPU): python -m pytest tests/test_eval_latents.py
"""

import gym
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from analysis import eval_latents as L
from online.environment import ENV_DIR, load, stage_world
from planning.objectives import create_objective_fn

FS = 5


def _sim():
    sim = gym.make("pushobj", with_velocity=True, with_target=True)
    sim.update_env(stage_world(OmegaConf.load(ENV_DIR / "square.yaml"), 0))
    return sim


def _eval_table(sim, n=3, seed=101):
    """One goal's eval rows (n replans) from a real rollout of random actions."""
    pair = load(OmegaConf.load(ENV_DIR / "square.yaml"), "goals")["stages"][0]["eval"][1]
    start = np.asarray(pair["start"], np.float32)
    acts = np.random.default_rng(0).normal(0, 20, (n * FS, 2)).astype(np.float32)
    _, states = sim.rollout(seed, start, acts)
    return {"episode": np.full(n, 7), "step": np.arange(n), "seed": np.full(n, seed),
            "start": np.tile(start, (n, 1)), "goal": np.tile(pair["goal"], (n, 1)),
            "actions": acts.reshape(n, FS, 2),
            "states": np.stack([states[r * FS : (r + 1) * FS + 1] for r in range(n)])}


def test_the_replay_gives_the_rows_states_and_a_moved_one_fails():
    sim = _sim()
    table = _eval_table(sim)
    rows = L.goal_rows(table, 7)
    obses, states, diff = L.replay(sim, table, rows)
    assert diff == 0 and len(states) == 3 * FS + 1 and len(obses["visual"]) == len(states)
    table["states"][1, 2, 0] += 1.0  # negative control: a recorded state moved 1 px
    assert L.replay(sim, table, rows)[2] == pytest.approx(1.0, abs=1e-4)


class _Pre:
    """transform_obs as the eval's preprocessor shapes it: (b, t, h, w, c) uint8 ->
    (b, t, c, h, w) float; proprio as is."""

    def transform_obs(self, obs):
        v = torch.as_tensor(obs["visual"]).float().permute(0, 1, 4, 2, 3) / 255
        return {"visual": v, "proprio": torch.as_tensor(obs["proprio"]).float()}


class _WM(nn.Module):
    """encode_obs: per frame, 4 patches of 3 pooled channels; proprio through a linear map."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 6)

    def encode_obs(self, obs):
        v = obs["visual"]
        b, t = v.shape[:2]
        pooled = nn.functional.adaptive_avg_pool2d(v.flatten(0, 1), 2)  # (bt, 3, 2, 2)
        z = pooled.flatten(2).transpose(1, 2).reshape(b, t, 4, 3)
        return {"visual": z, "proprio": self.lin(obs["proprio"])[:, :, None]}


def test_latent_mse_is_the_objectives_components_and_zero_at_the_goal():
    sim = _sim()
    table = _eval_table(sim)
    rows = L.goal_rows(table, 7)
    obses, _, _ = L.replay(sim, table, rows)
    goal = L.goal_obs(sim, table, rows)
    wm, pre = _WM(), _Pre()
    mse = L.latent_mse(wm, pre, obses, goal, "cpu")
    z = wm.encode_obs(pre.transform_obs({k: np.asarray(v)[:, None] for k, v in obses.items()}))
    zg = wm.encode_obs(pre.transform_obs({k: np.asarray(v)[None, None] for k, v in goal.items()}))
    zg = {k: v.expand_as(z[k]) for k, v in zg.items()}
    with torch.no_grad():
        vis = create_objective_fn(0, 2, "last")(z, zg).double().numpy()
        both = create_objective_fn(1, 2, "last")(z, zg).double().numpy()
    assert np.allclose(mse["visual"], vis, rtol=1e-5, atol=1e-9)
    assert np.allclose(mse["proprio"], both - vis, rtol=1e-4, atol=1e-7)
    assert mse["visual"].std() > 0  # the frames differ
    self_ = L.latent_mse(wm, pre, {k: np.asarray(v)[None] for k, v in goal.items()}, goal, "cpu")
    assert self_["visual"].tolist() == [0.0] and self_["proprio"].tolist() == [0.0]


def test_the_components_reproduce_the_evals_goal_latent_dist_and_a_changed_one_fails():
    """#72's goal_latent_dist (objective_fn_last at plan_cfg's alpha, per state of each row)
    against visual + alpha * proprio, within REL relative plus ABS absolute; alpha read from the
    eval's plan_cfg (default: 1)."""
    sim = _sim()
    table = _eval_table(sim)
    rows = L.goal_rows(table, 7)
    obses, _, _ = L.replay(sim, table, rows)
    goal = L.goal_obs(sim, table, rows)
    wm, pre = _WM(), _Pre()
    mse = L.latent_mse(wm, pre, obses, goal, "cpu")
    alpha = L.eval_alpha("no/such/dir/step10.npz")  # no variant config: eval.yaml's plan_cfg
    assert alpha == 1.0
    z = wm.encode_obs(pre.transform_obs({k: np.asarray(v)[:, None] for k, v in obses.items()}))
    zg = wm.encode_obs(pre.transform_obs({k: np.asarray(v)[None, None] for k, v in goal.items()}))
    with torch.no_grad():
        dist = create_objective_fn(alpha, 2, "last")(z, {k: v.expand_as(z[k]) for k, v in
                                                         zg.items()}).numpy().astype(np.float32)
    table["goal_latent_dist"] = np.stack([dist[r * FS : (r + 1) * FS + 1] for r in range(3)])
    rel, gap, ok = L.objective_gap(table, rows, mse, alpha)
    assert rel < 1e-5 and ok
    v = float(table["goal_latent_dist"][1, 3])
    table["goal_latent_dist"][1, 3] = v + 0.9 * (L.REL * v + L.ABS)  # inside the tolerance
    assert L.objective_gap(table, rows, mse, alpha)[2]
    table["goal_latent_dist"][1, 3] = v + 2 * (L.REL * v + L.ABS)  # negative control: outside
    rel, gap, ok = L.objective_gap(table, rows, mse, alpha)
    assert not ok and gap == pytest.approx(2 * (L.REL * v + L.ABS), rel=1e-2)
    del table["goal_latent_dist"]
    rel, gap, ok = L.objective_gap(table, rows, mse, alpha)
    assert np.isnan(rel) and np.isnan(gap) and ok
