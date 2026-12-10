"""cem_score_map (online/trajectory.py's CEMRecorder): per cell of a 40 x 40 grid over the frame,
minus the loss CEM gives the plan that holds one env action for the horizon and ends the agent's
path at the cell's centre.
- Unclipped, each cell's plan holds one env action and its path ends at the cell's centre, from a
  moving agent too, at horizons of 5, 20 and 40 model steps.
- Under the training's projection (the 50 px cap, the arena clip), a cell is NaN exactly where
  its projected plan's path ends outside it, at each horizon: the cells the agent cannot reach,
  outside the arena or, at 5 model steps, past the cap, are NaN; uncapped, the far ones are not.
- Each explorer's map value of a cell is minus the loss its own CEM gives that cell's plan in a
  call of its own, from the same start (the current frame and the policy's real frames before
  it); the map of a chunk start CEM does not plan is the same, on a record not planned:
  prederror, disagree_wm_lr, novelty_kth and empowerment, at the plan config's 200 samples
  and 5 model steps; at 300 samples, whose last batch of the map is padded; and at policy.cem's
  horizon of 100 env steps, 20 model steps, whose map spans 20.
The world model is a tiny VWorldModel on the CPU (a linear encoder, a frame-causal linear
predictor), in eval mode as the loop runs it.

usage (repo root, ts env, CPU): python -m pytest tests
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD
from models.proprio import ProprioceptiveEmbedding
from models.visual_world_model import VWorldModel
from online.environment import ARENA
from online.explorers.base import _agent_path, _ChunkPolicy
from online.explorers.curiosity import EnsembleDisagreePolicy, PredErrorPolicy
from online.explorers.empowerment import EmpowermentPolicy
from online.explorers.novelty import NoveltyPolicy
from online.trajectory import SCORE_MAP_CELLS, CEMRecorder, stack
from preprocessor import Preprocessor

FRAMESKIP, SIDE, EMB, T = 5, 8, 8, 5  # env steps per model step; frame side; token dims; horizon
HORIZONS = [T, 20, 40]  # model steps: the plan config's, policy.cem.horizon=100's and 200's
FRAME, CAP, TOL = 512, 50.0, 1e-3  # px: the frame's side, the action cap, the end's round-off
CELL = FRAME / SCORE_MAP_CELLS
STARTS = [((256.0, 256.0), (0.0, 0.0)), ((40.0, 470.0), (-80.0, 60.0))]  # centre; a corner, moving


class _Encoder(nn.Module):
    """One visual token per frame, linear in its pixels."""

    name, emb_dim = "linear", EMB

    def __init__(self):
        super().__init__()
        self.net = nn.Linear(3 * SIDE * SIDE, EMB)

    def forward(self, x):
        return self.net(x.flatten(1))[:, None]


class _Predictor(nn.Module):
    """Frame-causal, as ViTPredictor's mask makes it with one token per frame: each output reads
    the mean of the tokens up to its own, with a pos_embedding as _random_init draws it."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Linear(dim, dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x):
        return self.net(x.cumsum(dim=1) / torch.arange(1, x.shape[1] + 1)[:, None])


def _wm():
    """A VWorldModel as online_train.py leaves it: eval mode, no gradients."""
    wm = VWorldModel(
        image_size=SIDE, num_hist=3, num_pred=1, encoder=_Encoder(),
        proprio_encoder=ProprioceptiveEmbedding(num_frames=1, in_chans=4, emb_dim=10),
        action_encoder=ProprioceptiveEmbedding(num_frames=1, in_chans=2 * FRAMESKIP, emb_dim=10),
        decoder=None, predictor=_Predictor(EMB + 20), proprio_dim=10, action_dim=10,
        concat_dim=1, num_action_repeat=1, num_proprio_repeat=1,
    )
    wm.eval()
    return wm.requires_grad_(False)


def _preprocessor():
    return Preprocessor(ACTION_MEAN, ACTION_STD, None, None, PROPRIO_MEAN, PROPRIO_STD,
                        lambda x: x)


def _env(position, velocity):
    agent = SimpleNamespace(position=position, velocity=velocity)
    return SimpleNamespace(agent=agent, sim_hz=100, control_hz=10, k_p=100, k_v=20,
                           action_scale=100, window_size=FRAME)


def _centres():
    """Each cell's centre (x, y), px, cell [i, j] at i * cells + j: (cells², 2)."""
    idx = (np.arange(SCORE_MAP_CELLS) + 0.5) * CELL
    x, y = np.meshgrid(idx, idx)
    return np.stack([x, y], -1).reshape(-1, 2)


def _map(clip, cap, horizon=T):
    """The map of each of STARTS under the projection a policy's _plan runs under there (clip:
    the arena's; cap px, None for none), for plans of horizon model steps, with a score of zeros:
    the maps (starts, cells, cells), the plans (starts, cells², horizon, frameskip * 2) and their
    paths' ends, clipped as the env runs (clip), (starts, cells², 2) px."""
    maps, plans, ends = [], [], []
    for position, velocity in STARTS:
        env = _env(position, velocity)
        proprio = torch.tensor([[*position, *velocity]], dtype=torch.float64)
        recorder = CEMRecorder(env, _preprocessor(), FRAMESKIP, None, clip)
        project = _ChunkPolicy(_preprocessor(), FRAMESKIP, clip, cap)._projection(env)
        scored = []

        def score(plan):
            scored.append(plan)
            return plan.new_zeros(plan.shape[:2])

        start = proprio[:, :2], proprio[:, 2:]
        maps.append(recorder._score_map(start, horizon, project, score)[0].numpy())
        env_a = scored[0][0].reshape(-1, horizon * FRAMESKIP, 2).double() * ACTION_STD
        env_a = env_a + ACTION_MEAN
        _, path = _agent_path(env, env_a, start=start, clip=clip)
        plans.append(scored[0][0].numpy())
        ends.append(path[:, -1].numpy())
    return np.stack(maps), np.stack(plans), np.stack(ends)


@pytest.mark.parametrize("horizon", HORIZONS)
def test_a_cells_plan_holds_one_action_and_ends_at_the_cells_centre(horizon):
    maps, plans, ends = _map(clip=False, cap=None, horizon=horizon)
    held = plans.reshape(*plans.shape[:2], horizon * FRAMESKIP, 2)
    assert (held == held[:, :, :1]).all()  # one env action for all horizon * frameskip env steps
    assert np.abs(ends - _centres()).max() < TOL
    assert np.isfinite(maps).all()


@pytest.mark.parametrize("horizon", HORIZONS)
def test_a_cell_the_agent_cannot_reach_is_nan(horizon):
    maps, _, ends = _map(clip=True, cap=CAP, horizon=horizon)
    inside = (np.floor(ends / CELL) == np.floor(_centres() / CELL)).all(-1)
    assert np.array_equal(np.isfinite(maps).reshape(len(STARTS), -1), inside)
    outer = np.ones((SCORE_MAP_CELLS, SCORE_MAP_CELLS), bool)
    outer[1:-1, 1:-1] = False  # cells wholly outside the agent's bounds, ARENA
    assert (np.arange(SCORE_MAP_CELLS)[1:-1] * CELL < ARENA[1]).all() and CELL < ARENA[0]
    assert np.isnan(maps[:, outer]).all()
    assert np.isfinite(maps).sum(axis=(1, 2)).min() > 1000  # most cells reachable
    if horizon == T:
        far = 2, 37  # (y, x) = (32, 480) px: past the cap's reach from the corner in 25 env steps
        assert np.isnan(maps[1][far]) and np.isfinite(maps[0][far])
        uncapped, _, _ = _map(clip=True, cap=None)
        assert np.isfinite(uncapped[1][far])  # the cap, not the arena, leaves it out


def _obs(position, velocity):
    visual = np.full((SIDE, SIDE, 3), 40, np.uint8)
    visual[int(position[1]) * SIDE // FRAME, int(position[0]) * SIDE // FRAME] = 255
    return {"visual": visual, "proprio": np.array([*position, *velocity], np.float32)}


def _hist():
    """Two real frames before the current one, transformed as the loop's buffer holds them, and
    the actions executed from them."""
    g = torch.Generator().manual_seed(1)
    obs = {"visual": torch.rand(1, 2, 3, SIDE, SIDE, generator=g),
           "proprio": torch.randn(1, 2, 4, generator=g)}
    return obs, torch.randn(1, 2, 2 * FRAMESKIP, generator=g)


def _policy(name, cem=None):
    """The explorer, built as online_train.py builds it (no warm-up; cem: policy.cem), at a chunk
    start where it plans with CEM, the history of real frames set where it rolls out from them."""
    common = dict(wm=_wm(), preprocessor=_preprocessor(), frameskip=FRAMESKIP,
                  action_dim=2 * FRAMESKIP, seed=0, plan_cfg="adajepa_plan_cem_pushobj.yaml",
                  warmup=0, contact={"_target_": "types.SimpleNamespace"}, arena_clip=True,
                  max_action=CAP, cem=cem)
    if name == "prederror":
        return PredErrorPolicy(hidden=16, replay_size=2000, train_steps=0, batch_size=256,
                               lr=1e-3, **common)
    if name == "disagree_wm_lr":
        policy = EnsembleDisagreePolicy(n_members=3, **common)
    elif name == "empowerment":
        policy = EmpowermentPolicy(**common)
        policy.cem.noise = 1e-2  # sigma^2, as the warm-up's end fixes it
    else:
        policy = NoveltyPolicy(k=2, **common)
        policy._memory.add(_obs((100.0, 400.0), (0.0, 0.0)))  # a frame before: k frames
        return policy
    policy._hist = _hist()
    return policy


@pytest.mark.parametrize("name, samples, horizon", [
    ("prederror", 200, None), ("disagree_wm_lr", 200, None), ("novelty_kth", 200, None),
    ("empowerment", 200, None), ("novelty_kth", 300, None), ("prederror", 200, 100),
    ("disagree_wm_lr", 200, 100), ("novelty_kth", 200, 100), ("empowerment", 200, 100)])
def test_a_cells_value_is_its_plans_cem_objective(name, samples, horizon):
    torch.manual_seed(0)  # the world model's init, CEM's draws
    position, velocity = STARTS[1]
    env, obs = _env(position, velocity), _obs(position, velocity)
    policy = _policy(name, None if horizon is None else {"horizon": horizon})
    policy._real = None  # no true map: it runs env copies, which this env has none of
    cem = policy.cem
    cem.num_samples = samples
    recorder = CEMRecorder(env, _preprocessor(), FRAMESKIP, lambda: (1, obs["proprio"][None]),
                           clip=True, probe=lambda step: True)  # a probe row: its map
    cem.recorder, scored, real = recorder, [], cem._score

    def score(*args, **kwargs):
        scored.append(args[2])  # the cells' plans
        return real(*args, **kwargs)

    cem._score = score
    policy._project = policy._projection(env)  # as act sets it at the chunk start
    policy._start_chunk(obs)  # as _next_step does before the plan: novelty's frame joins
    policy._plan(obs)
    assert scored[0].shape[2] == cem.horizon == (T if horizon is None else horizon // FRAMESKIP)
    record, = recorder.pop()
    cells = record["cem_score_map"]
    assert record["planned"] and "cem_pos" in record  # the plan's and the map's, one record
    assert cells.dtype == np.float16 and cells.shape == (SCORE_MAP_CELLS,) * 2
    obs_0 = {k: v[None, None] for k, v in obs.items()}
    cem.record_score_map(obs_0, obs_0, policy._project)  # as at a chunk CEM does not plan
    record, = recorder.pop()
    assert not record["planned"] and "cem_pos" not in record
    assert np.array_equal(record["cem_score_map"], cells, equal_nan=True)
    finite = np.flatnonzero(np.isfinite(cells))
    assert len(finite) > 1000
    picks = np.random.default_rng(0).choice(finite, 3, replace=False)
    picks = [np.nanargmax(cells), np.nanargmin(cells), *picks]
    alone = CEMRecorder(env, _preprocessor(), FRAMESKIP, lambda: (1, obs["proprio"][None]),
                        clip=True)
    cem.recorder = alone
    for k in picks:  # the cell's plan as the first sample of a CEM call of its own: mu itself
        cem.plan(obs_0=obs_0, obs_g=obs_0, actions=scored[0][:, k].clone())
        own = stack(alone.pop())["cem_score"][0, 0, 0]
        assert cells.flat[k] == np.float16(own), (k, cells.flat[k], own)
    assert np.nanmax(cells) > np.nanmin(cells)  # the cells differ
