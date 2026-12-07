"""A probe row's real paths (online/env_copies.py; online/trajectory.py's cem_score_map_true and
cem_score_first_true; _ScorePolicy._real in online/explorers/curiosity.py).
- The env copies run plans as the env does: from a moving agent about to push the block, each
  plan's frames and proprio at its model steps' ends equal the env's own run of it (env.step,
  each action clipped into the arena as the loop clips it), bit for bit; the env is left as it
  was.
- Under a perfect world model, whose rollout of a plan is the real path's tokens (the plan run
  in the env, its frames encoded), the true map is the predicted map, NaN where it is NaN, and
  the executed first step's real score is its predicted one, for the arms whose score reads the
  tokens alone: novelty_urlb, disagree_ensemble (from real frames before the current one too)
  and novelty_disagree (NGU's factor away from 1).
- prederror's true map is the actual log one-step error of each real transition on the visual
  dims, from the real frames before it, summed over the plan's steps. Its predictor gives its
  window's mean, so each error is the change to the next frame: one scored against its own
  frame would be off (the first step's error would be 0).
- A CEM of more than LONG_HORIZON model steps stores its candidates' first LONG_HORIZON.
- The recorder scores both maps on a probe row alone, at a chunk start CEM plans and at one
  that only maps (no CEM call) alike; every record equals that of a run whose every step is a probe
  row, but for a probe row's fields and the extended candidates: prederror, disagree_ensemble
  and novelty_urlb.
The world model is test_score_map's tiny VWorldModel on the CPU, its frames pooled to 8 x 8 by
the transform; the map is 5 x 5 cells, so the copies run few plans.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import online.trajectory
from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD
from env.pusht.pusht_wrapper import PushTWrapper
from online.env_copies import EnvCopies
from online.explorers.base import clip_to_arena
from online.explorers.curiosity import EnsembleDisagreePolicy, PredErrorPolicy
from online.explorers.ngu import NoveltyDisagreePolicy
from online.explorers.novelty import NoveltyURLBPolicy
from online.trajectory import LONG_HORIZON, CEMRecorder
from preprocessor import Preprocessor
from tests.test_score_map import FRAMESKIP, SIDE, _hist, _wm

T, CELLS, CAP = 5, 5, 50.0  # the plan's model steps; the map's cells per side; the cap, px
START = [150.0, 300.0, 256.0, 300.0, 0.3, 60.0, 0.0]  # agent, block (x, y, angle), agent velocity
SPEC = ("pushobj", [], {"with_velocity": True})  # the env as gym.make builds the stream's


def _preprocessor():
    """The release's action and proprio statistics; frames pooled to SIDE x SIDE."""
    def pool(x):
        return F.adaptive_avg_pool2d(x.flatten(0, 1), SIDE).unflatten(0, x.shape[:2])

    return Preprocessor(ACTION_MEAN, ACTION_STD, None, None, PROPRIO_MEAN, PROPRIO_STD, pool)


def _env():
    """The square world's env at START: no contact yet, the agent moving toward the block."""
    env = PushTWrapper(with_velocity=True)
    env.update_env({"objects": [{"shape": "square"}]})
    env.prepare(0, np.array(START))
    return env


def _run(env_actions):
    """Each plan's env actions (plans, n, 2) run by env.step from START in a fresh env, clipped
    as the loop clips them: the frames and proprio at each model step's end."""
    frames, proprio = [], []
    for actions in env_actions:
        env = _env()
        for e, action in enumerate(actions):
            obs = env.step(clip_to_arena(env, action))[0]
            if (e + 1) % FRAMESKIP == 0:
                frames.append(obs["visual"])
                proprio.append(obs["proprio"])
    n = len(env_actions)
    return np.stack(frames).reshape(n, -1, *frames[0].shape), np.stack(proprio).reshape(n, -1, 4)


@pytest.fixture(scope="module")
def copies():
    copies = EnvCopies(SPEC, workers=2)
    yield copies
    copies.close()


def test_env_copies_run_plans_as_the_env_does(copies):
    env = _env()
    before = env._get_obs(), env._kick_rng.bit_generator.state
    g = np.random.default_rng(0)
    env_actions = np.concatenate([  # toward the block, held; away, held; random
        np.tile([[0.5, 0.0]], (1, T * FRAMESKIP, 1)), np.tile([[-0.4, 0.2]], (1, T * FRAMESKIP, 1)),
        g.normal(0, 0.5, (28, T * FRAMESKIP, 2)),
    ]).astype(np.float32)  # 30 plans: two of the copies' batches
    frames, proprio = [], []
    for batch, f, p in copies.run(env, env_actions, FRAMESKIP, clip=True):
        frames.append(f.copy())
        proprio.append(p)
    want_frames, want_proprio = _run(env_actions)
    assert np.array_equal(np.concatenate(frames), want_frames)
    assert np.array_equal(np.concatenate(proprio), want_proprio)
    assert not np.array_equal(want_frames[0, 0], want_frames[0, -1])  # the agent moved
    assert np.array_equal(env._get_obs(), before[0])  # the env stands where it stood
    assert env._kick_rng.bit_generator.state == before[1]


def _policy(cls):
    """cls as online_train.py builds it (no warm-up, the sweep's cap and the arena clip), at a
    chunk start it plans from; its memory, modulator and real frames before set where it has
    them."""
    torch.manual_seed(0)
    kwargs = dict(wm=_wm(), preprocessor=_preprocessor(), frameskip=FRAMESKIP,
                  action_dim=2 * FRAMESKIP, seed=0, plan_cfg="adajepa_plan_cem_pushobj.yaml",
                  warmup=0, contact={"_target_": "types.SimpleNamespace"}, arena_clip=True,
                  max_action=CAP)
    if cls is PredErrorPolicy:
        kwargs.update(hidden=16, replay_size=2000, train_steps=0, batch_size=256, lr=1e-3)
    if issubclass(cls, EnsembleDisagreePolicy):
        kwargs.update(n_members=3)
    if cls is not PredErrorPolicy and cls is not EnsembleDisagreePolicy:
        kwargs.update(k=2, knn_batch=1024)
    policy = cls(**kwargs)
    if hasattr(policy, "_memory"):
        for state in ([100.0, 100.0, 256.0, 300.0, 0.3, 0, 0], [400, 400, 256, 300, 0.3, 0, 0]):
            env = _env()
            policy._memory.add(env.prepare(0, np.array(state))[0])  # frames seen before
    if hasattr(policy, "_modulator"):
        for err in (1e-4, 5e-4, 2e-3):
            policy._modulator.add(torch.tensor(err))
    if isinstance(policy, EnsembleDisagreePolicy):
        policy._hist = _hist()
    return policy


def _perfect(policy):
    """A rollout whose predicted tokens are the real path's: each sample's plan run in the env
    from START (_run), its frames encoded with their proprio and the plan's actions."""
    wm, pre = policy.wm, policy.preprocessor
    cache = {}

    def rollout(act, z_0):
        m = z_0["visual"].shape[1]  # the real frames, the current one last
        z = wm.encode(None, act[:, :m], z_0)
        out = []
        for plan in act[:, m - 1 :]:
            key = plan.numpy().tobytes()
            if key not in cache:
                env_a = pre.denormalize_actions(plan.reshape(-1, 2)).numpy().astype(np.float32)
                frames, proprio = _run(env_a[None])
                obs = {"visual": pre.transform(pre.preprocess_obs_visual(torch.tensor(frames))),
                       "proprio": pre.normalize_proprios(torch.tensor(proprio))}
                act_t = torch.cat([plan[1:], torch.zeros_like(plan[:1])])[None]
                cache[key] = wm.encode(obs, act_t)[0]
            out.append(cache[key])
        return torch.cat([z, torch.stack(out)], dim=1)

    return rollout


def _record(policy, copies, monkeypatch, perfect=True):
    """The policy's plan at START, the map 5 x 5 cells, every row a probe row; under a perfect
    world model (_perfect) or the policy's own: the record, then the executed first step's real
    score (real_first) on the frame after it."""
    monkeypatch.setattr(online.trajectory, "SCORE_MAP_CELLS", CELLS)
    env = _env()
    obs = env._get_obs()
    where = lambda: (1, np.concatenate([obs[:2], obs[-2:]])[None])  # noqa: E731
    policy.cem.recorder = CEMRecorder(env, policy.preprocessor, FRAMESKIP, where, clip=True,
                                      probe=lambda step: True, copies=copies)
    if perfect:
        policy.cem._rollout = _perfect(policy)
    policy.cem.num_samples, policy.cem.topk, policy.cem.opt_steps = 40, 10, 2  # a short plan
    state = env._get_obs()
    o = {"visual": env._render_frame("rgb_array"),
         "proprio": np.concatenate([state[:2], state[-2:]])}
    for _ in range(FRAMESKIP):
        o = env.step(clip_to_arena(env, policy.act(env, o)))[0]
    record, = policy.cem.recorder.pop()
    return record, policy.real_first(o)


@pytest.mark.parametrize("cls", [NoveltyURLBPolicy, EnsembleDisagreePolicy,
                                 NoveltyDisagreePolicy])
def test_a_perfect_models_true_map_is_its_map(cls, copies, monkeypatch):
    record, first_true = _record(_policy(cls), copies, monkeypatch)
    cells, true = record["cem_score_map"], record["cem_score_map_true"]
    assert true.shape == (CELLS, CELLS) and true.dtype == np.float16
    finite = np.isfinite(cells)
    assert np.array_equal(np.isfinite(true), finite) and finite.sum() >= 5
    assert np.allclose(true[finite], cells[finite], rtol=2e-3, atol=1e-6)
    assert np.isclose(first_true, record["cem_score_first"], rtol=1e-4, atol=1e-7)
    assert len(np.unique(cells[finite])) > 1  # the cells differ


def test_prederrors_true_map_is_the_actual_log_error(copies, monkeypatch):
    policy = _policy(PredErrorPolicy)
    policy.wm.predictor.net = torch.nn.Identity()  # predict the window's mean
    plans, score = [], policy.cem._score

    def keep(*args, **kwargs):
        plans.append(args[2])  # the cells' plans
        return score(*args, **kwargs)

    policy.cem._score = keep
    record, _ = _record(policy, copies, monkeypatch, perfect=False)
    true = record["cem_score_map_true"]
    finite = np.isfinite(true)
    assert np.array_equal(finite, np.isfinite(record["cem_score_map"])) and finite.sum() >= 5
    wm, pre = policy.wm, policy.preprocessor
    env = _env()
    state = env._get_obs()
    frame_0 = env._render_frame("rgb_array")[None, None]
    agent_0 = np.concatenate([state[:2], state[-2:]])[None, None]
    plan = plans[0][0]  # (cells², T, frameskip * 2)
    for cell in np.flatnonzero(finite.ravel())[:4]:
        env_a = pre.denormalize_actions(plan[cell].reshape(-1, 2)).numpy().astype(np.float32)
        frames, proprio = _run(env_a[None])
        frames = torch.tensor(np.concatenate([frame_0, frames], 1))
        proprio = torch.tensor(np.concatenate([agent_0, proprio], 1))
        obs = {"visual": pre.transform(pre.preprocess_obs_visual(frames)),
               "proprio": pre.normalize_proprios(proprio)}
        z = wm.encode(obs, torch.cat([plan[cell], torch.zeros_like(plan[cell][:1])])[None])
        err = 0.0
        for t in range(1, T + 1):  # each transition from the up to num_hist frames before it
            pred = wm.predict(z[:, max(t - wm.num_hist, 0) : t])[:, -1]
            diff = wm.visual_only(pred) - wm.visual_only(z[:, t])
            err += float(diff.pow(2).mean().log())
        assert np.isclose(true.ravel()[cell], err, rtol=2e-3), cell


def test_a_longer_plans_long_candidates_are_its_first_steps(copies, monkeypatch):
    policy = _policy(NoveltyURLBPolicy)
    policy.cem.horizon = LONG_HORIZON + 2  # model steps, as policy.cem.horizon=110 sets it
    record, _ = _record(policy, copies, monkeypatch, perfect=False)
    pos, steps = record["cem_pos_long"], record["cem_step_score_long"]
    assert record["cem_pos"].shape[-2] == LONG_HORIZON + 2
    assert pos.shape[-2] == steps.shape[-1] == LONG_HORIZON
    assert np.array_equal(pos, record["cem_pos"][..., :LONG_HORIZON, :])
    assert np.isfinite(steps).all()


def _steps(cls, probe, copies, monkeypatch):
    """cls's chunks from START at loop steps 1 to 3, each planned with CEM, then map-only calls
    at steps 4 and 5 (the chunk start's real context, then record_score_map without a plan, as
    at a chunk that executes a stored plan), the map 5 x 5 cells, under a recorder whose probe
    rows are probe(step): each step's records, and the step of each map the recorder scored
    (_score_map)."""
    monkeypatch.setattr(online.trajectory, "SCORE_MAP_CELLS", CELLS)
    policy, env, step, records, scored = _policy(cls), _env(), [0], {}, []

    def where():  # the step and the agent's proprio at the chunk start
        state = env._get_obs()
        return step[0], np.concatenate([state[:2], state[-2:]])[None]

    recorder = CEMRecorder(env, policy.preprocessor, FRAMESKIP, where, clip=True, probe=probe,
                           copies=copies)
    score_map = recorder._score_map
    recorder._score_map = lambda *a, **k: scored.append(step[0]) or score_map(*a, **k)
    policy.cem.recorder, state = recorder, env._get_obs()
    o = {"visual": env._render_frame("rgb_array"),
         "proprio": np.concatenate([state[:2], state[-2:]])}
    for step[0] in (1, 2, 3):
        for _ in range(FRAMESKIP):
            o = env.step(clip_to_arena(env, policy.act(env, o)))[0]
        records[step[0]] = recorder.pop()
    obs_0 = {k: v[None, None] for k, v in o.items()}
    for step[0] in (4, 5):
        policy._set_real(o)  # as _plan sets it before the maps
        policy.cem.record_score_map(obs_0, obs_0, policy._projection(env), real=policy._real)
        records[step[0]] = recorder.pop()
    return records, scored


@pytest.mark.parametrize("cls", [PredErrorPolicy, EnsembleDisagreePolicy, NoveltyURLBPolicy])
def test_the_maps_are_scored_on_probe_rows_alone(cls, copies, monkeypatch):
    """Probe rows at steps 2 and 5: there alone the recorder scores and keeps both maps, at a
    planned step and at a map-only step alike; elsewhere it scores none. Every record
    is the one of a run with every step a probe row, but for the fields of a probe row and the
    extended candidates (cem_*_long), drawn from the CEM's own generator at each probe row."""
    records, scored = _steps(cls, lambda step: step in (2, 5), copies, monkeypatch)
    every, _ = _steps(cls, lambda step: True, copies, monkeypatch)
    assert scored == [2, 2, 5, 5]  # the map and the true map, planned and map-only
    assert [len(records[s]) for s in range(1, 6)] == [1, 1, 1, 0, 1]
    for s in (2, 5):
        assert {"cem_score_map", "cem_score_map_true"} <= set(records[s][0])
    assert records[2][0]["planned"] and not records[5][0]["planned"]
    for s in (1, 3):
        assert records[s][0]["planned"] and "cem_pos" in records[s][0]
        assert not {"cem_score_map", "cem_score_map_true", "cem_pos_long"} & set(records[s][0])
    for s in (1, 2, 3, 5):
        record, full = records[s][0], every[s][0]
        for key, value in [(k, v) for k, v in record.items() if not k.endswith("_long")]:
            nan = np.asarray(value).dtype.kind == "f"
            assert np.array_equal(value, full[key], equal_nan=nan), (s, key)
