"""policy.execute_steps (k): an explorer executes the first k model steps of each CEM plan, then
replans. With H = 4 (policy.cem.horizon=20 env steps) after a warm-up of N chunks, for k = 1, 2
and H:
- CEM plans once every k chunks, the env actions of a plan's k chunks are its first k steps, and
  with reuse_actions the next plan starts from the rest (nothing after k = H);
- each policy still learns at every chunk start: novelty_kth's memory takes each chunk-start frame,
  prederror records each chunk's transition, its action the model step executed, and trains;
- a jump (set_task) or a put-back (observe with an empty buffer) mid-plan replans at the next
  chunk; a target start in a world that did not change keeps the plan;
  each chunk goes to a buffer of the last 5 that observe reads after it, as online_train.py's,
  so disagree_wm_lr's and empowerment's rollouts start from real frames and empowerment
  plays its warm-up until observe fixes sigma^2;
- k below 1, above H or not an int is refused;
- through online_train.py (never reset, max_action=50), k = 2 and H: only the planning rows are
  planned and hold cem_*, the rows' env actions, after the loop's arena clip, are each plan's
  first k steps and its path the agent's, and prederror's head estimates every row's transition
  but the last.
Each explorer is built from its yaml (test_explorer_cem's), on test_prederror_stats' tiny world
model on the CPU; online_train.py runs test_trajectory's.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import json
import os
import subprocess
import sys

import gym
import numpy as np
import pytest
import torch
from hydra.errors import InstantiationException
from omegaconf import OmegaConf

from online.environment import stage_world
from online.stream import model_segment
from online.trajectory import LOG_Z_LOSS, SCORE_MAP_CELLS, CEMRecorder, load
from tests.test_contact_warmup import _Contact, _preprocessor
from tests.test_explorer_cem import EXPLORERS, _explorer
from tests.test_prederror_stats import FRAMESKIP, _obs
from tests.test_score_map import _env
from tests.test_trajectory import MODEL_CFG, ROOT, TOL, _replay
from utils import aggregate_dct

N, H = 2, 4  # warm-up chunks; the plan's model steps
HORIZON = "+policy.cem.horizon=20"  # H model steps


class _Stub(_Contact):
    """_Contact with the set_task the explorers pass a task to."""

    def set_task(self, task):
        pass


def _policy(name, k):
    """The explorer with H-step plans executing k steps each, its CEM calls kept (the chunk, the
    plan returned, the warm start passed)."""
    torch.manual_seed(0)  # the world model's init and CEM's draws
    policy = _explorer(name, HORIZON, f"policy.execute_steps={k}", f"policy.warmup={N}")
    policy.contact, policy.calls, policy.chunk = _Stub(), [], 0
    policy._real = None  # no env copies here: _score_map records the predicted map alone
    plan = policy.cem.plan

    def recorded(*args, **kwargs):
        actions, valid = plan(*args, **kwargs)
        policy.calls.append((policy.chunk, actions.clone(), kwargs["actions"]))
        return actions, valid

    policy.cem.plan = recorded
    return policy


def _target(policy, buffer):
    """A target start in a world that did not change, after the chunk's observe."""
    policy.observe(*buffer)
    policy.set_task({"obs_g": None, "jumped": False})


def _jump(policy, buffer):
    """A jump after the chunk's observe: the loop empties its buffer, then sets the task."""
    policy.observe(*buffer)
    buffer[0].clear(), buffer[1].clear()
    policy.set_task({"obs_g": None, "jumped": True})


def _put_back(policy, buffer):
    """A put-back in the chunk: the loop empties its buffer, then observes."""
    buffer[0].clear(), buffer[1].clear()
    policy.observe(*buffer)


def _chunks(policy, n, event=None, at=None, probe=None, env=None):
    """n chunks of the policy, each env action moving the agent 100 px per unit (env.agent, the
    projection's, too), each chunk into the buffer observe reads after it, the event instead
    after chunk at; probe(policy, obs) after each chunk start: the chunks' env actions, (n,
    FRAMESKIP, 2), and per chunk the policy's state at its first env step. policy.proprio is the
    agent's, as where() reads it."""
    pos, actions, seen, buffer = np.array([256.0, 256.0]), [], [], ([], [])
    for chunk in range(n):
        policy.chunk, frames = chunk, []
        for e in range(FRAMESKIP):
            frames.append(_obs(pos))
            policy.proprio = frames[-1]["proprio"][None]
            actions.append(policy.act(env, frames[-1]))  # env None: no arena clip nor cap
            if e == 0 and probe is not None:  # the agent still where the chunk starts
                probe(policy, frames[-1])
            pos = np.clip(pos + 100 * actions[-1], 0, 511)
            if env is not None:
                env.agent.position = tuple(pos)
            if e == 0:
                memory = getattr(getattr(policy, "_memory", None), "frames", None)  # novelty's
                seen.append({"frames": 0 if memory is None else len(memory),
                             "replay": policy._replay_len() if hasattr(policy, "_end") else 0})
        segment = model_segment(policy.preprocessor, aggregate_dct(frames + [_obs(pos)]),
                                np.stack(actions[-FRAMESKIP:]), FRAMESKIP)
        for seqs, x in zip(buffer, segment):  # the last 5 chunks, as adajepa.yaml's buffer
            seqs.append(x)
            del seqs[:-5]
        if chunk == at:
            event(policy, buffer)
        else:
            policy.observe(*buffer)
    return np.stack(actions).reshape(n, FRAMESKIP, 2), seen


@pytest.mark.parametrize("k", [1, 2, H])
@pytest.mark.parametrize("name", EXPLORERS)
def test_cem_plans_every_k_chunks_and_the_env_executes_its_first_k_steps(name, k):
    policy = _policy(name, k)
    actions, _ = _chunks(policy, N + 3 * H)
    assert [c for c, _, _ in policy.calls] == list(range(N, N + 3 * H, k))
    rest = None  # the last plan's steps past its first k: the next plan's warm start
    for c, plan, warm in policy.calls:
        assert plan.shape == (1, H, 2 * FRAMESKIP)
        env = policy.preprocessor.denormalize_actions(plan[:, :k].reshape(-1, 2)).numpy()
        assert np.array_equal(actions[c : c + k].reshape(-1, 2), env.astype(np.float32)), c
        assert warm is None if rest is None else torch.equal(warm, rest), c
        rest = plan[:, k:]


@pytest.mark.parametrize("k", [2, H])
@pytest.mark.parametrize("name", ["novelty_kth", "prederror"])
def test_each_chunk_start_still_learns(name, k):
    policy = _policy(name, k)
    trained = []
    if name == "prederror":
        train = policy._train
        policy._train = lambda: trained.append(policy.chunk) or train()
    n = N + 3 * H
    _, seen = _chunks(policy, n)
    if name == "novelty_kth":  # each chunk start's frame joins the memory
        assert [s["frames"] for s in seen] == list(range(1, n + 1))
        return
    assert [s["replay"] for s in seen] == list(range(n))  # a transition per chunk before it
    assert trained == list(range(1, n))  # each chunk start with a transition in
    executed = policy._store["action"][policy._end - 1][N:]  # the transitions' actions
    planned = torch.cat([plan[0, :k] for _, plan, _ in policy.calls])  # the model steps executed
    assert torch.equal(executed, planned[: len(executed)])


def _recorder(policy, env):
    """A recorder of the policy's CEM calls and maps in env, as online_train.py's: where() the
    chunk and the agent's proprio; every row a probe row, so each keeps its map."""
    return CEMRecorder(env, policy.preprocessor, FRAMESKIP,
                       lambda: (policy.chunk, policy.proprio), clip=policy.arena_clip,
                       probe=lambda step: True)


def _plans_map(policy, obs):
    """The map _plan records from the policy's state at this chunk start, its own effects
    undone: CEM's draws (fork_rng), the memo and the recorder's records."""
    recorder, memo = policy.cem.recorder, policy._memo
    policy.cem.recorder = _recorder(policy, recorder.env)
    with torch.random.fork_rng(devices=[]):
        policy._plan(obs)
    record, = policy.cem.recorder.pop()
    policy.cem.recorder, policy._memo = recorder, memo
    del policy.calls[-1]
    return record["cem_score_map"]


@pytest.mark.parametrize("k", [2, H])
@pytest.mark.parametrize("name", EXPLORERS)
def test_every_chunk_start_after_the_warm_up_records_its_own_map(name, k):
    """Each chunk start from the warm-up's end records one map, planned or not; a chunk without
    a CEM call records the map _plan would record from its state, under the 50 px cap and the
    arena clip from where the agent stands: the chunk's frame, novelty's memory and prederror's
    head after it, the newest real frames, encoded under the current encoder."""
    policy, env = _policy(name, k), _env((256.0, 256.0), (0.0, 0.0))
    policy.arena_clip, policy.max_action = True, 50.0  # as online_train.py passes them
    policy.cem.recorder, records, alone = _recorder(policy, env), [], []

    def probe(policy, obs):
        records.append(policy.cem.recorder.pop())
        if not records[-1] or records[-1][0]["planned"]:
            return
        if getattr(policy, "_hist", None) is not None:  # the rollout's real frames, refreshed
            (obs_h, act_h), (z_h, a_h) = policy._hist, policy.cem.hist
            z = policy.wm.encode_obs(obs_h)
            assert all(torch.equal(z_h[key], z[key]) for key in z) and torch.equal(a_h, act_h)
        alone.append((records[-1][0]["cem_score_map"], _plans_map(policy, obs)))

    _chunks(policy, N + 2 * H, probe=probe, env=env)
    assert [len(r) for r in records] == [0] * N + [1] * 2 * H  # one record per chunk start
    assert [r[0]["planned"] for r in records[N:]] == ([True] + [False] * (k - 1)) * (2 * H // k)
    assert len(alone) == 2 * H - 2 * H // k
    for cells, planned in alone:
        assert cells.shape == (SCORE_MAP_CELLS,) * 2 and np.isfinite(cells).any()
        assert np.array_equal(cells, planned, equal_nan=True)


@pytest.mark.parametrize("event, replans", [(_target, False), (_jump, True), (_put_back, True)],
                         ids=["target", "jump", "put_back"])
@pytest.mark.parametrize("k, at, replanned, kept", [
    (2, N, [N, N + 1, N + 3, N + 5, N + 7], [N, N + 2, N + 4, N + 6]),
    (H, N + 1, [N, N + 2, N + 2 + H], [N, N + H]),
], ids=["k2", "kH"])
@pytest.mark.parametrize("name", EXPLORERS)
def test_a_jump_or_a_put_back_replans_at_the_next_chunk(name, k, at, replanned, kept, event,
                                                         replans):
    """The event after chunk at, mid-plan: the CEM calls' chunks."""
    policy = _policy(name, k)
    _chunks(policy, N + 2 * H, event, at=at)
    assert [c for c, _, _ in policy.calls] == (replanned if replans else kept)


@pytest.mark.parametrize("k", [0, H + 1, 2.5, "true"])
@pytest.mark.parametrize("name", EXPLORERS)
def test_k_outside_the_horizon_or_not_an_int_is_refused(name, k):
    with pytest.raises(InstantiationException, match="policy.execute_steps") as error:
        _explorer(name, HORIZON, f"policy.execute_steps={k}")
    assert isinstance(error.value.__cause__, ValueError)


@pytest.fixture(scope="module", params=[2, H], ids=["k2", "kH"])
def run(request, tmp_path_factory):
    """online_train.py, prederror with H-step plans executing k steps each, in a never-reset
    square world with the 50 px cap, 11 steps (test_trajectory's tiny model and probe), the
    probe rows steps 3, 4, 7, 8 and 11: k and its run dir."""
    k = request.param
    tmp = tmp_path_factory.mktemp(f"execute_steps{k}")
    (tmp / "model").mkdir()
    OmegaConf.save(OmegaConf.create(MODEL_CFG), tmp / "model" / "hydra.yaml")
    env = {**os.environ, "WANDB_MODE": "disabled", "PYTHONPATH": str(ROOT),
           "CUDA_VISIBLE_DEVICES": "", "PROBE": str(tmp / "probe.json")}
    overrides = ["policy=prederror", "environment=square", "steps=11", "chunks_per_target=4",
                 "policy.warmup=3", "policy.hidden=16", "max_action=50", "eval.every=null",
                 HORIZON, f"policy.execute_steps={k}", "probe.every=4", "probe.rows=2"]
    with open(tmp / "run.log", "w") as log:
        rc = subprocess.run(
            [sys.executable, str(ROOT / "tests" / "test_trajectory.py"),
             f"ckpt_base_path={tmp / 'model'}", f"hydra.run.dir={tmp / 'run'}", *overrides],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        ).returncode
    assert rc == 0, (tmp / "run.log").read_text()[-3000:]
    json.loads((tmp / "probe.json").read_text())  # the run exited through its probe
    return k, tmp / "run"


def test_a_run_plans_every_k_rows_and_executes_each_plans_first_k_steps(run):
    k, run = run
    log = load(run)
    planned = np.flatnonzero(log["planned"])
    assert planned.tolist() == list(range(3, 11, k))  # rows 4, 4 + k, ..., after 3 warm-up rows
    assert len(log["cem_plan"]) == len(log["cem_pos"]) == len(planned)  # the planning rows'
    assert log["cem_plan"].shape[1:] == (H, 2 * FRAMESKIP)
    for j, r in enumerate(planned):
        rows = slice(r, r + k)
        plan = torch.from_numpy(log["cem_plan"][j][:k]).reshape(-1, 2)
        executed = _preprocessor().denormalize_actions(plan).numpy()
        assert np.array_equal(log["actions"][rows].reshape(-1, 2), executed), r  # unclipped
        path = log["states"][rows, 1:, :2].reshape(-1, 2)  # the agent's
        assert np.abs(log["cem_plan_path"][j][: k * FRAMESKIP] - path).max() < TOL, r
    probes = np.flatnonzero(log["mapped"])[1:]  # steps 4, 7, 8 and 11: step 3 is a warm-up row
    assert probes.tolist() == [3, 6, 7, 10] and not np.isin(probes, planned).all()
    maps = log["cem_score_map"]  # each probe row from the warm-up's end, planned or not
    assert len(maps) == len(probes) and np.isfinite(maps).any(axis=(1, 2)).all()
    assert not np.isinf(maps).any()
    assert len(log["cem_score_map_true"]) == len(probes)  # the true map on the same rows
    assert len(log["cem_pos_long"]) == np.isin(probes, planned).sum()  # the planned probe rows'
    estimates = log[LOG_Z_LOSS]  # the head trains at every chunk start
    assert np.isfinite(estimates[:-1]).all() and np.isnan(estimates[-1])


def test_a_run_replays_from_its_start(run):
    _, run = run
    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    env = gym.make("pushobj", with_velocity=True, with_target=True).unwrapped
    _replay(load(run), env, [stage_world(cfg.environment, 0)], per_task=False)
