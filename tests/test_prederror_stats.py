"""PredErrorPolicy's observe returns, once per training at a chunk start, the mean loss of that
training's Adam steps (none without steps) and the head's estimate, before the steps, of the log
one-step prediction error of the transition just recorded; the estimate NaN where no training
ran. Every chunk it returns the head's steps at its start, that it was not contact play, and the
chunk's calibration, PR66's: the head's estimate and the realized log error of the chunk's own
transition, from the loop buffer's end frame, which, with a frozen model, are the next chunk's
estimate and the head's target for that transition, through the replay's path; none where the
window crosses a put-back. Taking them draws from no RNG and feeds nothing back: the actions
match, bit for bit, those of the code before them, its training loop included. The run starts
with random draws and plans with the release's CEM once the replay holds MIN_REPLAY
transitions. The world model is a tiny VWorldModel on the CPU: the release's proprio and action
embeddings, a linear encoder and a frame-causal predictor with dropout, in eval mode as the loop
runs it.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import copy
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn as nn

from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD
from models.proprio import ProprioceptiveEmbedding
from models.visual_world_model import VWorldModel
from online.curiosity import ContactPredErrorPolicy, PredErrorPolicy
from online.stream import model_segment
from online.trajectory import (CALIBRATION, CHUNK_STATS, CONTACT_PLAY, HEAD_REPLAY, HEAD_STEPS,
                               TRANSITION_STATS)
from preprocessor import Preprocessor
from utils import aggregate_dct

FRAMESKIP, SIDE, EMB = 5, 8, 8  # env steps per chunk; image side, px; visual token dims
CHUNKS, MIN_REPLAY = 8, 3  # chunks 2-3 draw at random, 4-8 plan with CEM
LOSS, ESTIMATE = "policy/prederror/head_loss", "policy/prederror/log_z_loss"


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
    the mean of the tokens up to its own. ViTPredictor builds its mask on CUDA."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(0.1))

    def forward(self, x):
        mean = x.cumsum(dim=1) / torch.arange(1, x.shape[1] + 1)[:, None]
        return self.net(mean)


class _Recording(PredErrorPolicy):
    """PredErrorPolicy keeping each Adam step's loss in losses, which the run empties per
    chunk."""

    def _loss(self, x, y):
        loss = super()._loss(x, y)
        self.losses.append(float(loss))
        return loss


class _StatsFree(PredErrorPolicy):
    """PredErrorPolicy's training as it was before its stats, the base class's loop included."""

    def _train(self):
        self._tokens = self._encode_store()
        for _ in range(self.train_steps):
            idx = torch.randperm(self._replay_len(), generator=self._rng)[: self.batch_size]
            loss = self._loss(*self._batch(idx.to(self.device)))
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        self._tokens = None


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


def _obs(pos):
    """The agent at pos (px, in [0, 512)): its pixel lit, its position as proprio."""
    visual = np.zeros((SIDE, SIDE, 3), np.uint8)
    visual[int(pos[1]) * SIDE // 512, int(pos[0]) * SIDE // 512] = 255
    return {"visual": visual, "proprio": np.array([*pos, 0.0, 0.0], np.float32)}


def _expected(policy, head):
    """head's estimate of the newest transition's log error, the mean of the chunk's recorded
    losses, and the head's target for that transition (the world model does not train here)."""
    policy._tokens = policy._encode_store()
    x, y = policy._batch(policy._end.new_tensor([len(policy._end) - 1]))
    policy._tokens = None
    with torch.no_grad():
        return float(head(x)), np.mean(policy.losses or [np.nan]), float(y)


def _policy(cls, train_steps):
    torch.manual_seed(0)  # the world model's init and CEM's draws
    return cls(
        wm=_wm(),
        preprocessor=Preprocessor(ACTION_MEAN, ACTION_STD, None, None, PROPRIO_MEAN,
                                  PROPRIO_STD, lambda x: x),
        frameskip=FRAMESKIP, action_dim=2 * FRAMESKIP, seed=0,
        plan_cfg="adajepa_plan_cem_pushobj.yaml", hidden=16, replay_size=2000,
        min_replay=MIN_REPLAY, train_steps=train_steps, batch_size=256, lr=1e-3, warmup=0,
        contact={"_target_": "types.SimpleNamespace"},  # no warm-up: never plays
    )


def _chunk(policy, pos, buffer):
    """Play a chunk from pos, each env action moving the agent 100 px per unit, and add it to
    buffer, (obs_seqs, act_seqs), as the loop does: the env actions and the end position."""
    frames, actions = [_obs(pos)], []
    for _ in range(FRAMESKIP):
        actions.append(policy.act(None, frames[-1]))  # no arena clip nor cap: no env read
        pos = np.clip(pos + 100 * actions[-1], 0, 511)
        frames.append(_obs(pos))
    obs, act = model_segment(policy.preprocessor, aggregate_dct(frames), np.stack(actions),
                             FRAMESKIP)
    buffer[0].append(obs)
    buffer[1].append(act)
    return actions, pos


def _run(cls, train_steps):
    """CHUNKS chunks of cls: the env actions, and per chunk observe's stats and, where a
    training ran, their expected values."""
    policy = _policy(cls, train_steps)
    pos, buffer = np.array([256.0, 256.0]), ([], [])
    actions, rows = [], []
    for _ in range(CHUNKS):
        head, policy.losses = copy.deepcopy(policy.heads[0]), []  # before this chunk's training
        chunk, pos = _chunk(policy, pos, buffer)
        actions += chunk
        stats = policy.observe(*buffer)  # never cleared: no put-back
        rows.append((stats, *(_expected(policy, head) if not math.isnan(stats[ESTIMATE])
                              else (None, None, None))))
    return np.stack(actions), rows


@pytest.mark.parametrize("train_steps", [4, 0])
def test_prederror_logs_its_head_and_acts_as_before(train_steps):
    actions, rows = _run(_Recording, train_steps)
    before, _ = _run(_StatsFree, train_steps)
    assert np.array_equal(actions, before)  # bit for bit
    first = rows[0][0]  # no training at the first chunk start
    chunk_stats = set(CHUNK_STATS) - {HEAD_REPLAY}  # head_replay contact's alone
    assert set(first) == {*TRANSITION_STATS, *chunk_stats} and math.isnan(first[ESTIMATE])
    assert first[HEAD_STEPS] == 0 and first[CONTACT_PLAY] is False
    keys = {*TRANSITION_STATS, *chunk_stats, *([LOSS] if train_steps else [])}  # no steps, no loss
    for k, (stats, estimate, loss, target) in enumerate(rows):
        assert stats[CALIBRATION["frames"]] == min(3, k + 1)  # num_hist 3
        assert all(math.isfinite(stats[c]) for c in CALIBRATION.values())
        if k == 0:
            continue
        assert set(stats) == keys and all(math.isfinite(v) for v in stats.values())
        assert stats[HEAD_STEPS] == train_steps and stats[CONTACT_PLAY] is False
        assert stats[ESTIMATE] == pytest.approx(estimate, rel=1e-6)
        if train_steps:  # the mean of the steps' losses
            assert stats[LOSS] == pytest.approx(loss, rel=1e-6)
        last = rows[k - 1][0]  # the last chunk's calibration: its transition, this one's record
        assert last[CALIBRATION["z_loss"]] == pytest.approx(target, rel=1e-5)
        assert last[CALIBRATION["estimate"]] == pytest.approx(stats[ESTIMATE], rel=1e-5)


def test_calibration_skips_a_window_across_a_put_back():
    """A chunk whose window holds more chunk starts than the loop's buffer (cleared by a
    put-back within the window), or a chunk the put-back emptied the buffer at, has none."""
    policy = _policy(_Recording, 4)
    pos, buffer = np.array([256.0, 256.0]), ([], [])
    for _ in range(4):
        policy.losses = []
        _, pos = _chunk(policy, pos, buffer)
        stats = policy.observe(*buffer)
    assert stats[CALIBRATION["frames"]] == 3
    policy.losses = []
    _, pos = _chunk(policy, pos, buffer)
    stats = policy.observe([buffer[0][-1]], [buffer[1][-1]])  # 1 chunk since the last clear
    assert stats[CALIBRATION["frames"]] == 0
    assert all(math.isnan(stats[c]) for c in list(CALIBRATION.values())[:-1])
    stats = policy.observe([], [])  # the put-back in this chunk
    assert stats[CALIBRATION["frames"]] == 0 and math.isnan(stats[CALIBRATION["z_loss"]])


@pytest.mark.parametrize("contact_first", [False, True])
def test_contact_schedule_and_head_updates(contact_first):
    """Keep training on both phases' replay, but change head weights only during contact."""
    def build(**kwargs):
        return ContactPredErrorPolicy(explore_chunks=3, contact_chunks=2,
                                      contact_first=contact_first, head_contact_only=True, **kwargs)
    policy = _policy(build, 1)
    policy.contact = SimpleNamespace(act=lambda env, obs: np.array([0.001, 0.0]),
                                    set_task=Mock())
    pos, buffer = np.array([256.0, 256.0]), ([], [])
    expected = ([True, True, False, False, False] if contact_first
                else [False, False, False, True, True]) * 2
    for k, contact in enumerate(expected):
        before = [p.detach().clone() for p in policy.heads.parameters()]
        _, pos = _chunk(policy, pos, buffer)
        stats = policy.observe(*buffer)
        assert stats[CONTACT_PLAY] == contact
        assert stats[HEAD_STEPS] == int(contact and k > 0)
        changed = any(not torch.equal(a, b) for a, b in zip(before, policy.heads.parameters()))
        assert changed == (contact and k > 0)
        assert policy._replay_len() == k  # both controllers contribute transitions
        assert math.isfinite(stats[CALIBRATION["z_loss"]])
    assert policy.contact.set_task.call_args_list == [(({'jumped': True},),)] * 2


def test_contact_first_ten_percent_schedule_has_exact_blocks():
    """Pin the requested 25-contact/225-explore order, including the cycle boundary."""
    policy = object.__new__(ContactPredErrorPolicy)
    policy.explore_chunks, policy.contact_chunks, policy.contact_first = 225, 25, True
    policy.contact = SimpleNamespace(set_task=Mock())
    phases = [policy._contact_chunk(k) for k in range(10000)]
    assert phases == ([True] * 25 + [False] * 225) * 40
    assert sum(phases) == 1000
    assert policy.contact.set_task.call_count == 40


CONTACT_ACTION = np.array([0.001, 0.0])  # the stand-in contact controller's every env action


def _contact_replay_run(explore, contact, chunks, put_back_at=(), replay_size=2000):
    """chunks chunks of ContactPredErrorPolicy with head_replay contact and head_contact_only,
    explore first; put-backs (an empty buffer at observe) after the chunks in put_back_at.
    Returns the policy, per chunk observe's stats and whether the head's weights changed, and
    every window the head's batches drew (end, c) with the store's actions then."""
    def build(**kwargs):
        kwargs["replay_size"] = replay_size
        return ContactPredErrorPolicy(explore_chunks=explore, contact_chunks=contact,
                                      head_contact_only=True, head_replay="contact", **kwargs)
    policy = _policy(build, 1)
    policy.contact = SimpleNamespace(act=lambda env, obs: CONTACT_ACTION.copy(), set_task=Mock())
    drawn, real = [], policy._head_batch

    def spy(idx):
        for e, c in zip(policy._hend[idx].tolist(), policy._hlen[idx].tolist()):
            drawn.append(policy._store["action"][e - c : e].clone())
        return real(idx)

    policy._head_batch = spy
    pos, buffer, rows = np.array([256.0, 256.0]), ([], []), []
    for k in range(chunks):
        before = [p.detach().clone() for p in policy.heads.parameters()]
        _, pos = _chunk(policy, pos, buffer)
        if k in put_back_at:
            buffer = ([], [])
        stats = policy.observe(*buffer)
        changed = any(not torch.equal(a, b) for a, b in zip(before, policy.heads.parameters()))
        rows.append((stats, changed))
    return policy, rows, drawn


def _contact_model_action(policy):
    """The model action a contact chunk's constant env actions make."""
    obses = aggregate_dct([_obs(np.array([256.0, 256.0]))] * (FRAMESKIP + 1))
    _, action = model_segment(policy.preprocessor, obses,
                              np.stack([CONTACT_ACTION] * FRAMESKIP), FRAMESKIP)
    return action.flatten()


def test_contact_head_replay_holds_whole_contact_windows_only():
    """3 explore, 3 contact chunks, num_hist 3: only each contact phase's third transition has a
    window of contact play alone (chunks 5 and 11, recorded at the next chunk's start). The
    head trains only in contact chunks, only once that replay holds one, and every window its
    batches draw holds the contact controller's actions alone. The replay of both phases, the
    calibration and the newest estimate go on for every chunk."""
    policy, rows, drawn = _contact_replay_run(3, 3, 13)
    sizes = [stats[HEAD_REPLAY] for stats, _ in rows]
    assert sizes == [0] * 6 + [1] * 6 + [2]
    contact = [stats[CONTACT_PLAY] for stats, _ in rows]
    assert contact == ([False] * 3 + [True] * 3) * 2 + [False]
    trains = [contact[k] and sizes[k] > 0 for k in range(13)]  # chunks 9, 10, 11
    assert [changed for _, changed in rows] == trains
    assert [stats[HEAD_STEPS] for stats, _ in rows] == [int(t) for t in trains]
    assert len(drawn) == 3  # one window a step, from a replay of one
    want = _contact_model_action(policy)
    for actions in drawn:  # the window's every action: the contact controller's
        assert len(actions) == 3
        assert all(torch.allclose(a, want) for a in actions)
    assert policy._replay_len() == 12  # both phases still fill the replay
    assert all(math.isfinite(stats[CALIBRATION["z_loss"]]) for stats, _ in rows)
    assert all(math.isfinite(stats[ESTIMATE]) for stats, _ in rows[1:])


def test_a_put_back_shortens_a_contact_window_as_the_replay_does():
    """A put-back after the first contact chunk (3) drops its transition; chunk 4's window then
    starts at chunk 4 (1 action, the contact one): eligible, recorded at chunk 5's start. So a
    short window enters only where the actual history is short."""
    policy, rows, drawn = _contact_replay_run(3, 3, 7, put_back_at=(3,))
    assert [stats[HEAD_REPLAY] for stats, _ in rows] == [0] * 5 + [1, 2]
    assert policy._hlen.tolist() == [1, 2]
    assert [changed for _, changed in rows] == [False] * 5 + [True, False]
    assert all(torch.allclose(a, _contact_model_action(policy)) for w in drawn for a in w)


def test_head_replay_mixed_is_the_default_and_contact_logs_its_size():
    policy = _policy(lambda **kw: ContactPredErrorPolicy(3, 2, **kw), 1)
    assert policy.head_replay == "mixed" and policy._head_len() == policy._replay_len()
    policy.contact = SimpleNamespace(act=lambda env, obs: CONTACT_ACTION.copy(), set_task=Mock())
    pos, buffer = np.array([256.0, 256.0]), ([], [])
    _, pos = _chunk(policy, pos, buffer)
    assert HEAD_REPLAY not in policy.observe(*buffer) and "contact" not in policy._store
    with pytest.raises(ValueError, match="head_replay"):
        _policy(lambda **kw: ContactPredErrorPolicy(3, 2, head_replay="contacts", **kw), 1)


def test_contact_head_replay_survives_fifo_and_store_shifts():
    """replay_size 3: both replays drop their oldest, the store its unheld frames, and the
    head's windows shift with it. Every head window still holds contact actions alone, its own
    flag and the store's agreeing; the head replay keeps the last 3 eligible transitions and
    spans more chunks than the replay of both phases (3 explore, 5 contact: 3 a phase)."""
    policy, rows, drawn = _contact_replay_run(3, 5, 26, replay_size=3)
    sizes = [stats[HEAD_REPLAY] for stats, _ in rows]
    assert sizes == [0] * 6 + [1, 2, 3, 3, 3, 3, 3, 3, 3] + [3] * 8 + [3, 3, 3]
    assert len(policy._end) == 3 and len(policy._hend) == 3
    assert int((policy._hend - policy._hlen).min()) >= 0  # every window inside the store
    assert int(policy._hend.min()) < int(policy._end.min())  # older than the mixed replay's
    want = _contact_model_action(policy)
    for e, c in zip(policy._hend.tolist(), policy._hlen.tolist()):
        assert bool(policy._store["contact"][e - c : e].all())
        assert all(torch.allclose(a, want) for a in policy._store["action"][e - c : e])
    assert drawn and all(torch.allclose(a, want) for w in drawn for a in w)
