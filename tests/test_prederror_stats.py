"""PredErrorPolicy's observe returns, once per training at a chunk start, the mean loss of that
training's Adam steps (none without steps), the head's estimate, before the steps, of the log
one-step prediction error of the transition just recorded, and that transition's realized log
error, the head's target; the estimate and the realized errors NaN where no training ran. Every
chunk it returns the head's steps at its start and that it was not contact play. Taking them
draws from no RNG and feeds nothing back: the actions match, bit for bit, those of the code
before them, its training loop included. The run starts with random draws
and plans with the release's CEM once the replay holds MIN_REPLAY transitions. The world model is
a tiny VWorldModel on the CPU: the release's proprio and action embeddings, a linear encoder and
a frame-causal predictor with dropout, in eval mode as the loop runs it.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import copy
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD
from models.proprio import ProprioceptiveEmbedding
from models.visual_world_model import VWorldModel
from online.curiosity import PredErrorPolicy
from online.trajectory import CHUNK_STATS, CONTACT_PLAY, HEAD_STEPS, REALIZED, TRANSITION_STATS
from preprocessor import Preprocessor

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


def _run(cls, train_steps):
    """CHUNKS chunks of cls, each env action moving the agent 100 px per unit: the env actions,
    the stats of chunks no training ran at, and per chunk a training ran at, observe's stats and
    their expected values."""
    torch.manual_seed(0)  # the world model's init and CEM's draws
    policy = cls(
        wm=_wm(),
        preprocessor=Preprocessor(ACTION_MEAN, ACTION_STD, None, None, PROPRIO_MEAN,
                                  PROPRIO_STD, lambda x: x),
        frameskip=FRAMESKIP, action_dim=2 * FRAMESKIP, seed=0,
        plan_cfg="adajepa_plan_cem_pushobj.yaml", hidden=16, replay_size=2000,
        min_replay=MIN_REPLAY, train_steps=train_steps, batch_size=256, lr=1e-3, warmup=0,
        contact={"_target_": "types.SimpleNamespace"},  # no warm-up: never plays
    )
    pos = np.array([256.0, 256.0])
    actions, rows, untrained = [], [], []
    for _ in range(CHUNKS):
        head, policy.losses = copy.deepcopy(policy.heads[0]), []  # before this chunk's training
        for _ in range(FRAMESKIP):
            actions.append(policy.act(None, _obs(pos)))  # no arena clip nor cap: no env read
            pos = np.clip(pos + 100 * actions[-1], 0, 511)
        stats = policy.observe([None], [None])  # a non-empty buffer: no put-back
        if math.isnan(stats[ESTIMATE]):
            untrained.append(stats)
        else:
            rows.append((stats, *_expected(policy, head)))
    return np.stack(actions), untrained, rows


@pytest.mark.parametrize("train_steps", [4, 0])
def test_prederror_logs_its_head_and_acts_as_before(train_steps):
    actions, untrained, rows = _run(_Recording, train_steps)
    before, _, _ = _run(_StatsFree, train_steps)
    assert np.array_equal(actions, before)  # bit for bit
    assert len(untrained) == 1  # the first chunk's
    assert set(untrained[0]) == {*TRANSITION_STATS, *CHUNK_STATS}
    assert all(math.isnan(untrained[0][k]) for k in TRANSITION_STATS)
    assert untrained[0][HEAD_STEPS] == 0 and untrained[0][CONTACT_PLAY] is False
    assert len(rows) == CHUNKS - 1  # a training at every chunk start past the first
    keys = {*TRANSITION_STATS, *CHUNK_STATS, *([LOSS] if train_steps else [])}  # no steps, no loss
    for stats, estimate, loss, target in rows:
        assert set(stats) == keys and all(math.isfinite(v) for v in stats.values())
        assert stats[HEAD_STEPS] == train_steps and stats[CONTACT_PLAY] is False
        assert stats[ESTIMATE] == pytest.approx(estimate, rel=1e-6)
        assert stats[REALIZED["z_loss"]] == pytest.approx(target, rel=1e-6)
        if train_steps:  # the mean of the steps' losses
            assert stats[LOSS] == pytest.approx(loss, rel=1e-6)
