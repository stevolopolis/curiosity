"""PredErrorPolicy's head batches with recent_batch x: once the replay holds batch_size
transitions, each batch is the newest x, all of them, then the next batch_size - x of a uniform
permutation of the whole replay from the policy's seeded generator, today's draw; a smaller
replay is taken whole, as today; x 0 draws bit for bit as before the setting, and x past
batch_size is refused. The prederror arms keep x 0; the recent_mix arms set 32. On
test_prederror_stats' tiny world model on the CPU.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import numpy as np
import pytest
import torch

from online.explorers.curiosity import PredErrorPolicy
from tests.test_contact_warmup import _preprocessor
from tests.test_explorer_cem import _explorer
from tests.test_prederror_stats import FRAMESKIP, _obs, _wm

BATCH = 256


def _policy(cls=PredErrorPolicy, recent_batch=0, batch_size=BATCH):
    """cls on the tiny world model, CEM from the first chunk (no warm-up)."""
    return cls(
        wm=_wm(), preprocessor=_preprocessor(), frameskip=FRAMESKIP, action_dim=2 * FRAMESKIP,
        seed=0, plan_cfg="adajepa_plan_cem_pushobj.yaml", hidden=16, replay_size=2000,
        train_steps=4, batch_size=batch_size, lr=1e-3, warmup=0, recent_batch=recent_batch,
        contact={"_target_": "types.SimpleNamespace"},  # no warm-up: never plays
    )


def _draws(recent_batch, n, k=5):
    """k batches of a replay of n transitions, and today's draws from the same generator: the
    first batch_size of a permutation of the whole replay each."""
    policy = _policy(recent_batch=recent_batch)
    policy._end = torch.arange(n)  # _replay_len: n transitions; _draw reads nothing else
    rng = torch.Generator().set_state(policy._rng.get_state())
    today = [torch.randperm(n, generator=rng)[:BATCH] for _ in range(k)]
    return [policy._draw() for _ in range(k)], today


@pytest.mark.parametrize("n", [100, 256, 2000])
def test_recent_batch_0_draws_as_before(n):
    batches, today = _draws(0, n)
    assert all(torch.equal(b, t) for b, t in zip(batches, today))  # bit for bit


@pytest.mark.parametrize("n", [256, 2000])
def test_a_batch_holds_the_newest_32_and_todays_draw_of_the_rest(n):
    batches, today = _draws(32, n)
    for batch, t in zip(batches, today):
        assert torch.equal(batch[:32], torch.arange(n - 32, n))  # all of the newest 32
        assert torch.equal(batch[32:], t[: BATCH - 32])  # uniform over the whole replay


@pytest.mark.parametrize("n", [1, 100, 255])
def test_a_smaller_replay_is_taken_whole(n):
    batches, today = _draws(32, n)
    assert all(torch.equal(b, t) for b, t in zip(batches, today))  # all of it, as today
    assert all(sorted(b.tolist()) == list(range(n)) for b in batches)


class _Batches(PredErrorPolicy):
    """PredErrorPolicy keeping, per _batch call, the replay's length and the indices."""

    def _batch(self, idx):
        self.batches.append((self._replay_len(), idx.tolist()))
        return super()._batch(idx)


def test_the_head_trains_on_batches_holding_the_newest():
    torch.manual_seed(0)  # the world model's init and CEM's draws
    policy, pos = _policy(_Batches, recent_batch=2, batch_size=4), np.array([256.0, 256.0])
    policy.batches = []
    for _ in range(8 * FRAMESKIP):  # 8 chunks: 7 trainings, on replays of 1..7
        pos = np.clip(pos + 100 * policy.act(None, _obs(pos)), 0, 511)
    trainings = [policy.batches[i : i + 5] for i in range(0, len(policy.batches), 5)]
    assert [n for n, _ in policy.batches[::5]] == list(range(1, 8))  # each: estimate, 4 steps
    for estimate, *steps in trainings:
        n = estimate[0]
        assert estimate[1] == [n - 1]  # the newest transition's estimate
        for _, idx in steps:
            assert len(idx) == min(n, 4)
            if n < 4:  # all of a smaller replay
                assert sorted(idx) == list(range(n))
            else:  # the newest 2, then 2 of the whole replay
                assert idx[:2] == [n - 2, n - 1] and len(set(idx[2:])) == 2


@pytest.mark.parametrize("recent_batch", [-1, BATCH + 1])
def test_recent_batch_outside_0_to_batch_size_is_refused(recent_batch):
    with pytest.raises(ValueError, match="policy.recent_batch"):
        _policy(recent_batch=recent_batch)


@pytest.mark.parametrize("name, recent_batch, action_input", [
    ("prederror", 0, True), ("prederror_no_action", 0, False),
    ("prederror_recent_mix", 32, True), ("prederror_no_action_recent_mix", 32, False),
])
def test_the_arms_set_recent_batch(name, recent_batch, action_input):
    policy = _explorer(name)
    assert (policy.recent_batch, policy.action_input) == (recent_batch, action_input)
    assert (policy.batch_size, policy.replay_size) == (BATCH, 2000)
