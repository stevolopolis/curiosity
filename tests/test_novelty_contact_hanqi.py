"""ContactNoveltyPolicy's alternation (online/novelty_hanqi.py), with stubs for the world model,
the contact policy and the plan: which chunks play contact, that contact chunks' frames join the
memory unencoded, that a contact phase resets the push and drops the stale plan."""

import numpy as np
import pytest
import torch

from online.novelty_hanqi import ContactNoveltyPolicy


class _Contact:
    def __init__(self):
        self.resets = 0

    def set_task(self, task):
        self.resets += task.get("jumped", False)

    def act(self, env, obs):
        return np.full(2, -1.0, dtype=np.float32)


class _Pre:
    def denormalize_actions(self, a):
        return a


def _policy(explore, contact, frameskip=2, contact_first=False):
    p = object.__new__(ContactNoveltyPolicy)
    p.preprocessor, p.frameskip, p.arena_clip, p.max_action = _Pre(), frameskip, False, None
    p._queue, p._project = [], None
    p.contact, p.device = _Contact(), "cpu"
    p._frames, p._latents, p._memo = None, None, "stale"
    p.explore_chunks, p.contact_chunks, p.contact_first = explore, contact, contact_first
    p._steps, p.in_contact = 0, False
    p.plans = 0

    def plan(obs):  # NoveltyPolicy._plan's frame handling, without the encoder or CEM
        p._frames = torch.cat([p._frames, torch.as_tensor(obs["visual"])[None]]) \
            if p._frames is not None else torch.as_tensor(obs["visual"])[None]
        p.plans += 1
        p._memo = "plan"
        return torch.ones(1, 1, 2 * frameskip)

    p._plan = plan
    return p


def _run(p, chunks):
    kinds = []
    for c in range(chunks):
        for k in range(p.frameskip):
            obs = {"visual": np.full((4, 4, 3), c * 10 + k, dtype=np.uint8)}
            a = p.act(None, obs)
            if k == 0:
                kinds.append("c" if a[0] < 0 else "e")
    return "".join(kinds)


def test_alternates_explore_then_contact():
    p = _policy(explore=2, contact=3)
    assert _run(p, 10) == "eeccceeccc"
    assert p.plans == 4
    assert p.contact.resets == 2  # one per contact phase


def test_contact_first():
    p = _policy(explore=2, contact=1, contact_first=True)
    assert _run(p, 6) == "ceecee"


def test_every_chunk_start_joins_the_memory_once():
    p = _policy(explore=1, contact=2, frameskip=3)
    _run(p, 6)
    starts = p._frames[:, 0, 0, 0].tolist()
    assert starts == [c * 10 for c in range(6)]  # chunk starts only, in order, no duplicates
    assert p._latents is None  # contact chunks never encode


def test_contact_phase_drops_the_plan():
    p = _policy(explore=1, contact=1, frameskip=1)
    p.act(None, {"visual": np.zeros((4, 4, 3), np.uint8)})
    assert p._memo == "plan"
    p.act(None, {"visual": np.zeros((4, 4, 3), np.uint8)})
    assert p.in_contact and p._memo is None


@pytest.mark.parametrize("bad", [dict(explore_chunks=0, contact_chunks=1),
                                 dict(explore_chunks=1, contact_chunks=1, warmup=5)])
def test_rejects_bad_settings(bad):
    with pytest.raises(ValueError):
        ContactNoveltyPolicy(**bad)
