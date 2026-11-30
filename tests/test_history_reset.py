"""A policy that rolls out from its last real frames drops them when the loop says the frames
jump (task["jumped"]: the env restarts, or a curriculum change lands in place), and keeps them
across a target start in a never-reset world that did not change. There, a target start leaves
every explorer as it was, so no target steers what it collects; a jump also drops the plan's
memo, except in empowerment and infogain, which keep it."""

import pytest
import torch

from online.curiosity import (
    DisagreePolicy,
    EnsembleDisagreePolicy,
    PredErrorPolicy,
    PredictionDisagreePolicy,
    ProgressPolicy,
    _PredictionPolicy,
)
from online.empowerment import EmpowermentPolicy
from online.infogain import InfoGainPolicy

CURIOSITY = [PredErrorPolicy, DisagreePolicy, PredictionDisagreePolicy, ProgressPolicy]
DROP_MEMO = CURIOSITY + [EnsembleDisagreePolicy]  # empowerment and infogain keep the memo
EXPLORERS = DROP_MEMO + [EmpowermentPolicy, InfoGainPolicy]


class _Contact:
    def set_task(self, task):
        pass


def _state():
    """What set_task reads and resets, at a chunk start mid-stream (no env action queued)."""
    return {"_queue": [], "_memo": "plan tail", "_hist": "frames", "_frames": ["frame"],
            "_acts": ["action"], "_contact": [("obs", "action")],
            "_store": {"visual": torch.zeros(3, 1)}, "_end": torch.tensor([1])}


def _explorer(cls):
    policy = cls.__new__(cls)  # set_task alone: no world model
    policy.arena_clip, policy.contact = True, _Contact()  # never-reset
    vars(policy).update(_state())
    return policy


@pytest.mark.parametrize("cls", [_PredictionPolicy, EnsembleDisagreePolicy, EmpowermentPolicy])
@pytest.mark.parametrize("jumped", [False, True])
def test_jumped_drops_the_history(cls, jumped):
    policy = cls.__new__(cls)  # set_task alone: no world model
    policy.arena_clip, policy.contact, policy._hist = True, _Contact(), "frames"  # never-reset
    policy.set_task({"obs_g": None, "jumped": jumped})
    assert (policy._hist is None) == jumped


@pytest.mark.parametrize("cls", EXPLORERS)
def test_a_target_start_leaves_the_explorer_as_it_was(cls):
    policy = _explorer(cls)
    before = dict(vars(policy))
    policy.set_task({"obs_g": None, "jumped": False})
    assert vars(policy).keys() == before.keys()
    assert all(vars(policy)[k] is v for k, v in before.items() if k != "_queue")  # not rebuilt
    state = _state()  # nor emptied in place
    assert all(vars(policy)[k] == state[k] for k in ("_queue", "_memo", "_hist", "_frames",
                                                     "_acts", "_contact"))
    assert len(policy._store["visual"]) == 3 and torch.equal(policy._end, state["_end"])


@pytest.mark.parametrize("cls", DROP_MEMO)
def test_a_jump_drops_the_plan_memo(cls):
    policy = _explorer(cls)
    policy.set_task({"obs_g": None, "jumped": True})
    assert policy._memo is None


@pytest.mark.parametrize("cls", CURIOSITY)
def test_a_jump_drops_the_transition_in_progress(cls):
    policy = _explorer(cls)
    policy.set_task({"obs_g": None, "jumped": True})
    assert policy._frames == policy._acts == policy._contact == []
    if cls is PredErrorPolicy:  # and the stored frames past the newest window
        assert len(policy._store["visual"]) == int(policy._end.max()) + 1 == 2
