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

EXPLORERS = [PredErrorPolicy, DisagreePolicy, PredictionDisagreePolicy, ProgressPolicy,
             EnsembleDisagreePolicy, EmpowermentPolicy, InfoGainPolicy]


class _Contact:
    def set_task(self, task):
        pass


def _explorer(cls):
    """cls with what set_task reads and resets, at a chunk start mid-stream (no env action
    queued): no world model."""
    policy = cls.__new__(cls)
    policy.arena_clip, policy.contact, policy._queue = True, _Contact(), []  # never-reset
    policy._memo, policy._hist = "plan tail", "frames"
    policy._frames, policy._acts, policy._contact = ["frame"], ["action"], [("obs", "action")]
    policy._store, policy._end = {"visual": torch.zeros(3, 1)}, torch.tensor([1])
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
    assert vars(policy).keys() == before.keys() and policy._queue == []
    assert all(vars(policy)[k] is v for k, v in before.items() if k != "_queue")


@pytest.mark.parametrize("cls", EXPLORERS[:5])  # empowerment and infogain keep the memo
def test_a_jump_drops_the_plan_memo(cls):
    policy = _explorer(cls)
    policy.set_task({"obs_g": None, "jumped": True})
    assert policy._memo is None
