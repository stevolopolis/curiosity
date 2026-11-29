"""A policy that rolls out from its last real frames drops them when the loop says the frames
jump (task["jumped"]: the env restarts, or a curriculum change lands in place), and keeps them
across a target start in a never-reset world that did not change."""

import pytest

from online.curiosity import EnsembleDisagreePolicy, _PredictionPolicy
from online.empowerment import EmpowermentPolicy


class _Contact:
    def set_task(self, task):
        pass


@pytest.mark.parametrize("cls", [_PredictionPolicy, EnsembleDisagreePolicy, EmpowermentPolicy])
@pytest.mark.parametrize("jumped", [False, True])
def test_jumped_drops_the_history(cls, jumped):
    policy = cls.__new__(cls)  # set_task alone: no world model
    policy.arena_clip, policy.contact, policy._hist = True, _Contact(), "frames"  # never-reset
    policy.set_task({"obs_g": None, "jumped": jumped})
    assert (policy._hist is None) == jumped
