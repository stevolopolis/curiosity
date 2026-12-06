"""Full candidate traces stay aligned and do not change the search or its random draws."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from online.trajectory import CEMRecorder
from tests.test_cem_search import _ToyCEM, _kwargs, _peak


@pytest.mark.parametrize("search", [{}, {"dns_k": 3}, {"horizon_schedule": [5, 3, 1]}])
def test_details_preserve_search_and_pair_each_visual_with_its_actions(search):
    env = SimpleNamespace(sim_hz=100, control_hz=10, k_p=100, k_v=20, action_scale=100)
    pre = SimpleNamespace(action_mean=np.zeros(2), action_std=np.ones(2))
    proprio = np.array([[100., 100., 0., 0.], [200., 200., 0., 0.], [300., 300., 0., 0.]])
    obs = {"visual": torch.zeros(3, 1, 1, 2)}
    results = []
    for windows in [(), ((7, 7),)]:
        cem = _ToyCEM(_peak, **_kwargs(num_samples=12, topk=3, opt_steps=3,
                                      rollout_batch=12, **search))
        recorder = CEMRecorder(env, pre, 1, lambda: (7, proprio), clip=False,
                               detail_windows=windows)
        cem.recorder = recorder
        torch.manual_seed(123)
        plan, _ = cem.plan(obs, obs, active=[True, False, True])
        results.append((plan, torch.get_rng_state(), recorder.pop(), recorder.pop_details()))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])
    assert results[0][3] == []
    assert [int(d["goal"]) for d in results[1][3]] == [0, 2]
    for ordinary, recorded, detail in zip(results[0][2], results[1][2], results[1][3]):
        for key in ordinary:
            np.testing.assert_equal(ordinary[key], recorded[key])
        np.testing.assert_equal(detail["cem_score"], recorded["cem_score"])
        # The toy declares its action vector as its descriptor, independently of the recorder.
        np.testing.assert_equal(detail["cem_visual"], detail["cem_actions"])
        assert detail["cem_visual"].dtype == np.float32
        for iteration, horizon in enumerate(detail["cem_horizon"]):
            assert np.isnan(detail["cem_visual"][iteration, :, horizon:]).all()
    assert recorder.pop_details() == []


def test_detail_windows_are_explicit_and_need_trajectory_fields():
    env = SimpleNamespace()
    pre = SimpleNamespace(action_mean=np.zeros(2), action_std=np.ones(2))
    where = lambda: (8, np.zeros((1, 4)))
    rec = CEMRecorder(env, pre, 1, where, False, detail_windows=[(7, 7)])
    assert not rec.wants_details
    with pytest.raises(ValueError, match="require trajectory"):
        CEMRecorder(env, pre, 1, where, False, fields=False, detail_windows=[(7, 7)])
    with pytest.raises(ValueError, match="inclusive"):
        CEMRecorder(env, pre, 1, where, False, detail_windows=[(9, 7)])
