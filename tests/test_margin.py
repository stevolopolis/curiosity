"""The success check's log margin (eval_state), on every environment yaml: log max(joint / 20 px,
angle / (pi/9)) over the objects, a circle's angle left out, so < 0 iff success; on states
around the environment's eval goals, and at the tolerances.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import numpy as np
import pytest
from omegaconf import OmegaConf

from env.pusht.pusht_wrapper import PushTWrapper
from online.environment import ENV_DIR, load

ENVIRONMENTS = sorted(ENV_DIR.glob("*.yaml"))


def _world(path):
    cfg = OmegaConf.load(path)
    world = PushTWrapper(with_velocity=True)
    world.update_env({"objects": OmegaConf.to_container(cfg.setup.objects)})
    return cfg, world


@pytest.mark.parametrize("path", ENVIRONMENTS, ids=lambda p: p.stem)
def test_margin_is_negative_iff_success(path):
    cfg, world = _world(path)
    rng = np.random.default_rng(0)
    outcomes = []
    for pair in load(cfg, "goals")["stages"][0]["eval"]:
        goal = np.asarray(pair["goal"], np.float32)  # as the success eval's state_g
        probes = [np.asarray(pair["start"], np.float64)]
        for _ in range(4):  # the agent and every object moved and turned around the goal
            near = goal.astype(np.float64)
            near[:-2] += rng.normal(0, 6, near.size - 2)  # px on xy
            near[4:-2:3] = goal[4:-2:3] + rng.uniform(-0.5, 0.5, len(world.objects))  # radians
            probes.append(near)
        for cur in probes:
            result = world.eval_state(goal, cur)
            assert result["success"] == (result["margin"] < 0), (pair, cur, result)
            outcomes.append(result["success"])
    assert 0.1 < np.mean(outcomes) < 0.9  # both outcomes, so the test is not vacuous


@pytest.mark.parametrize("path", ENVIRONMENTS, ids=lambda p: p.stem)
def test_margin_at_the_tolerances(path):
    cfg, world = _world(path)
    goal = np.round(load(cfg, "goals")["stages"][0]["eval"][0]["goal"]).astype(np.float32)

    def margin(cur, success):
        result = world.eval_state(goal, cur)
        assert result["success"] == success
        return result["margin"]

    for i, obj in enumerate(world.objects):
        at = goal.copy()
        at[2 + 3 * i: 4 + 3 * i] += (12, 16)  # the object exactly 20 px off
        assert margin(at, False) == 0
        at = goal.copy()
        at[0] += 12  # the joint exactly 20 px: the agent 12 px, the object 16 px off
        at[3 + 3 * i] += 16
        assert margin(at, False) == 0
        at[3 + 3 * i] -= 0.01
        assert margin(at, True) < 0
        near = goal.copy()
        near[:2] += (6, 8)  # every joint 10 px: half the tolerance
        assert np.isclose(margin(near, True), np.log(0.5))
        near[4 + 3 * i] += np.pi / 9 * 0.75  # three quarters of the angle's tolerance
        if obj["shape"] == "circle":
            near[4 + 3 * i] += np.pi  # a circle's angle is free
            assert np.isclose(margin(near, True), np.log(0.5))
            continue
        assert np.isclose(margin(near, True), np.log(0.75))
        near[4 + 3 * i] = goal[4 + 3 * i] + np.pi / 9  # the angle at its tolerance
        result = world.eval_state(goal, near)
        assert result["success"] == (result["margin"] < 0) and abs(result["margin"]) < 1e-6
