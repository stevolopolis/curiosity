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
        goal = np.asarray(pair["goal"], np.float32)  # cast as the success eval casts state_g
        probes = [np.asarray(pair["start"], np.float64)]
        for _ in range(4):  # move and turn the agent and every object around the goal
            near = goal.astype(np.float64)
            near[:-2] += rng.normal(0, 6, near.size - 2)  # shift every xy, px
            near[4:-2:3] = goal[4:-2:3] + rng.uniform(-0.5, 0.5, len(world.objects))  # turn, rad
            probes.append(near)
        probes.append(np.where(np.arange(goal.size) == 0, np.nan, goal))  # lose the agent's x
        for cur in probes:
            result = world.eval_state(goal, cur)
            assert result["success"] == (result["margin"] < 0), (pair, cur, result)
            outcomes.append(result["success"])
    assert 0.1 < np.mean(outcomes) < 0.9  # check both outcomes occur: the test is not vacuous


@pytest.mark.parametrize("path", ENVIRONMENTS, ids=lambda p: p.stem)
def test_margin_at_the_tolerances(path):
    cfg, world = _world(path)
    goal = np.round(load(cfg, "goals")["stages"][0]["eval"][0]["goal"]).astype(np.float32)
    xy = [slice(2 + 3 * i, 4 + 3 * i) for i in range(len(world.objects))]  # each object's xy

    def margin(cur, success):
        result = world.eval_state(goal, cur)
        assert result["success"] == success
        return result["margin"]

    for i, obj in enumerate(world.objects):
        a = 4 + 3 * i  # the object's angle
        cur = goal.copy()
        cur[xy[i]] += (12, 16)  # move the object exactly 20 px
        assert margin(cur, False) == 0
        cur = goal.copy()
        cur[[0, 3 + 3 * i]] += (12, 16)  # split the joint's 20 px: agent x 12, object y 16
        assert margin(cur, False) == 0
        cur[3 + 3 * i] -= 0.01  # bring the joint just inside 20 px
        assert margin(cur, True) < 0
        cur = goal.copy()
        for x in xy:
            cur[x] += (18, 24)  # move every object 30 px
        cur[xy[i]] += (6, 8)  # move this one 40 px, the worst
        assert np.isclose(margin(cur, False), np.log(2))
        cur = goal.copy()
        cur[:2] += (6, 8)  # move the agent 10 px: every joint at half its tolerance
        assert np.isclose(margin(cur, True), np.log(0.5))
        cur[a] += 2 * np.pi / 9  # turn the object by twice the angle's tolerance
        if obj["shape"] == "circle":  # skip the angle: a circle's is free
            assert np.isclose(margin(cur, True), np.log(0.5))
            continue
        assert np.isclose(margin(cur, False), np.log(2))
        cur[a] = goal[a] + 0.75 * np.pi / 9  # turn it by three quarters of the tolerance
        assert np.isclose(margin(cur, True), np.log(0.75))
        cur[a] = goal[a] + np.pi / 9  # turn it by the tolerance itself
        result = world.eval_state(goal, cur)
        assert result["success"] == (result["margin"] < 0) and abs(result["margin"]) < 1e-6
