"""The success check up to each shape's rotational symmetry (eval_state): a shape turned by its
period about its centre looks the same and meets the goal; 20 deg past that turn it does not; a
shape without a symmetry keeps the check as it was; a grown object takes its outline's
(block_symmetry), a square grown on two opposite sides 180 deg.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import numpy as np
import pymunk
import pytest
from omegaconf import OmegaConf
from shapely.geometry import Polygon
from shapely.ops import unary_union

from env.pusht.pusht_env import PushTEnv, block_symmetry
from env.pusht.pusht_wrapper import PushTWrapper
from online.environment import ENV_DIR, block_polygons, stage_world

GOAL = np.array([100, 420, 250, 260, 0.4, 0, 0], np.float32)  # the agent apart, at rest
TOL = np.pi / 9  # the angle's tolerance, 20 deg
DEG = np.pi / 180
GROWING = OmegaConf.load(ENV_DIR / "square_growing.yaml")
SYMMETRY = {  # per shape that turns into itself: (period, rad; centre, body frame, px at 40)
    "square": (np.pi / 2, (0.0, 0.0)),
    "+": (np.pi / 2, (0.0, 0.0)),
    "triangle": (2 * np.pi / 3, (0.0, 0.0)),
    "I": (np.pi, (0.0, 0.0)),
    "Z": (np.pi, (20.0, 0.0)),  # its centre of mass
}


def _world(objects):
    world = PushTWrapper(with_velocity=True)
    world.update_env({"objects": objects})
    return world


def _rotation(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def _turned(state, i, turn, centre):
    """The state with object i turned by `turn` (rad) about its point `centre` (body frame, px),
    which stays where it was: float32, as the eval's states."""
    out = np.asarray(state, np.float64).copy()
    xy, a = slice(2 + 3 * i, 4 + 3 * i), 4 + 3 * i
    out[xy] += (_rotation(out[a]) - _rotation(out[a] + turn)) @ centre
    out[a] += turn
    return out.astype(np.float32)


def _footprint(obj, state, i):
    """Object i's outline in the world at its pose in the state: origin + R(angle) v."""
    turn, origin = _rotation(state[4 + 3 * i]), np.asarray(state[2 + 3 * i : 4 + 3 * i])
    return unary_union([Polygon(p @ turn.T + origin) for p in block_polygons(obj)])


def _same(a, b):
    """Two outlines cover the same area, but for float32 states' rounding (~1e-5 px)."""
    return a.symmetric_difference(b).area < 1e-6 * a.area


def _raw_check(objects, goal_state, cur_state):
    """The check before symmetry (eval_state at 4233bfd): (success, margin)."""
    success, ratio = True, 0.0
    for i, obj in enumerate(objects):
        idx = [0, 1, 2 + 3 * i, 3 + 3 * i]
        pos_diff = np.linalg.norm(goal_state[idx] - cur_state[idx])
        a = 4 + 3 * i
        angle_diff = np.abs((goal_state[a] - cur_state[a] + np.pi) % (2 * np.pi) - np.pi)
        angle_ok = obj["shape"] == "circle" or angle_diff < np.pi / 9
        success = success and pos_diff < 20 and angle_ok
        ratio = np.maximum(ratio, pos_diff / 20)
        if obj["shape"] != "circle":
            ratio = np.maximum(ratio, angle_diff / (np.pi / 9))
    return success, np.log(ratio)


def _probes(goal, n_objects, seed):
    """States around the goal: every xy moved (sd 8 px), every angle turned by a multiple of 30
    deg plus noise (sd 8 deg), float32."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(300):
        cur = goal.astype(np.float64)
        cur[:-2] += rng.normal(0, 8, cur.size - 2)
        cur[4:-2:3] = goal[4:-2:3] + rng.integers(-12, 12, n_objects) * 30 * DEG
        cur[4:-2:3] += rng.normal(0, 8 * DEG, n_objects)
        out.append(cur.astype(np.float32))
    return out


@pytest.mark.parametrize("shape", sorted(SYMMETRY))
def test_a_turn_by_the_period_looks_the_same_and_meets_the_goal(shape):
    """Every multiple of the period, about the shape's centre, leaves the env's own outline
    (block_polygons) where it was, and the check passes."""
    obj = {"shape": shape}
    world, (period, centre) = _world([obj]), SYMMETRY[shape]
    goal = _footprint(obj, GOAL, 0)
    for k in range(1, round(2 * np.pi / period)):
        for turn in (k * period, -k * period):
            cur = _turned(GOAL, 0, turn, centre)
            assert _same(goal, _footprint(obj, cur, 0)), (k, turn)
            assert world.eval_state(GOAL, cur)["success"], (k, turn)


@pytest.mark.parametrize("shape", sorted(SYMMETRY))
def test_the_tolerance_holds_about_each_turn(shape):
    """Within 20 deg of a multiple of the period the check passes, its margin the angle's share
    of the tolerance; just past 20 deg it fails."""
    world, (period, centre) = _world([{"shape": shape}]), SYMMETRY[shape]
    for k in range(round(2 * np.pi / period)):
        for sign in (1, -1):
            for share, success in ((0.5, True), (0.975, True), (1.025, False)):
                cur = _turned(GOAL, 0, k * period + sign * share * TOL, centre)
                result = world.eval_state(GOAL, cur)
                assert result["success"] == success, (k, sign, share)
                assert np.isclose(result["margin"], np.log(share), atol=1e-4), (k, sign, share)


def test_a_z_turned_about_its_centre_of_mass_meets_the_goal_its_origin_40_px_off():
    """A Z turned 180 deg about its centre of mass, (20, 0) px in its body frame, looks the same
    and passes, though the state's origin moved 40 px (the check before failed it); turned about
    its origin, it looks different and fails."""
    obj = {"shape": "Z"}
    world = _world([obj])
    body = object.__new__(PushTEnv)  # the env's own Z, to read its centre of mass
    body.space = pymunk.Space()
    assert tuple(body.add_shape("Z", (0, 0), 0, scale=40).center_of_gravity) == (20, 0)
    cur = _turned(GOAL, 0, np.pi, (20.0, 0.0))
    assert np.isclose(np.linalg.norm(cur[2:4] - GOAL[2:4]), 40, atol=1e-3)
    assert _same(_footprint(obj, GOAL, 0), _footprint(obj, cur, 0))
    assert world.eval_state(GOAL, cur)["success"]
    assert not _raw_check([obj], GOAL, cur)[0]
    about_origin = _turned(GOAL, 0, np.pi, (0.0, 0.0))
    assert not _same(_footprint(obj, GOAL, 0), _footprint(obj, about_origin, 0))
    assert not world.eval_state(GOAL, about_origin)["success"]


def test_each_object_turns_about_its_own_centre():
    """In a world of a triangle and a Z, the triangle turned 120 deg and the Z 180 deg about its
    centre of mass passes; each turned 60 or 90 deg alone fails."""
    objects = [{"shape": "triangle"}, {"shape": "Z"}]
    world = _world(objects)
    goal = np.array([100, 420, 150, 160, 0.3, 350, 300, 1.0, 0, 0], np.float32)
    cur = _turned(_turned(goal, 0, 2 * np.pi / 3, (0.0, 0.0)), 1, np.pi, (20.0, 0.0))
    assert world.eval_state(goal, cur)["success"]
    assert not world.eval_state(goal, _turned(goal, 0, np.pi / 3, (0.0, 0.0)))["success"]
    assert not world.eval_state(goal, _turned(goal, 1, np.pi / 2, (20.0, 0.0)))["success"]


@pytest.mark.parametrize("shape", ["T", "small_tee", "L", "circle"])
def test_a_shape_without_a_symmetry_keeps_the_check(shape):
    """T, small_tee, L and the circle: success and margin bit for bit the check's before, on
    states around the goal; a T, small_tee or L turned 90, 120 or 180 deg fails."""
    objects = [{"shape": shape}]
    world = _world(objects)
    outcomes = []
    for cur in _probes(GOAL, 1, 0):
        result, (success, margin) = world.eval_state(GOAL, cur), _raw_check(objects, GOAL, cur)
        assert result["success"] == success and result["margin"] == margin, cur
        outcomes.append(success)
    assert 0 < np.mean(outcomes) < 1  # both outcomes occur: the comparison is not vacuous
    if shape != "circle":
        for turn in (np.pi / 2, 2 * np.pi / 3, np.pi):
            assert not world.eval_state(GOAL, _turned(GOAL, 0, turn, (0.0, 0.0)))["success"]


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_a_grown_square_takes_no_square_symmetry(stage):
    """square_growing's grown square (stage_world, stages 1-3): a 90 deg turn about its origin
    fails, as its outline changed; in stages 1 and 3, whose outlines have no symmetry, success
    and margin are bit for bit the check's before."""
    objects = stage_world(GROWING, stage)["objects"]
    assert len(objects[0]["grown"]) == stage
    world = _world(objects)
    for turn in (np.pi / 2, -np.pi / 2):
        assert not world.eval_state(GOAL, _turned(GOAL, 0, turn, (0.0, 0.0)))["success"]
    if stage == 2:  # its outline turns into itself every 180 deg: not pinned here
        return
    outcomes = []
    for cur in _probes(GOAL, 1, stage):
        result, (success, margin) = world.eval_state(GOAL, cur), _raw_check(objects, GOAL, cur)
        assert result["success"] == success and result["margin"] == margin, cur
        outcomes.append(success)
    assert 0 < np.mean(outcomes) < 1  # both outcomes occur: the comparison is not vacuous


@pytest.mark.parametrize("shape", ["square", "+", "triangle", "I", "Z", "T", "small_tee", "L"])
def test_block_symmetry_reads_each_shape_off_its_outline(shape):
    """block_symmetry gives each base shape the period and centre the table above states (a Z's
    centre of mass (20, 0) px), and none to T, small_tee and L."""
    assert block_symmetry(shape) == SYMMETRY.get(shape, (2 * np.pi, (0.0, 0.0)))


@pytest.mark.parametrize("stage, period", [(0, np.pi / 2), (1, None), (2, np.pi), (3, None)])
def test_each_grown_stage_is_checked_up_to_its_outline_symmetry(stage, period):
    """square_growing's square at each stage (stage_world): the square's 90 deg, none after its
    first triangle, 180 deg about its origin after the opposite second, none after the third. Of
    the turns by 90, 120 and 180 deg, those by a multiple of the period leave the env's outline in
    place and pass, within 20 deg of them too, not past; the others, another outline, fail."""
    objects = stage_world(GROWING, stage)["objects"]
    obj, world = objects[0], _world(objects)
    goal = _footprint(obj, GOAL, 0)
    assert world._symmetry(obj) == (period or 2 * np.pi, (0.0, 0.0))
    for turn in (np.pi / 2, 2 * np.pi / 3, np.pi):
        same = period is not None and np.isclose(turn % period, 0)
        cur = _turned(GOAL, 0, turn, (0.0, 0.0))
        assert _same(goal, _footprint(obj, cur, 0)) == same, turn
        assert world.eval_state(GOAL, cur)["success"] == same, turn
        if not same:
            continue
        for share, success in ((0.975, True), (1.025, False)):  # about a turn that looks the same
            for sign in (1, -1):
                cur = _turned(GOAL, 0, turn + sign * share * TOL, (0.0, 0.0))
                assert world.eval_state(GOAL, cur)["success"] == success, (turn, share, sign)
