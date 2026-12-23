"""A world of several objects (an environment's setup.objects): the env's state layout, its
success check, a circle's footprint, its contacts and the never-reset loop's put-back, each per
object.

usage (repo root, ts env, CPU): python -m pytest tests
"""

from collections import defaultdict

import numpy as np
from shapely.geometry import Point

from env.pusht.pusht_env import PushTEnv, pymunk_to_shapely
from env.pusht.pusht_wrapper import PushTWrapper
from online.environment import escape_shift, put_back

OBJECTS = [{"shape": "square"}, {"shape": "circle"}]
STATE = np.array([100, 420, 150, 160, 0.3, 350, 300, 1.0, 0, 0], np.float32)  # apart, at rest


def _world(state=STATE):
    world = PushTWrapper(with_velocity=True)
    world.update_env({"objects": OBJECTS})
    world.prepare(0, state)
    return world


def test_state_round_trips_through_the_env():
    state = STATE.copy()
    state[-2:] = (30, -20)  # the agent's velocity: one physics step moves it by v / sim_hz
    world = _world(state)
    obs = world._get_obs()
    assert obs.shape == (10,)
    np.testing.assert_array_equal(obs[2:], state[2:])  # each object's pose, the velocity
    np.testing.assert_allclose(obs[:2], state[:2] + state[-2:] / world.sim_hz, atol=1e-4)
    world._set_state(obs)
    np.testing.assert_array_equal(world._get_obs()[2:8], obs[2:8])


def test_success_needs_every_object_at_its_goal_and_ignores_the_circle_angle():
    world = _world()
    goal = STATE.copy()
    near = goal.copy()
    near[[0, 2, 5]] += 10  # the agent and both objects 10 px off: within 20 px
    assert world.eval_state(goal, near)["success"]
    for i, what in ((2, "the square's x"), (5, "the circle's x")):
        off = goal.copy()
        off[i] += 25
        assert not world.eval_state(goal, off)["success"], what
    turned = goal.copy()
    turned[7] += np.pi / 2  # the circle's angle
    assert world.eval_state(goal, turned)["success"]
    turned[4] += np.pi / 4  # the square's angle
    assert not world.eval_state(goal, turned)["success"]


def test_circle_footprint_is_the_disc():
    world = _world()
    circle = world.blocks[1]
    r = next(iter(circle.shapes)).radius
    assert abs(np.pi * r**2 - 80**2) < 1e-6  # the square's area: side 80 px
    footprint = pymunk_to_shapely(circle, circle.shapes)
    x, y = STATE[5:7]
    np.testing.assert_allclose(footprint.bounds, (x - r, y - r, x + r, y + r), atol=1e-6)
    sag = r * (1 - np.cos(np.pi / 64))  # a 64-gon's edge midpoints sit this far inside
    assert abs(footprint.boundary.distance(Point(x, y)) - r) <= sag + 1e-9
    assert 0 < np.pi * r**2 - footprint.area < 0.002 * np.pi * r**2


def test_put_back_moves_each_escaped_object_alone():
    state = STATE.copy()
    state[5] = 530.0  # the circle's centre past the right wall's outer face
    world = _world(state)
    square = tuple(world.blocks[0].position)
    shifts = put_back(world)
    assert [i for i, _ in shifts] == [1]
    assert escape_shift(world.blocks[1]) is None
    assert tuple(world.blocks[0].position) == square
    state[2] = -20.0  # the square's too, past the left wall
    world = _world(state)
    assert [i for i, _ in put_back(world)] == [0, 1]
    assert all(escape_shift(block) is None for block in world.blocks)


def test_put_back_moves_an_object_it_lands_in_by_the_same_shift():
    state = STATE.copy()
    state[2:8] = (440, 300, 0, 530, 300, 0)  # the square at the right wall, the circle past it
    world = _world(state)
    shifts = put_back(world)
    assert [i for i, _ in shifts] == [1, 0]
    np.testing.assert_array_equal(shifts[0][1], shifts[1][1])
    a, b = (pymunk_to_shapely(block, block.shapes) for block in world.blocks)
    assert a.intersection(b).area == 0  # as before the put-back
    assert all(escape_shift(block) is None for block in world.blocks)


def test_contacts_are_the_collision_callbacks_points(monkeypatch):
    """Per env step, info's contacts holds, for each pair of entities (the agent, the objects, the
    walls) pymunk's post-solve callback saw in the step's substeps, the mean midpoint of the
    callback's contact points, both ways round, and NaN for every other pair: the agent pushes
    the square into the circle and both into the right wall."""
    calls, real = [], PushTEnv._handle_collision

    def handle(self, arbiter, space, data):
        mids = [(p.point_a + p.point_b) / 2 for p in arbiter.contact_point_set.points]
        calls.append(([s.body for s in arbiter.shapes], mids))
        real(self, arbiter, space, data)

    monkeypatch.setattr(PushTEnv, "_handle_collision", handle)
    world = _world(np.array([60, 256, 140, 256, 0, 300, 256, 0, 0, 0], np.float32))
    entity = {world.agent: 0, world.blocks[0]: 1, world.blocks[1]: 2, world.space.static_body: 3}
    seen = set()
    for _ in range(80):
        calls.clear()
        contacts = world.step(np.array([0.3, 0.0]))[3]["contacts"]
        points = defaultdict(list)
        for bodies, mids in calls:
            i, j = (entity[b] for b in bodies)
            points[i, j] += mids
            points[j, i] += mids
        expected = np.full((4, 4, 2), np.nan)
        for (i, j), mids in points.items():
            if mids:
                expected[i, j] = np.mean(mids, axis=0)
                seen.add((min(i, j), max(i, j)))
        np.testing.assert_allclose(contacts, expected, atol=1e-4)  # NaN where NaN
    assert seen == {(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)}  # all but the agent and the walls
