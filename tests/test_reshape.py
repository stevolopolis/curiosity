"""The reshape change: the triangle of the circle's area, PushTEnv.reshape in place, its footprint,
its angle in the success check, and clear_change after it.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import numpy as np
import pytest
from omegaconf import OmegaConf
from shapely.geometry import Point, Polygon

from env.pusht.pusht_env import pymunk_to_shapely
from env.pusht.pusht_wrapper import PushTWrapper
from online.environment import AGENT_RADIUS, ENV_DIR, clear_change, stage, stage_world
from online.policies import ARENA, WALLS
from online.stream import stream_targets

TRIANGLE_ENV = OmegaConf.load(ENV_DIR / "square_circle_triangle.yaml")
RESHAPE = TRIANGLE_ENV.curriculum[0]
AREA = 80.0**2  # px^2: the square's, side 80 px at the env's scale 40
SIDE = np.sqrt(4 * AREA / np.sqrt(3))  # 121.6 px
STATE = np.array([100, 420, 150, 160, 0.3, 350, 300, 1.0, 0, 0], np.float32)  # apart, at rest


def _world(s, state=STATE):
    world = PushTWrapper(with_velocity=True)
    world.update_env(stage_world(TRIANGLE_ENV, s))
    world.prepare(0, np.asarray(state, np.float32))
    return world


def test_triangle_has_the_circle_area():
    circle, triangle = (next(iter(_world(s).blocks[1].shapes)) for s in (0, 1))
    assert circle.area == pytest.approx(AREA) and triangle.area == pytest.approx(AREA)
    verts = np.array(triangle.get_vertices())
    assert np.allclose(np.linalg.norm(verts - np.roll(verts, 1, 0), axis=1), SIDE)


def test_reshape_lands_at_its_step_and_keeps_the_pose():
    """The circle becomes the triangle at ceil(0.5 steps), where a target starts; in place, the
    body keeps its position and velocity, at angle 0, and its mass and moment are the rebuilt
    stage-1 world's, even from a mass of 2 (a grown object's)."""
    goals = {"stages": [{"train": list(range(200))}, {"train": list(range(200))}]}
    starts = [(s, n) for s, _, _, n in stream_targets(goals, TRIANGLE_ENV.curriculum, 210, 20, 0)]
    assert starts[:6] == [(0, 20)] * 5 + [(0, 5)] and starts[6] == (1, 15)  # 105 = ceil(0.5 210)
    assert stage(TRIANGLE_ENV.curriculum, 104, 210) == 0 < stage(TRIANGLE_ENV.curriculum, 105, 210)
    world = _world(0)
    world.blocks[1].velocity, world.blocks[1].mass = (30.0, -20.0), 2.0
    pose, square = world._get_obs()[5:7], world._get_obs()[2:5]
    world.reshape(1, "triangle")
    block = world.blocks[1]
    assert np.array_equal(world._get_obs()[5:8], [*pose, 0]) and block.angle == 0
    assert np.array_equal(world._get_obs()[2:5], square)
    rebuilt = _world(1).blocks[1]
    assert tuple(block.velocity) == (30.0, -20.0)
    assert (block.mass, block.moment) == (rebuilt.mass, rebuilt.moment)
    assert block.mass == 1 and block.moment == pytest.approx(SIDE**2 / 12)  # m s^2 / 12
    assert world.objects[1] == {"shape": "triangle"} and len(world.space.bodies) == 3
    world.reset()  # kept: a reset rebuilds the triangle
    assert next(iter(world.blocks[1].shapes)).area == pytest.approx(AREA)


def test_triangle_footprint_follows_the_pose():
    """The footprint (pymunk_to_shapely, the standard's checks and contact play) is the triangle
    centred on the state's xy, a vertex toward -y rotated by the state's angle."""
    world = _world(1)
    x, y, angle = STATE[5:8]
    footprint = pymunk_to_shapely(world.blocks[1], world.blocks[1].shapes).geoms[0]
    assert footprint.area == pytest.approx(AREA)
    assert (footprint.centroid.x, footprint.centroid.y) == pytest.approx((x, y))
    r = SIDE / np.sqrt(3)  # the circumradius
    turn = angle + np.arange(3) * 2 * np.pi / 3 - np.pi / 2  # vertex directions
    want = Polygon(np.stack([x + r * np.cos(turn), y + r * np.sin(turn)], 1))
    assert footprint.symmetric_difference(want).area < 1e-6


def test_success_checks_the_triangle_angle():
    """A 30 degree turn of object 1 fails the goal once it is a triangle (10 degrees pass), and
    not while it is the circle."""
    goal = STATE.copy()
    turned, near = goal.copy(), goal.copy()
    turned[7] += np.pi / 6
    near[7] += np.pi / 18
    assert _world(0).eval_state(goal, turned)["success"]
    assert not _world(1).eval_state(goal, turned)["success"]
    assert _world(1).eval_state(goal, near)["success"]


@pytest.mark.parametrize("triangle, square, agent, shift, moved", [
    ((455, 300), (150, 160), (100, 100), (WALLS[1] - 455 - SIDE / 2, 0), False),  # past a wall
    ((300, 300), (300, 390), (100, 100), None, False),  # the square under the circle, clear
    ((300, 300), (300, 210), (100, 100), (0, 250 - 300 + SIDE / np.sqrt(3) + 1), False),  # apex in
    ((300, 300), (150, 160), (300, 241), None, True),  # the agent inside the triangle
    ((300, 300), (300, 180), (300, 240), None, True),  # ... its nearest way out in the square
])
def test_reshape_clears_walls_square_and_agent(triangle, square, agent, shift, moved):
    """After the reshape, clear_change shifts the triangle inside the walls and off the square
    (1 px clear, when it sinks more than 5 px in), and moves the agent out, clear of both."""
    world = _world(0, (*agent, *square, 0, *triangle, 0, 0, 0))
    world.reshape(1, "triangle")
    got_shift, got_agent = clear_change(world, RESHAPE)
    assert (got_shift is None) == (shift is None)
    if shift is not None:
        assert np.allclose(got_shift, shift, atol=1e-6)
        world.blocks[1].position += tuple(got_shift)
    blocks = [pymunk_to_shapely(b, b.shapes).geoms[0] for b in world.blocks]
    x0, y0, x1, y1 = blocks[1].bounds
    assert WALLS[0] - 1e-6 <= min(x0, y0) and max(x1, y1) <= WALLS[1] + 1e-6
    assert blocks[0].distance(blocks[1]) >= 1 - 1e-6
    assert (got_agent is not None) == moved
    if moved:
        assert min(b.distance(Point(got_agent)) for b in blocks) >= AGENT_RADIUS
        assert np.all((got_agent >= ARENA[0]) & (got_agent <= ARENA[1]))
