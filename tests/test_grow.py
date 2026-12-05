"""The grow change's geometry: stage_world's triangles and PushTEnv's growth in place.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import numpy as np
import pymunk
import pytest
from omegaconf import OmegaConf
from shapely.affinity import rotate, translate
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from env.pusht.pusht_wrapper import PushTWrapper
from online.environment import AGENT_RADIUS, ENV_DIR, clear_change, stage_world
from online.policies import ARENA, WALLS

SQUARE_GROWING = OmegaConf.load(ENV_DIR / "square_growing.yaml")
SIDE = 80.0  # px: the square's side at the env's scale 40


def _grown(seeds):
    """The square grown once per seed."""
    cfg = OmegaConf.create({
        "setup": {"objects": [{"shape": "square"}]},
        "curriculum": [{"at": 0.5, "change": "grow", "object": 0, "seed": s} for s in seeds],
    })
    return stage_world(cfg, len(seeds))["objects"][0]


SEQUENCES = [_grown([k, 1000 + k, 2000 + k, 3000 + k, 4000 + k, 5000 + k]) for k in range(50)]


def test_new_edges_equal_the_old():
    for square in SEQUENCES:
        for a, apex, b in np.array(square["grown"]):
            sides = [np.linalg.norm(apex - a), np.linalg.norm(b - apex), np.linalg.norm(b - a)]
            assert np.allclose(sides, SIDE), sides


def test_no_self_overlap():
    """Each triangle meets the object grown so far in its edge alone; six growths per sequence,
    so some draws must skip an edge."""
    for square in SEQUENCES:
        body = Polygon([(-40, -40), (40, -40), (40, 40), (-40, 40)])
        for triangle in square["grown"]:
            triangle = Polygon(triangle)
            assert triangle.intersection(body).area < 1e-6
            assert triangle.intersection(body).length == pytest.approx(SIDE)
            body = unary_union([body, triangle])
            assert body.geom_type == "Polygon" and body.is_valid


def _grown_square(stage):
    """square_growing's object at the stage."""
    return stage_world(SQUARE_GROWING, stage)["objects"][0]


def _env(square, state=(60, 60, 256, 256, 0.7, 0, 0)):
    env = PushTWrapper(with_velocity=True)
    env.update_env({"objects": [square]})
    env.prepare(0, np.array(state, np.float32))
    return env


def test_mass_and_cog_updated():
    """The grown block's mass is the square's density times its area, its centre of gravity the
    union's centroid, its moment the parts' about that centroid."""
    square = _grown_square(3)
    block = _env(square).block
    parts = [Polygon([(-40, -40), (40, -40), (40, 40), (-40, 40)])]
    parts += [Polygon(t) for t in square["grown"]]
    area = sum(p.area for p in parts)
    assert block.mass == pytest.approx(area / SIDE**2)
    cog = unary_union(parts).centroid
    assert tuple(block.center_of_gravity) == pytest.approx((cog.x, cog.y))
    moment = sum(pymunk.moment_for_poly(p.area / SIDE**2, p.exterior.coords[:-1], (-cog.x, -cog.y))
                 for p in parts)
    assert block.moment == pytest.approx(moment)


def test_old_part_stays():
    """Growing in place keeps the pose and every old vertex where they are, through a physics
    step (the agent far off, nothing touching)."""
    square = _grown_square(3)
    env = _env(_grown_square(1))
    pose, old = env._get_obs()[2:5], list(env.block.shapes)  # the square and its first triangle
    before = [tuple(env.block.local_to_world(v)) for s in old for v in s.get_vertices()]
    for triangle in square["grown"][1:]:
        env.grow(0, triangle)
    env.space.step(1 / env.sim_hz)
    after = [tuple(env.block.local_to_world(v)) for s in old for v in s.get_vertices()]
    assert np.allclose(after, before, rtol=0, atol=1e-9)
    assert np.allclose(env._get_obs()[2:5], pose, rtol=0, atol=1e-4)
    assert env.objects[0]["grown"] == square["grown"]  # kept: a reset rebuilds the same block
    assert _env(square).block.mass == env.block.mass


def test_same_seed_same_sequence():
    """square_growing's growths: left, right, then top (y down), at every call."""
    assert _grown_square(3) == _grown_square(3)
    apexes = [t[1] for t in _grown_square(3)["grown"]]
    h = 40 + SIDE * np.sqrt(3) / 2
    assert np.allclose(apexes, [(-h, 0), (h, 0), (0, -h)])


@pytest.mark.parametrize("agent, push, part", [((116, 256), (0.3, 0), 1),  # the left triangle
                                               ((396, 256), (-0.3, 0), 2),  # the right one
                                               ((256, 116), (0, 0.3), 3),  # the top one (y down)
                                               ((256, 326), (0, -0.3), 0)])  # the square's base
def test_contact_lies_on_the_part(agent, push, part):
    """The agent pushing on a part of the stage-3 block, posed at (256, 256, 0), touches the block
    on that part alone: by PushTEnv's step info, the contact's location lies on the part's
    outline and off the others'."""
    square = _grown_square(3)
    env = _env(square, (*agent, 256, 256, 0, 0, 0))
    parts = [box(-SIDE / 2, -SIDE / 2, SIDE / 2, SIDE / 2)] + [Polygon(t) for t in square["grown"]]
    pose = np.array([256, 256, 0.0])
    for t in range(6):
        info = env.step(np.array(push))[3]
        xy, last, pose = info["contacts"][0, 1], pose, info["state"][2:5]  # agent and block
        if t == 0:
            assert np.isnan(xy).all()
            continue
        x, y = (last[:2] + pose[:2]) / 2  # the block moves in the step: its mean pose
        angle = np.unwrap([last[2], pose[2]]).mean()  # the state's angle wraps at 2 pi
        posed = [translate(rotate(p, angle, (0, 0), use_radians=True), x, y) for p in parts]
        gaps = [p.exterior.distance(Point(xy)) for p in posed]
        assert gaps[part] < 1 and min(g for k, g in enumerate(gaps) if k != part) > 1, gaps


def test_steps_into_contact_stack():
    """step_multiple (rollouts, MPC) stacks the infos of steps with and without contact: the agent
    runs into the stage-1 block's triangle."""
    env = _env(_grown_square(1), (100, 256, 256, 256, 0, 0, 0))
    contacts = env.step_multiple(np.array([[0.3, 0]] * 10))[3]["contacts"]
    assert contacts.shape == (10, 3, 3, 2)
    assert np.isnan(contacts[0, 0, 1]).all() and not np.isnan(contacts[-1, 0, 1]).any()


@pytest.mark.parametrize("pose, agent, shift, moved", [
    ((440, 256), (100, 100), (WALLS[1] - 440 - 40 - SIDE * np.sqrt(3) / 2, 0), False),  # a wall
    ((256, 256), (326, 256), None, True),  # the agent inside the new triangle
    ((256, 256), (256, 308), None, False),  # the agent 3 px into the square: contact, left
])
def test_growth_clears_wall_and_agent(pose, agent, shift, moved):
    """The right triangle grows on the stage-1 block: clear_change shifts the block back by the
    apex's depth past the wall, and moves an agent more than contact into the block out of it,
    into the arena."""
    square = _grown_square(2)
    env = _env(_grown_square(1), (*agent, *pose, 0, 0, 0))
    env.grow(0, square["grown"][1])
    got_shift, got_agent = clear_change(env, SQUARE_GROWING.curriculum[1])
    assert (got_shift is None) == (shift is None)
    if shift is not None:
        assert np.allclose(got_shift, shift)
    assert (got_agent is not None) == moved
    if moved:
        block = unary_union([Polygon([env.block.local_to_world(v) for v in s.get_vertices()])
                             for s in env.block.shapes])
        assert block.distance(Point(got_agent)) >= AGENT_RADIUS
        assert np.all((got_agent >= ARENA[0]) & (got_agent <= ARENA[1]))
