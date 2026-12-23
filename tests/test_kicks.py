"""An object's kick ({p, distance}; square_circle_kick's circle): the env draws a kick at the start
of each env step after one in which the agent touched the object and kicks at about p of those
draws; a kick moves the object `distance` px within its env step and stops at a wall; a reload
of any state at an env-step boundary replays identically, its kicks given the env's seed and the
state; an object without a kick is never kicked.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import copy

import hydra
import numpy as np
import pytest
from omegaconf import OmegaConf

from env.pusht.pusht_wrapper import PushTWrapper
from online.environment import ENV_DIR

OBJECTS = OmegaConf.to_container(OmegaConf.load(ENV_DIR / "square_circle_kick.yaml").setup.objects)
KICK = OBJECTS[1]["kick"]
START = np.array([100, 420, 150, 160, 0.3, 350, 300, 1.0, 0, 0], np.float32)  # apart, at rest
STEPS = 4000  # env steps of contact play
SEGMENT = 25  # env steps replayed from each reload, a held-out segment's
R = 2 * 40 / np.sqrt(np.pi)  # the circle's radius, px
WALL = 7.0  # the left wall's inner face, px


def _world(objects=OBJECTS):
    world = PushTWrapper(with_velocity=True)
    world.update_env({"objects": objects})
    return world


def _kicked(p):
    """OBJECTS with the circle's kick at probability p."""
    objects = copy.deepcopy(OBJECTS)
    objects[1]["kick"]["p"] = p
    return objects


def _kicks(t, info):
    """The kicks of env step t: (t, object, direction, speed)."""
    return [(t, i, d, v) for i, (d, v) in enumerate(info["kicks"].tolist()) if v > 0]


def _approach(world, seed, start, push, then=(0, 0)):
    """From start, prepared with seed: the agent moves by `push` (its PD target's step, env
    units) until it touches the circle, then by `then` (stands by default), 40 env steps in
    all. The circle's (x, y) after each and the kicks."""
    world.prepare(seed, start)
    touched, xy, kicks = False, [], []
    for t in range(40):
        _, _, _, info = world.step(np.array(then if touched else push, np.float32))
        touched = touched or not np.isnan(info["contacts"][0, 2, 0])  # the agent, the circle
        xy.append(np.asarray(info["state"][5:7], np.float64))
        kicks += _kicks(t, info)
    return np.stack(xy), kicks


def _replay(world, seed, start, actions):
    """The states after each action and the kicks, (env step, object, direction, speed), of the
    actions played from start, the env prepared with seed."""
    world.prepare(seed, start)
    states, kicks = [], []
    for t, action in enumerate(actions):
        _, _, _, info = world.step(action)
        states.append(info["state"])
        kicks += _kicks(t, info)
    return np.stack(states), kicks


def _play(objects, steps):
    """steps env steps of the contact collector from START, prepared with seed 0: the actions,
    the states after them, per step whether the agent touches each object and the circle's speed
    (px/s, the body's, which the state leaves out), and the kicks."""
    world = _world(objects)
    policy = hydra.utils.instantiate(OmegaConf.load(ENV_DIR.parent / "policy" / "contact.yaml"),
                                     seed=0)
    obs, _ = world.prepare(0, START)
    policy.set_task({})
    actions, states, contacts, speeds, kicks = [], [], [], [], []
    for t in range(steps):
        actions.append(policy.act(world, obs))
        obs, _, _, info = world.step(actions[-1])
        states.append(info["state"])
        contacts.append(~np.isnan(info["contacts"][0, 1:-1, 0]))  # the agent with each object
        speeds.append(float(np.linalg.norm(world.blocks[1].velocity)))
        kicks += _kicks(t, info)
    return {"actions": actions, "states": np.stack(states), "contacts": np.stack(contacts),
            "speeds": np.array(speeds), "kicks": kicks}


@pytest.fixture(scope="module")
def play():
    """STEPS env steps of contact play in square_circle_kick (START touches nothing)."""
    return _play(OBJECTS, STEPS)


def test_kicks_draw_after_every_contact_step():
    """With p = 1 every draw kicks: the circle is kicked in exactly the env steps after those in
    which the agent touches it (START touches nothing), driven distance px over 9 of its 10
    substeps, and ends each kicked step below half the kick's speed: its contacts' velocity
    outlives the step, the kick's does not."""
    play = _play(_kicked(1.0), 1000)
    after = 1 + np.flatnonzero(play["contacts"][:-1, 1])  # the steps after a contact step
    assert [t for t, i, _, _ in play["kicks"] if i == 1] == after.tolist()
    speed = KICK["distance"] * 100 / 9  # px/s: distance over 9 substeps of 1 / 100 s
    assert all(i == 1 and v == speed for _, i, _, v in play["kicks"])
    assert play["speeds"][after].max() < speed / 2, play["speeds"][after].max()
    assert len(after) >= 30, len(after)  # 80 px kicks scatter the circle: 35, the last at 314


def test_kicks_fire_at_about_p_of_the_draws(play):
    n = int(play["contacts"][:-1, 1].sum())  # draws: the steps after a contact step
    assert n >= 500, n
    frac = sum(i == 1 for _, i, _, _ in play["kicks"]) / n
    assert abs(frac - KICK["p"]) < 3 * np.sqrt(KICK["p"] * (1 - KICK["p"]) / n), (frac, n)


def test_no_kick_on_an_object_without_one(play):
    assert play["contacts"][:, 0].sum() >= 200  # the square is pushed often
    assert not [k for k in play["kicks"] if k[1] == 0]
    unkicked = [{"shape": o["shape"]} for o in OBJECTS]  # square_circle
    _, kicks = _replay(_world(unkicked), 0, START, play["actions"][:1000])
    assert not kicks


def test_kick_moves_distance_within_its_env_step():
    """The agent moves into the circle from its left, its PD target 5 px ahead per env step,
    and backs off 50 px per env step from the contact on. A kick heading away from the agent
    moves the circle `distance` px along it within the kicked env step, against the unkicked
    circle (p = 1 against p = 0, the same seeds, the same play up to the kick), and the circle
    stands from the step's end on: no kick motion outlives its env step."""
    start = np.array([150, 256, 100, 100, 0.0, 256, 256, 0, 0, 0], np.float32)
    away = 0
    for seed in range(12):
        (xy, kicks), (xy0, kicks0) = (_approach(_world(objects), seed, start, (0.05, 0),
                                                then=(-0.5, 0))
                                      for objects in (_kicked(1.0), _kicked(0.0)))
        assert kicks and not kicks0, (kicks, kicks0)
        t, _, angle, _ = kicks[0]
        if abs(angle) > np.pi / 3:  # heads toward the agent's side: the agent may block it
            continue
        away += 1
        np.testing.assert_array_equal(xy[t - 1], xy0[t - 1])
        moved = xy[t] - xy0[t]
        assert abs(np.linalg.norm(moved) - KICK["distance"]) < 0.5, (seed, moved)
        assert abs(np.arctan2(moved[1], moved[0]) - angle) < 0.03, (seed, moved, angle)
        assert len(kicks) == 1 and np.abs(xy[t:] - xy[t]).max() < 1e-6, (seed, kicks, xy[t:])
    assert away >= 3, away


def test_kick_into_a_wall_stops_at_it():
    """The circle 10 px from the left wall, the agent 5 px to its right moves into it and stands
    from the contact on; p = 1. A kick heading into the wall (within 30 degrees) stops at it: the
    solver resolves the circle's contacts every substep, so it sinks less than one substep's
    move (distance / 9 = 8.9 px) past the inner face."""
    cx = WALL + R + 10
    start = np.array([cx + R + 15 + 5, 256, 400, 400, 0.0, cx, 256, 0, 0, 0], np.float32)
    into = 0
    for seed in range(30):
        xy, kicks = _approach(_world(_kicked(1.0)), seed, start, (-0.05, 0))
        if not kicks or abs(abs(kicks[0][2]) - np.pi) > np.pi / 6:
            continue
        into += 1
        assert R - (xy[:, 0] - WALL).min() < KICK["distance"] / 9, (seed, xy[:, 0].min())
    assert into >= 3, into


def test_kicks_replay_given_the_seed_and_start(play):
    actions = play["actions"][:600]
    world = _world()
    states, kicks = _replay(world, 0, START, actions)
    assert kicks, "no kick to replay"
    np.testing.assert_array_equal(states, play["states"][:600])
    assert kicks == [k for k in play["kicks"] if k[0] < 600]
    _, rolled = world.rollout(0, START, np.stack(actions))  # as the eval's replay
    np.testing.assert_array_equal(rolled[1:], states)
    _, other_seed = _replay(world, 1, START, actions)
    assert [k[2] for k in other_seed] != [k[2] for k in kicks]
    moved = START.copy()
    moved[0] += 0.01  # the agent 0.01 px over: the same play, other draws
    _, other_start = _replay(world, 0, moved, play["actions"][:2000])  # its first kicks
    assert other_start, "no kick to compare"
    assert not set(k[2] for k in other_start) & set(k[2] for k in kicks)


def test_reloads_at_env_step_boundaries_replay_identically(play):
    """The play's state at the end of each kicked env step and of every 8th touching the circle,
    reloaded with seed 0, replays the play's next SEGMENT actions to the same states and kicks
    in a fresh env and in one env reloaded at each in turn, whatever it ran before."""
    kicked = [t for t, i, _, _ in play["kicks"] if i == 1]
    touching = np.flatnonzero(play["contacts"][:, 1])[::8].tolist()
    ends = sorted({t for t in kicked + touching if t + SEGMENT < STEPS})
    reused, replayed = _world(), 0
    for t in ends:
        state, actions = play["states"][t], play["actions"][t + 1: t + 1 + SEGMENT]
        fresh_states, fresh_kicks = _replay(_world(), 0, state, actions)
        states, kicks = _replay(reused, 0, state, actions)
        np.testing.assert_array_equal(states, fresh_states)
        assert kicks == fresh_kicks, t
        replayed += bool(kicks)
    assert len(kicked) >= 50 and len(ends) >= 150 and replayed >= 50, (
        len(kicked), len(ends), replayed)
