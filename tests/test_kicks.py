"""An object's kick ({p, distance}; square_circle_kick's circle): the env kicks it at about p of
the agent's contact onsets on it, the kick moves it `distance` px, its kicks replay given the
env's seed and start state, and an object without a kick is never kicked.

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
STEPS = 4000  # env steps of contact play: about 110 onsets on the circle, 55 on the square


def _world(objects=OBJECTS):
    world = PushTWrapper(with_velocity=True)
    world.update_env({"objects": objects})
    return world


def _kicks(t, info):
    """The kicks begun in env step t: (t, object, direction, speed)."""
    return [(t, i, d, v) for i, (d, v) in enumerate(info["kicks"].tolist()) if v > 0]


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


@pytest.fixture(scope="module")
def play():
    """STEPS env steps of the contact collector from START, prepared with seed 0: the actions,
    the states after them, per step whether it is a contact onset of each object (a contact
    after a step without, START touching none), and the kicks."""
    world = _world()
    policy = hydra.utils.instantiate(OmegaConf.load(ENV_DIR.parent / "policy" / "contact.yaml"),
                                     seed=0)
    obs, _ = world.prepare(0, START)
    policy.set_task({})
    actions, states, onsets, kicks, touching = [], [], [], [], np.zeros(2, bool)
    for t in range(STEPS):
        actions.append(policy.act(world, obs))
        obs, _, _, info = world.step(actions[-1])
        states.append(info["state"])
        contact = np.asarray(info["agent_contacts"]) > 0
        onsets.append(contact & ~touching)
        touching = contact
        kicks += _kicks(t, info)
    return {"actions": actions, "states": np.stack(states), "onsets": np.stack(onsets),
            "kicks": kicks}


def test_kicks_fire_at_about_p_of_contact_onsets(play):
    onsets = play["onsets"]
    for t, i, _, speed in play["kicks"]:
        assert onsets[t, i], f"a kick at env step {t}, not an onset of object {i}"
        assert speed == KICK["distance"] * 100 / 10  # px/s: over one env step, 10 x 1 / 100 s
    n = int(onsets[:, 1].sum())
    assert n >= 80, n
    frac = sum(i == 1 for _, i, _, _ in play["kicks"]) / n
    assert abs(frac - KICK["p"]) < 3 * np.sqrt(KICK["p"] * (1 - KICK["p"]) / n), (frac, n)


def test_no_kick_on_an_object_without_one(play):
    assert play["onsets"][:, 0].sum() >= 40  # the square is pushed often
    assert not [k for k in play["kicks"] if k[1] == 0]
    unkicked = [{"shape": o["shape"]} for o in OBJECTS]  # square_circle
    _, kicks = _replay(_world(unkicked), 0, START, play["actions"][:1000])
    assert not kicks


def test_kicked_circle_moves_distance():
    """The agent moves into the circle from its left, its PD target 5 px ahead per env step,
    and stops at the onset. A kick heading away from the agent moves the circle `distance` px along it: its end,
    kicked (p = 1) against unkicked (p = 0), on the same seeds."""
    start = np.array([150, 256, 100, 100, 0.0, 256, 256, 0, 0, 0], np.float32)
    always, never = copy.deepcopy(OBJECTS), copy.deepcopy(OBJECTS)
    always[1]["kick"]["p"], never[1]["kick"]["p"] = 1.0, 0.0
    away = 0
    for seed in range(12):
        ends, kicks = [], []
        for objects in (always, never):
            world = _world(objects)
            world.prepare(seed, start)
            touched, k = False, []
            for _ in range(40):
                action = np.zeros(2, np.float32) if touched else np.array([0.05, 0], np.float32)
                _, _, _, info = world.step(action)
                touched = touched or info["agent_contacts"][1] > 0
                k += _kicks(0, info)
            ends.append(np.asarray(info["state"][5:7], np.float64))
            kicks.append(k)
        assert len(kicks[0]) == 1 and not kicks[1], kicks
        angle = kicks[0][0][2]
        if abs(angle) > np.pi / 3:  # heads toward the agent's side: the agent may block it
            continue
        away += 1
        moved = ends[0] - ends[1]
        assert abs(np.linalg.norm(moved) - KICK["distance"]) < 1.0, (seed, moved)
        assert abs(np.arctan2(moved[1], moved[0]) - angle) < 0.03, (seed, moved, angle)
    assert away >= 3, away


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
    _, other_start = _replay(world, 0, moved, actions)
    assert not set(k[2] for k in other_start) & set(k[2] for k in kicks)
