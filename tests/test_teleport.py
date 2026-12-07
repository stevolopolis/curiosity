"""A world's teleport (setup.teleport, {marker, to}): at an env step's start, a block whose
footprint overlaps the marker's square (the agent's diameter a side) lands at `to`, and the
agent moves by the same vector, both at rest, the block's angle kept; the step's relative action
then acts from there. It acts alike in env.step, the oracle's simulation (sim_step, in copies
built from the world) and the env copies (_snapshot, _restore); the frame shows the marker.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import numpy as np
import pytest
from omegaconf import OmegaConf

from env.pusht.pusht_env import MARKER_COLOR
from env.pusht.pusht_wrapper import PushTWrapper
from online.env_copies import EnvCopies
from online.environment import AGENT_RADIUS, stage_world
from planning.oracle_hanqi import _init_sim, simulate

TELEPORT = {"marker": [429, 423], "to": [150, 160]}  # a marker by a corner, a spot across
CFG = OmegaConf.create({"setup": {"objects": [{"shape": "square"}], "teleport": TELEPORT},
                        "curriculum": []})  # the world as an environment yaml states it
MARKER, TO = (np.array(TELEPORT[k], np.float64) for k in ("marker", "to"))
D = (MARKER - 256) / np.linalg.norm(MARKER - 256)  # from the centre toward the marker
HALF = 40.0  # the square's half side, px
SPEC = ("pushobj", [], {"with_velocity": True})  # the env as gym.make builds the stream's
STEPS = 20


def _state(block, agent, velocity=(0, 0), angle=0.0):
    return np.array([*agent, *block, angle, *velocity], np.float32)


ON = _state(MARKER - 60 * D, MARKER - 140 * D, (30, -20), 0.4)  # the marker's corner inside it
NEAR = _state(MARKER - 90 * D, MARKER - 168 * D)  # 8 px off the marker, the agent behind it
PUSH = (0.3 * D).astype(np.float32)  # the agent's PD target 30 px on toward the marker


def _world(teleport=TELEPORT):
    world = PushTWrapper(with_velocity=True)
    world.update_env({"objects": [{"shape": "square"}], "teleport": teleport})
    return world


def _bodies(env):
    """Each body's pose and velocities, float64: the agent's, then the block's."""
    return np.array([[*b.position, b.angle, *b.velocity, b.angular_velocity]
                     for b in (env.agent, env.block)])


def _play(env, start, actions):
    """The states from start (prepared with seed 0) and after each action by env.step."""
    env.prepare(0, start)
    return np.stack([env._get_obs()] + [env.step(a)[3]["state"] for a in actions])


def _teleports(states):
    """The env steps (from 1) in which the block moved more than 100 px."""
    return (np.flatnonzero(np.linalg.norm(np.diff(states[:, 2:4], axis=0), axis=1) > 100) + 1)


def test_a_block_on_the_marker_lands_at_to_with_the_agent_at_rest():
    """At a step's start (_clear_contacts, which env.step and sim_step call first) the block
    lands at `to`, the agent moves by the same vector, both at rest, the angle kept; the step
    from there is the step from the moved state in a world without the teleport."""
    env = _world()
    env.prepare(0, ON)
    env.block.velocity, env.block.angular_velocity = (12, -7), 0.8  # moving and turning
    before = _bodies(env)
    env._clear_contacts()
    after = _bodies(env)
    assert np.array_equal(after[1, :2], TO)
    assert np.allclose(after[0, :2] - before[0, :2], TO - before[1, :2], rtol=0, atol=1e-9)
    assert after[1, 2] == before[1, 2] != 0  # the angle
    assert before[0, 3:5].all() and before[1, 3:].all()  # both were moving, the block turning
    assert not after[:, 3:].any()  # at rest
    moved = _state(after[1, :2], after[0, :2], angle=after[1, 2])
    env.prepare(0, ON)
    want = _play(_world(None), moved, [PUSH] * 5)
    got = np.stack([env.step(PUSH)[3]["state"] for _ in range(5)])
    np.testing.assert_allclose(got, want[1:], rtol=0, atol=1e-4)
    assert np.linalg.norm(got[-1, :2] - moved[:2]) > 30  # the push acted from the moved agent


@pytest.mark.parametrize("gap, lands", [(1.0, False), (-1.0, True)])
def test_the_trigger_is_the_footprint_on_the_marker(gap, lands):
    """An axis-aligned block 1 px clear of the marker's square (AGENT_RADIUS px about the marker)
    stays; 1 px onto it, it lands at `to`."""
    block = MARKER - [AGENT_RADIUS + gap + HALF, 0]
    env = _world()
    env.prepare(0, _state(block, block - [100, 0]))
    env._clear_contacts()
    assert np.array_equal(np.array(env.block.position), TO if lands else block)


def test_no_teleport_without_one():
    env = _world(None)
    env.prepare(0, ON)
    before = _bodies(env)
    env._clear_contacts()
    assert np.array_equal(_bodies(env), before)


def test_the_oracles_simulation_teleports_as_the_env_steps():
    """planning/oracle_hanqi.py's simulate (an env copy built from stage_world's world by
    update_env, stepped by sim_step) gives env.step's states, a teleport included."""
    _init_sim(*SPEC)
    plans = np.stack([[PUSH] * STEPS, [PUSH * 0.6] * STEPS, [PUSH * -1] * STEPS])
    sims = simulate((stage_world(CFG, 0), 0, NEAR, np.zeros((0, 2), np.float32), plans, 1, None))
    for plan, sim in zip(plans, sims):
        real = _play(_world(), NEAR, plan)
        assert np.array_equal(sim, real)
    assert [len(_teleports(s)) for s in sims] == [1, 1, 0]  # the pushes onto the marker


def test_env_copies_teleport_as_the_env_does():
    """online/env_copies.py's copies (gym.make's env, which has no teleport, made the env as it
    stands by _snapshot and _restore) run plans as env.step does, a teleport included."""
    plans = np.stack([[PUSH] * STEPS, [PUSH * -1] * STEPS])
    env = _world()
    env.prepare(0, NEAR)
    copies = EnvCopies(SPEC, workers=1)
    try:
        (_, frames, proprio), = copies.run(env, plans, 1, clip=False)
    finally:
        copies.close()
    for plan, frame, got in zip(plans, frames, proprio):
        real = _play(_world(), NEAR, plan)
        assert np.array_equal(got, real[1:, [0, 1, 5, 6]])  # the agent's xy and velocity
    assert len(_teleports(_play(_world(), NEAR, plans[0]))) == 1


def test_the_frame_shows_the_marker():
    """The marker's centre pixel is MARKER_COLOR, the floor's white without a teleport; past its
    edge, white in both."""
    state = _state([256, 256], [150, 150])
    frames = [_world(t).prepare(0, state)[0]["visual"] for t in (TELEPORT, None)]
    scale = frames[0].shape[0] / 512
    for xy, want in ((MARKER, (MARKER_COLOR, (255, 255, 255))),
                     (MARKER + [24, 0], ((255, 255, 255), (255, 255, 255)))):
        x, y = np.round(xy * scale).astype(int)
        assert [tuple(f[y, x]) for f in frames] == list(want)
