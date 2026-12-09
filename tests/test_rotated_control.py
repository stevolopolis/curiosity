"""A world's rotated control (setup.rotated_control, {x, amplitude}): while the agent's x exceeds
x at an env step's start, the step's relative action turns by amplitude x sin(4 phi), phi the
block's angle, so the turn repeats every 90 deg, and the turned PD target is clipped into ARENA;
left of x the action is the agent's own. It acts alike in env.step, the oracle's simulation
(sim_step, in copies built from the world) and the env copies (_snapshot, _restore). A world
without the rule keeps the PD target of the code before it, the oracle's sim_step included.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import numpy as np
import pytest
from omegaconf import OmegaConf

from env.pusht.pusht_env import ARENA
from env.pusht.pusht_wrapper import PushTWrapper
from online.env_copies import EnvCopies
from online.environment import ENV_DIR, stage_world
from planning.oracle_hanqi import _init_sim, simulate

CFG = OmegaConf.load(ENV_DIR / "square_rotated_control.yaml")
RULE = {"x": 255.5, "amplitude": 60}  # the yaml's
SPEC = ("pushobj", [], {"with_velocity": True})  # the env as gym.make builds the stream's
ACTIONS = np.array([[0.3, 0.0], [0.1, -0.4], [-0.25, 0.2]], np.float32)  # env units: x 100 px
STEPS = 20


def _world(rule=RULE):
    world = PushTWrapper(with_velocity=True)
    world.update_env({"objects": [{"shape": "square"}],
                      **({} if rule is None else {"rotated_control": rule})})
    return world


def _state(agent, block, angle):
    return np.array([*agent, *block, angle, 0, 0], np.float32)


def _turned(displacement, phi):
    """The displacement turned by 60 deg x sin(4 phi), counterclockwise in x, y."""
    theta = np.radians(60) * np.sin(4 * phi)
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) \
        @ displacement


def _displacement(env, start, action):
    """The PD target env.step aims the agent at from start (latest_action) less the agent's
    position at the step's start, px; and the block's angle there."""
    env.prepare(0, start)
    agent, phi = np.array(env.agent.position), env.block.angle
    env.step(action)
    return np.array(env.latest_action) - agent, phi


def _play(env, start, actions):
    """The states from start (prepared with seed 0) and after each action by env.step."""
    env.prepare(0, start)
    return np.stack([env._get_obs()] + [env.step(a)[3]["state"] for a in actions])


@pytest.mark.parametrize("agent_x", [256.0, 300.0, 420.0])
@pytest.mark.parametrize("phi", [0.3, np.pi / 8, -1.1, 2.5])
def test_right_of_x_the_action_turns_by_60_deg_sin_4phi(agent_x, phi):
    """The step's PD target less the agent's position is the action x action_scale turned by
    60 deg x sin(4 phi); its norm kept. At phi = pi / 8 the turn is the full 60 deg."""
    env = _world()
    for action in ACTIONS:
        got, at = _displacement(env, _state([agent_x, 150], [agent_x, 330], phi), action)
        want = _turned(action * env.action_scale, at)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
        assert np.isclose(np.linalg.norm(got), np.linalg.norm(action * env.action_scale))
        turn = np.degrees(np.arctan2(*got[::-1]) - np.arctan2(*action[::-1]))
        assert np.isclose((turn + 180) % 360 - 180, 60 * np.sin(4 * at), atol=1e-6)


@pytest.mark.parametrize("agent_x", [30.0, 150.0, 255.0, 255.5])
def test_left_of_x_the_action_is_the_agents_own(agent_x):
    """At or left of x the PD target is the world without the rule's, bit for bit, at a block
    angle where the right half turns the action by 60 deg."""
    for action in ACTIONS:
        start = _state([agent_x, 150], [agent_x + 120, 330], np.pi / 8)
        got, _ = _displacement(_world(), start, action)
        bare, _ = _displacement(_world(None), start, action)
        assert np.array_equal(got, bare)
        np.testing.assert_allclose(got, action * 100, rtol=0, atol=1e-4)


def test_the_turn_repeats_every_90_deg_of_the_block():
    """The target from block angles phi + k pi / 2 is one target: the square looks the same; at
    phi = 0 and pi / 4 there is no turn."""
    env = _world()
    for action in ACTIONS:
        targets = [_displacement(env, _state([350, 150], [350, 330], 0.4 + k * np.pi / 2),
                                 action)[0] for k in (-1, 0, 1, 2)]
        for target in targets[1:]:
            np.testing.assert_allclose(target, targets[0], rtol=0, atol=1e-4)
        assert np.linalg.norm(targets[0] - action * 100) > 10  # the turn acted
        for phi in (0.0, np.pi / 4):
            got, _ = _displacement(env, _state([350, 150], [350, 330], phi), action)
            np.testing.assert_allclose(got, action * 100, rtol=0, atol=1e-4)


def test_right_of_x_the_turned_target_is_clipped_into_the_arena():
    """By the right wall, right of x, a target the turn takes past ARENA is clipped into it, and a
    push there keeps the agent inside ARENA; left of x a target past ARENA stands, unclipped, as
    in a world without the rule."""
    env = _world()
    env.prepare(0, _state([470, 60], [300, 300], np.pi / 8))  # the turn: 60 deg
    agent, action = np.array(env.agent.position), np.array([0, -0.4], np.float32)
    turned = agent + _turned(action * env.action_scale, env.block.angle)  # (34.6, -20) px on
    assert turned[0] > ARENA[1] + 10
    np.testing.assert_allclose(np.asarray(env._target(action)), np.clip(turned, *ARENA),
                               rtol=0, atol=1e-9)
    states = _play(env, _state([470, 60], [300, 300], np.pi / 8), [action] * STEPS)
    assert states[:, :2].max() <= ARENA[1] + 1e-6 and states[:, :2].min() >= ARENA[0] - 1e-6
    env.prepare(0, _state([40, 200], [300, 300], np.pi / 8))
    left = np.array([-0.4, 0], np.float32)  # a target 25 px past the left bound
    assert np.array_equal(np.asarray(env._target(left)),
                          np.asarray(env.agent.position + left * env.action_scale))


START = _state([300, 230], [360, 300], 0.3)  # the agent right of x, by the turned block
PLANS = np.stack([[[0.3, 0.35]] * STEPS,  # push the block
                  [[-0.3, 0.1]] * STEPS,  # cross x leftward: the turn ends on the way
                  [[0.2, -0.2]] * STEPS], dtype=np.float32)


def test_the_oracles_simulation_turns_as_the_env_steps():
    """planning/oracle_hanqi.py's simulate (an env copy built from stage_world's world by
    update_env, stepped by sim_step) gives env.step's states, the turn included."""
    world = stage_world(CFG, 0)
    assert world == {"objects": [{"shape": "square", "grown": []}], "rotated_control": RULE}
    _init_sim(*SPEC)
    sims = simulate((world, 0, START, np.zeros((0, 2), np.float32), PLANS, 1, None))
    for plan, sim in zip(PLANS, sims):
        assert np.array_equal(sim, _play(_world(), START, plan))
        assert np.abs(sim - _play(_world(None), START, plan)).max() > 5  # the turn acted


def test_env_copies_turn_as_the_env_does():
    """online/env_copies.py's copies (gym.make's env, which has no rule, made the env as it
    stands by _snapshot and _restore) run plans as env.step does, the turn included."""
    env = _world()
    env.prepare(0, START)
    copies = EnvCopies(SPEC, workers=1)
    try:
        (_, frames, proprio), = copies.run(env, PLANS, 1, clip=False)
    finally:
        copies.close()
    for plan, got in zip(PLANS, proprio):
        real = _play(_world(), START, plan)
        assert np.array_equal(got, real[1:, [0, 1, 5, 6]])  # the agent's xy and velocity
        bare = _play(_world(None), START, plan)
        assert np.abs(got - bare[1:, [0, 1, 5, 6]]).max() > 5  # the turn acted


@pytest.mark.parametrize("name", ["square", "square_teleport"])
def test_a_world_without_the_rule_keeps_its_pd_target(name):
    """In a world without a rotated control, _target (env.step's PD target) is the old code's
    three lines bit for bit: the agent's position + action x action_scale, unclipped past ARENA;
    and the oracle's sim_step, which calls it, gives env.step's states."""
    world = stage_world(OmegaConf.load(ENV_DIR / f"{name}.yaml"), 0)
    env = PushTWrapper(with_velocity=True)
    env.update_env(world)
    rng, past = np.random.default_rng(0), 0
    for _ in range(200):
        env.prepare(0, _state(rng.uniform(*ARENA, 2), [256, 256], rng.uniform(-np.pi, np.pi)))
        action = rng.uniform(-0.6, 0.6, 2).astype(np.float32)
        old = np.array(action) * env.action_scale
        if env.relative:
            old = env.agent.position + old
        assert np.array_equal(np.asarray(env._target(action)), np.asarray(old))
        old = np.asarray(old)
        past += not ((ARENA[0] <= old) & (old <= ARENA[1])).all()
    assert past > 10  # targets past ARENA stand unclipped
    _init_sim(*SPEC)
    sims = simulate((world, 0, START, np.zeros((0, 2), np.float32), PLANS, 1, None))
    for plan, sim in zip(PLANS, sims):
        assert np.array_equal(sim, _play(env, START, plan))
