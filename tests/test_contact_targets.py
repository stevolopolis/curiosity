"""Contact play ignores targets: in a never-reset world that did not change, a new target
(task["jumped"] False) keeps the current push, so the play is the same with or without target
changes. A jump (task["jumped"] True: the env restarts, or a curriculum change lands in place)
drops the push, as does a task without the key, which collect.py's episodes pass.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import hydra
import numpy as np
import pytest
from omegaconf import OmegaConf

from env.pusht.pusht_wrapper import PushTWrapper
from online.environment import ENV_DIR

START = np.array([100, 420, 256, 256, 0.3, 0, 0], np.float32)  # the agent apart from the square
STEPS = 600  # env steps of contact play
TARGET = 100  # env steps per target: 20 chunks of 5, train.yaml's chunks_per_target


def _play(task):
    """STEPS env steps of contact play on the square from START, with set_task(task) every
    TARGET env steps after the first (task None: never): the actions."""
    world = PushTWrapper(with_velocity=True)
    world.update_env({"objects": [{"shape": "square"}]})
    policy = hydra.utils.instantiate(OmegaConf.load(ENV_DIR.parent / "policy" / "contact.yaml"),
                                     seed=0)
    obs, _ = world.prepare(0, START)
    policy.set_task({"obs_g": None, "jumped": True})  # the first target, as online_train.py's
    actions = []
    for t in range(STEPS):
        if task is not None and t > 0 and t % TARGET == 0:
            policy.set_task(task)
        actions.append(policy.act(world, obs))
        obs, _, _, _ = world.step(actions[-1])
    return np.stack(actions)


def test_a_target_change_leaves_contact_play_unchanged():
    assert np.array_equal(_play({"obs_g": None, "jumped": False}), _play(None))


@pytest.mark.parametrize("task", [{"obs_g": None, "jumped": True}, {}])
def test_a_jump_drops_the_push(task):  # the negative control: a dropped push changes the play
    assert not np.array_equal(_play(task), _play(None))
