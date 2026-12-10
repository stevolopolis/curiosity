"""The explorers learn from the contact warm-up as from their own rollouts. At the first chunk
start after N warm-up chunks, where planning begins: novelty_kth's memory holds the warm-up's N
chunk-start frames, then the current one; prederror's replay holds the warm-up's N transitions,
their frames and the model actions the loop makes of the env actions played (model_segment).
The world model is test_prederror_stats' tiny VWorldModel on the CPU.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import numpy as np
import torch

from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD
from online.explorers.curiosity import PredErrorPolicy
from online.explorers.novelty import NoveltyPolicy
from preprocessor import Preprocessor
from tests.test_prederror_stats import FRAMESKIP, _obs, _wm

N = 4  # warm-up chunks


class _Contact:
    """Contact play's stand-in: env actions from its own RNG, no env read."""

    def __init__(self):
        self.rng = np.random.default_rng(0)

    def act(self, env, obs):
        return self.rng.uniform(-0.3, 0.3, 2).astype(np.float32)


def _preprocessor():
    return Preprocessor(ACTION_MEAN, ACTION_STD, None, None, PROPRIO_MEAN, PROPRIO_STD,
                        lambda x: x)


def _warm_up(cls, **kwargs):
    """cls through N warm-up chunks and the next chunk's first env step, each env action moving
    the agent 100 px per unit: the policy, the warm-up's chunk-start frames, (N, h, w, 3), and
    its env actions, (N, FRAMESKIP, 2)."""
    torch.manual_seed(0)  # the world model's init and CEM's draws
    policy = cls(
        wm=_wm(), preprocessor=_preprocessor(), frameskip=FRAMESKIP, action_dim=2 * FRAMESKIP,
        seed=0, plan_cfg="adajepa_plan_cem_pushobj.yaml", warmup=N,
        contact={"_target_": "types.SimpleNamespace"}, **kwargs,
    )
    policy.contact = _Contact()
    pos, frames, actions = np.array([256.0, 256.0]), [], []
    for step in range(N * FRAMESKIP + 1):
        obs = _obs(pos)
        frames.append(obs["visual"])
        actions.append(policy.act(None, obs))  # no arena clip nor cap: no env read
        pos = np.clip(pos + 100 * actions[-1], 0, 511)
    starts = np.stack(frames[: N * FRAMESKIP : FRAMESKIP])
    return policy, starts, np.stack(actions[: N * FRAMESKIP]).reshape(N, FRAMESKIP, 2)


def test_the_warm_up_fills_novelty_memory():
    policy, starts, _ = _warm_up(NoveltyPolicy, k=10)
    assert len(policy._memory.frames) == N + 1  # holds the warm-up's chunk starts, then the current one
    assert torch.equal(policy._memory.frames[:N], torch.as_tensor(starts))


def test_the_warm_up_fills_prederror_replay():
    policy, starts, actions = _warm_up(PredErrorPolicy, hidden=16, replay_size=2000,
                                       train_steps=1, batch_size=256, lr=1e-3)
    assert policy._replay_len() == N  # holds a transition per warm-up chunk
    assert torch.equal(policy._store["visual"][:N], torch.as_tensor(starts))
    executed = policy._store["action"][policy._end - 1]  # takes each transition's action
    expected = _preprocessor().normalize_actions(torch.as_tensor(actions)).flatten(1)
    assert torch.allclose(executed, expected, atol=1e-6)
