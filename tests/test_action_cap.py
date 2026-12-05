"""max_action caps every env action a planning policy samples, plans or draws: each CEM sample is
capped before it is scored, so the top k refit on capped actions; the returned plan and the
warm-up's random draws are capped too, alone or before the arena clip, which then moves no sample
(the agent stands inside ARENA). The CEM rewards magnitude, the worst case for a cap. A capped
action keeps its direction; a shorter one keeps its value. An infinite cap changes no action: the
same draws give the uncapped samples and plan bit for bit.

usage (repo root, ts env, CPU): python -m pytest tests
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from datasets.pusht_dset import ACTION_MEAN, ACTION_STD
from online.explorers.base import _ChunkPolicy, arena_projection
from online.explorers.curiosity import PredErrorPolicy
from planning.cem import CEMPlanner
from preprocessor import Preprocessor

FRAMESKIP, M = 5, 50.0  # env steps per model step; the cap, px
TOL = 1e-3  # px: float32 round-off of a capped action


class _Preprocessor(Preprocessor):
    def transform_obs(self, obs):
        return obs


class _WM(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def encode_obs(self, obs):
        return {"visual": obs["visual"]}


class _MagnitudeCEM(CEMPlanner):
    """CEM that rewards each sample's summed squared normalized action, recording the samples."""

    def __init__(self, **kwargs):
        super().__init__(objective_fn=None, **kwargs)
        self.samples = []

    def _rollout_loss(self, z_obs_0, z_obs_g, action, g, step):
        self.samples.append(action.clone())
        return -(action**2).sum(dim=(-1, -2))


def _preprocessor():
    return _Preprocessor(ACTION_MEAN, ACTION_STD, None, None, None, None, None)


def _env(position=(256.0, 256.0), velocity=(0.0, 0.0)):
    agent = SimpleNamespace(position=position, velocity=velocity)
    return SimpleNamespace(agent=agent, sim_hz=100, control_hz=10, k_p=100, k_v=20,
                           action_scale=100)


def _projection(env, arena_clip, max_action):
    """The map a policy's _plan runs under at a chunk start in env."""
    return _ChunkPolicy(_preprocessor(), FRAMESKIP, arena_clip, max_action)._projection(env)


def _cem():
    return _MagnitudeCEM(horizon=5, topk=30, num_samples=200, var_scale=1, opt_steps=10,
                         eval_every=-1, wm=_WM(), action_dim=2 * FRAMESKIP,
                         preprocessor=_preprocessor(), evaluator=None,
                         wandb_run=SimpleNamespace(log=lambda *a, **k: None), log_filename=None)


def _px(action):
    """Each env action's PD-target displacement, px: (..., T * FRAMESKIP)."""
    env_a = action.reshape(*action.shape[:-1], FRAMESKIP, 2) * ACTION_STD + ACTION_MEAN
    return env_a.norm(dim=-1).flatten(-2) * 100


def _plan(project, seed=0):
    cem = _cem()
    obs = {"visual": torch.zeros(1, 1, 1)}
    torch.manual_seed(seed)
    plan, _ = cem.plan(obs_0=obs, obs_g=obs, project=project)
    return cem, plan


ENVS = [_env(), _env(position=(40.0, 470.0), velocity=(-80.0, 60.0))]  # centre; corner: clip binds


@pytest.mark.parametrize("arena_clip", [False, True])
@pytest.mark.parametrize("env", ENVS)
def test_every_sample_and_the_plan_respect_the_cap(arena_clip, env):
    cem, plan = _plan(_projection(env, arena_clip, M))
    samples = torch.stack(cem.samples)
    assert _px(samples).max() <= M + TOL
    assert _px(plan).max() <= M + TOL
    if arena_clip:  # executable as planned: the arena clip moves none
        again = arena_projection(env, _preprocessor(), FRAMESKIP)(samples)
        assert torch.allclose(again, samples, atol=1e-5)
    _, uncapped = _plan(_projection(env, arena_clip, None))
    assert _px(uncapped).max() > 2 * M  # the objective drives the uncapped plan far past it


@pytest.mark.parametrize("arena_clip", [False, True])
@pytest.mark.parametrize("env", ENVS)
def test_an_infinite_cap_reproduces_the_uncapped_plan(arena_clip, env):
    cem_inf, plan_inf = _plan(_projection(env, arena_clip, float("inf")))
    cem_off, plan_off = _plan(_projection(env, arena_clip, None))
    assert torch.equal(plan_inf, plan_off)
    assert len(cem_inf.samples) == len(cem_off.samples)
    assert all(torch.equal(a, b) for a, b in zip(cem_inf.samples, cem_off.samples))


def test_warmup_draws_respect_the_cap():
    draws = {}
    for cap in (M, None):
        policy = PredErrorPolicy.__new__(PredErrorPolicy)  # _choose's warm-up branch alone
        policy.action_dim, policy.min_replay = 2 * FRAMESKIP, 32
        policy._end = torch.zeros(0, dtype=torch.long)  # an empty replay
        policy._act_rng = torch.Generator().manual_seed(0)
        policy._project = _projection(ENVS[1], True, cap)
        draws[cap] = torch.cat([policy._choose(obs=None) for _ in range(200)])
    assert _px(draws[M]).max() <= M + TOL
    assert _px(draws[None]).max() > M  # the N(0, 1) draws reach past it


def test_a_capped_action_keeps_its_direction():
    torch.manual_seed(1)
    a = 3 * torch.randn(1, 1, 2 * FRAMESKIP)
    out = _projection(ENVS[0], False, M)(a)
    env_in = (a.reshape(FRAMESKIP, 2) * ACTION_STD + ACTION_MEAN).double()
    env_out = (out.reshape(FRAMESKIP, 2) * ACTION_STD + ACTION_MEAN).double()
    cos = torch.nn.functional.cosine_similarity(env_in, env_out, dim=-1)
    assert torch.allclose(cos, torch.ones_like(cos), atol=1e-5)
    long = env_in.norm(dim=-1) * 100 > M
    assert long.any() and not long.all()  # some actions capped, some kept
    assert torch.allclose(env_out.norm(dim=-1)[long] * 100, torch.full_like(cos[long], M),
                          atol=TOL)
    assert torch.equal(out.reshape(FRAMESKIP, 2)[~long], a.reshape(FRAMESKIP, 2)[~long])
