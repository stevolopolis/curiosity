"""Heuristic proposals read current geometry without advancing the environment or other RNGs.
The real agent follows their recorded PD paths; proposals enter CEM with its normal cap/clip.
"""
import copy

import numpy as np
import pytest
import torch

from datasets.pusht_dset import ACTION_MEAN, ACTION_STD
from env.pusht.pusht_wrapper import PushTWrapper
from online.candidates import HeuristicCandidates
from online.policies import ContactPolicy, _ChunkPolicy, _agent_path
from online.trajectory import CEMRecorder, stack
from preprocessor import Preprocessor


def _fixture():
    env = PushTWrapper(with_velocity=True)
    env.update_env({"objects": [{"shape": "square"}]})
    env.prepare(0, np.array([140, 256, 256, 256, 0, 0, 0], np.float32))
    contact = ContactPolicy(seed=0, approach_speed=35, push_speed=20, push_len=[40, 120],
                            lateral=20, wall_margin=80)
    pre = Preprocessor(ACTION_MEAN, ACTION_STD, None, None, None, None, None)
    return env, contact, pre


def test_sampler_does_not_step_physics_or_consume_live_rng_and_projects_correctly():
    env, contact, pre = _fixture()
    try:
        pose = tuple(env.agent.position), tuple(env.agent.velocity), tuple(env.blocks[0].position)
        rng = copy.deepcopy(contact.rng.bit_generator.state)
        torch_rng = torch.get_rng_state().clone()
        sampler = HeuristicCandidates(contact, pre, 5, seed=0)
        a, source = sampler.sample(env, horizon=5, clip=True, max_action=15)
        assert a.shape == (1, 64, 5, 10) and source.tolist() == [[1]*32 + [2]*32]
        assert pose == (tuple(env.agent.position), tuple(env.agent.velocity),
                        tuple(env.blocks[0].position))
        assert rng == contact.rng.bit_generator.state and contact._push is None
        assert torch.equal(torch_rng, torch.get_rng_state())
        again, _ = HeuristicCandidates(contact, pre, 5, seed=0).sample(env, 5, True, 15)
        assert torch.equal(a, again)
        radial = pre.denormalize_actions(a[0, :32].reshape(32, -1, 2))
        assert torch.allclose(radial, radial[:, :1].expand_as(radial), atol=1e-7)
        direction = radial[:, 0] / radial[:, 0].norm(dim=-1, keepdim=True)
        assert torch.allclose(direction[::2], direction[1::2], atol=1e-6)
        assert torch.allclose(direction[:16], -direction[16:], atol=1e-6)
        projected = _ChunkPolicy(pre, 5, arena_clip=True, max_action=15)._projection(env)(a)
        env_actions = pre.denormalize_actions(projected.reshape(64, -1, 2))
        assert env_actions.norm(dim=-1).max()*env.action_scale <= 15.001
        executed, _ = _agent_path(env, env_actions, clip=True)
        assert torch.allclose(executed.float(), env_actions, atol=1e-6)
    finally:
        env.close()


def test_contact_proposals_have_real_agent_paths_and_can_make_physical_contact():
    env, contact, pre = _fixture()
    try:
        a, _ = HeuristicCandidates(contact, pre, 5, seed=0).sample(env, 5, True, 50)
        a = _ChunkPolicy(pre, 5, arena_clip=True, max_action=50)._projection(env)(a)
        env_actions = pre.denormalize_actions(a[0, 32:].reshape(32, -1, 2))
        _, paths = _agent_path(env, env_actions, clip=True)
        touched = 0
        for actions, path in zip(env_actions, paths):
            env.prepare(0, np.array([140, 256, 256, 256, 0, 0, 0], np.float32))
            positions, contacts = [], []
            for action in actions.numpy():
                _, _, _, info = env.step(action)
                positions.append(np.array(env.agent.position))
                contacts.append(np.isfinite(info["contacts"][0, 1]).all())
            np.testing.assert_allclose(positions, path.numpy(), atol=1e-3)
            touched += any(contacts)
        assert touched > 0  # more than an approach-only family at this reachable start
    finally:
        env.close()


def test_recorded_sources_round_trip_and_mix_with_older_calls():
    env, contact, pre = _fixture()
    try:
        a, source = HeuristicCandidates(contact, pre, 5, 0, 2, 2).sample(env, 5, True, 50)
        rec = CEMRecorder(env, pre, 5, lambda: (1, [[140, 256, 0, 0]]), clip=True)
        g = torch.tensor([0]); loss = torch.arange(6).float()[None]
        for tags in (source, torch.zeros_like(source)):
            rec.record(g, a, loss, source=tags)
        rec.planned(a[:, 0], g)
        first = rec.pop()[0]
        rec.record(g, a, loss); rec.record(g, a, loss); rec.planned(a[:, 0], g)
        table = stack([first, rec.pop()[0]])
        assert table["cem_source"].shape == (2, 2, 6)
        assert table["cem_source"][0, 0].tolist() == [1, 1, 1, 1, 2, 2]
        assert not table["cem_source"][0, 1].any() and not table["cem_source"][1].any()
        assert table["cem_source"].dtype == np.uint8
    finally:
        env.close()
