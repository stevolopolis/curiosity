"""Heuristic proposals read current geometry without advancing the environment or other RNGs.
The real agent follows their recorded PD paths; proposals enter CEM with its normal cap/clip.
"""
import copy
from types import SimpleNamespace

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
        live = copy.deepcopy(contact)  # same seed: the proposals must not replay its pushes
        mine = HeuristicCandidates(contact, pre, 5, seed=0).contact
        assert [live._new_push(env)["start"].tolist() for _ in range(3)] != [
            mine._new_push(env)["start"].tolist() for _ in range(3)]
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


def test_routing_with_geometry_taken_once_matches_routing_from_the_env():
    """The sampler takes the blocks' geometry once per call; the live contact policy takes it at
    each step. Both must route the same: the cache changes speed, not paths."""
    from online.policies import _approach, _obstacles
    env, _, _ = _fixture()
    try:
        env.update_env({"objects": [{"shape": "square"}, {"shape": "circle"}]})
        env.prepare(0, np.array([140, 256, 256, 256, 0, 300, 350, 0, 0, 0], np.float32))
        cached = _obstacles(env)
        rng = np.random.default_rng(0)
        for agent, start in rng.uniform(20, 492, size=(300, 2, 2)):
            assert np.array_equal(_approach(env, agent, start, 35),
                                  _approach(env, agent, start, 35, cached))
    finally:
        env.close()


def _drive(initial, dns_k, chunks=6):
    """PredErrorPolicy (the toy world model of test_prederror_stats) exploring over a real PushT
    env's geometry for chunks chunks: the env actions, and each scored batch's source labels
    (None where the planner passed none)."""
    from test_prederror_stats import _obs, _wm
    from datasets.pusht_dset import PROPRIO_MEAN, PROPRIO_STD
    from online.curiosity import PredErrorPolicy
    from online.stream import model_segment
    from utils import aggregate_dct
    env, _, _ = _fixture()
    torch.manual_seed(0)
    policy = PredErrorPolicy(
        wm=_wm(), preprocessor=Preprocessor(ACTION_MEAN, ACTION_STD, None, None, PROPRIO_MEAN,
                                            PROPRIO_STD, lambda x: x),
        frameskip=5, action_dim=10, seed=0, plan_cfg="adajepa_plan_cem_pushobj.yaml",
        hidden=16, replay_size=2000, min_replay=3, train_steps=1, batch_size=256, lr=1e-3,
        warmup=0, cem={"dns_k": dns_k},
        contact={"_target_": "online.policies.ContactPolicy", "approach_speed": 35,
                 "push_speed": 20, "push_len": [40, 120], "lateral": 20, "wall_margin": 80},
        initial_candidates=initial)
    sources, batches = [], []
    policy.cem.recorder = SimpleNamespace(
        record=lambda g, a, loss, **kw: sources.append(kw.get("source"))
        or batches.append(a.clone()),
        planned=lambda *a: None)
    pos, buffer, actions, expected = np.array([256.0, 256.0]), ([], []), [], None
    try:
        for chunk in range(chunks):
            if chunk == 3 and initial is not None:  # the first CEM chunk: move the agent, so
                # the proposals must read where it stands at plan time, not where it started
                env.prepare(0, np.array([330, 180, 256, 256, 0, 0, 0], np.float32))
                fresh = HeuristicCandidates(copy.deepcopy(policy.contact), policy.preprocessor,
                                            5, 0, **initial)
                expected = fresh.sample(env, policy.cem.horizon, False, None)[0]
            frames = [_obs(pos)]
            for _ in range(5):
                actions.append(policy.act(env, frames[-1]))  # the sampler reads env's geometry
                pos = np.clip(pos + 100 * actions[-1], 0, 511)
                frames.append(_obs(pos))
            obs, act = model_segment(policy.preprocessor, aggregate_dct(frames),
                                     np.stack(actions[-5:]), 5)
            buffer[0].append(obs)
            buffer[1].append(act)
            policy.observe(*buffer)
    finally:
        env.close()
    return np.stack(actions), sources, dict(policy.cem.cost), batches, expected


@pytest.mark.parametrize("dns_k", [None, 3])
def test_an_enabled_policy_records_the_proposals_in_each_calls_first_iteration_only(dns_k):
    """End to end through PredErrorPolicy: off, no source is recorded; on, each CEM call's first
    iteration holds 32 radial and 32 contact-rule proposals after mu's slot, later iterations
    none; the budget is the same, and the random draws before CEM are untouched."""
    off_actions, off_sources, off_cost, _, _ = _drive(None, dns_k)
    on_actions, on_sources, on_cost, batches, expected = _drive(
        {"radial_directions": 16, "contact_samples": 32}, dns_k)
    # the first call's proposals are the ones drawn from the agent's pose at plan time
    assert torch.equal(batches[0][:, 1:65], expected.to(batches[0].dtype))
    assert off_sources and all(s is None for s in off_sources)
    calls = len(on_sources) // 10
    assert calls == len(off_sources) // 10 == 3  # chunks 4-6 plan, 10 iterations each
    for c in range(calls):
        first, *rest = on_sources[10 * c: 10 * (c + 1)]
        assert first.shape == (1, 200) and first[0, 0] == 0
        assert first[0, 1:].tolist() == [1] * 32 + [2] * 32 + [0] * 135
        assert not any(s.any() for s in rest)
    assert on_cost["candidates"] == off_cost["candidates"] and on_cost["calls"] == 3
    assert np.array_equal(on_actions[:15], off_actions[:15])  # the random chunks 1-3
    assert not np.array_equal(on_actions[15:], off_actions[15:])  # proposals change the plans
