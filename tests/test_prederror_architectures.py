"""PredErrorPolicy's head_arch: mlp_proprio's MLP reads z_t's encoded proprio, and predictor's
head is a copy of the world model's predictor on the token window ending at z_t, with a linear
readout. Both keep the head's target, replay, gate and PR66 calibration; mlp, the default, is
the head as before (tests/test_prederror_stats.py pins its actions bit for bit). The world model
is test_prederror_stats.py's tiny VWorldModel on the CPU.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import copy
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from online.curiosity import ContactPredErrorPolicy, PredErrorPolicy
from online.trajectory import CALIBRATION, CONTACT_PLAY, HEAD_STEPS
from tests.test_prederror_stats import CHUNKS, ESTIMATE, _chunk, _policy


def _arch(cls, head_arch, **extra):
    """A policy factory for _policy, with head_arch."""
    return lambda **kwargs: cls(head_arch=head_arch, **extra, **kwargs)


def _played(head_arch, chunks=CHUNKS, train_steps=4):
    """A policy of head_arch after chunks chunks, with its observe stats per chunk."""
    policy = _policy(_arch(PredErrorPolicy, head_arch), train_steps)
    pos, buffer, rows = np.array([256.0, 256.0]), ([], []), []
    for _ in range(chunks):
        _, pos = _chunk(policy, pos, buffer)
        rows.append(policy.observe(*buffer))
    return policy, rows


def _window(policy):
    """The replay's newest window under the current model, as _batch reads it: (z, c, a)."""
    policy._tokens = policy._encode_store()
    n = policy.wm.num_hist
    i = len(policy._end) - 1
    end, c = policy._end[i:i + 1], policy._len[i:i + 1]
    frames = ((end - c)[:, None] + torch.arange(n + 1)).clamp_max(len(policy._tokens) - 1)
    z = policy._tokens[frames]
    a = policy._store["action"][end - 1]
    policy._tokens = None
    return z[:, :n].clone(), c, a


def test_mlp_input_is_visual_and_action_as_before():
    policy, _ = _played("mlp")
    z, c, a = _window(policy)
    x = policy._head_x(z, c, a)
    expected = torch.cat([policy.wm.visual_only(z)[0, c - 1].flatten(1), a], dim=1)
    assert torch.equal(x, expected)
    assert x.shape[1] == policy.wm.encoder.emb_dim + policy.action_dim


def test_proprio_head_reads_the_encoded_proprio():
    """Not vacuous: the estimate moves with z_t's proprio, and the mlp head's does not."""
    policy, _ = _played("mlp_proprio")
    z, c, a = _window(policy)
    p = policy.wm.proprio_dim
    assert policy.heads[0][0].in_features == policy.wm.encoder.emb_dim + p + policy.action_dim
    moved = z.clone()
    rows = torch.arange(len(z))
    moved[rows, c - 1, :, -(p + policy.wm.action_dim):-policy.wm.action_dim] += 1.0
    with torch.no_grad():
        before = policy._head(policy._head_x(z, c, a))
        after = policy._head(policy._head_x(moved, c, a))
    assert not torch.allclose(before, after)
    mlp, _ = _played("mlp")
    with torch.no_grad():
        assert torch.equal(mlp._head(mlp._head_x(z, c, a)), mlp._head(mlp._head_x(moved, c, a)))


def test_proprio_cem_score_reads_proprio_and_matches_the_training_input():
    """CEM's score of an imagined token is the head on the same (visual, proprio, a) input."""
    policy, _ = _played("mlp_proprio")
    torch.manual_seed(1)
    z = torch.randn(4, 6, 1, policy.wm.encoder.emb_dim + policy.wm.proprio_dim
                    + policy.wm.action_dim)
    act = torch.randn(4, 5, policy.action_dim)
    with torch.no_grad():
        score = policy._score(z, act, 5)
        for t in range(5):
            x = policy._head_x(z[:, t:t + 1], torch.ones(4, dtype=torch.long), act[:, t])
            assert torch.allclose(score[:, t], policy._head(x)[:, 0])
        moved = z.clone()
        moved[:, 2, :, -(policy.wm.proprio_dim + policy.wm.action_dim):-policy.wm.action_dim] += 1
        changed = policy._score(moved, act, 5)
    assert torch.equal(changed[:, [0, 1, 3, 4]], score[:, [0, 1, 3, 4]])
    assert not torch.allclose(changed[:, 2], score[:, 2])


def test_predictor_head_is_a_copy_sharing_nothing():
    policy = _policy(_arch(PredErrorPolicy, "predictor"), 4)
    copy_ = policy.heads[0]["predictor"]
    wm_state = policy.wm.predictor.state_dict()
    for k, v in copy_.state_dict().items():
        assert torch.equal(v, wm_state[k])  # initialized from the run's starting weights
    wm_ptrs = {p.data_ptr() for p in policy.wm.parameters()}
    assert not wm_ptrs & {p.data_ptr() for p in policy.heads.parameters()}
    assert all(p.requires_grad for p in policy.heads.parameters())
    assert not copy_.training  # dropout off
    groups = policy.optimizer.param_groups
    assert [g["lr"] for g in groups] == [1e-3, 1e-3]  # predictor_lr null: lr
    assert {id(p) for g in groups for p in g["params"]} == {id(p) for p in policy.heads.parameters()}
    wm_before = copy.deepcopy(policy.wm.predictor.state_dict())
    pos, buffer = np.array([256.0, 256.0]), ([], [])
    for _ in range(CHUNKS):
        _, pos = _chunk(policy, pos, buffer)
        policy.observe(*buffer)
    for k, v in policy.wm.predictor.state_dict().items():
        assert torch.equal(v, wm_before[k])  # the head never steps the world model
    assert any(not torch.equal(v, wm_before[k]) for k, v in copy_.state_dict().items())


def test_predictor_lr_sets_the_copy_lr_alone():
    policy = _policy(_arch(PredErrorPolicy, "predictor", predictor_lr=5e-4), 1)
    assert [g["lr"] for g in policy.optimizer.param_groups] == [5e-4, 1e-3]
    with pytest.raises(ValueError):
        _policy(_arch(PredErrorPolicy, "mlp", predictor_lr=5e-4), 1)
    with pytest.raises(ValueError):
        _policy(_arch(PredErrorPolicy, "transformer"), 1)


def test_predictor_head_reads_its_context_causally():
    """The estimate moves with an earlier frame of the window, not with the padding past z_t."""
    policy, _ = _played("predictor")
    z, c, a = _window(policy)
    assert int(c) == 3  # a full window
    with torch.no_grad():
        base = policy._head(policy._head_x(z, c, a))
        earlier = z.clone()
        earlier[:, 0] += 1.0
        assert not torch.allclose(base, policy._head(policy._head_x(earlier, c, a)))
        short = torch.tensor([2])  # z_t at frame 1: frame 2 is padding
        part = policy._head(policy._head_x(z, short, a))
        later = z.clone()
        later[:, 2] += 1.0
        assert torch.equal(part, policy._head(policy._head_x(later, short, a)))


def test_predictor_cem_windows_hold_the_real_history_then_the_imagined_tokens():
    """_score_windows at each of the last horizon tokens: the head on the last num_hist tokens
    of the sequence up to it, right-padded; a negative control: later tokens change nothing."""
    policy, _ = _played("predictor")
    dim = policy.wm.encoder.emb_dim + policy.wm.proprio_dim + policy.wm.action_dim
    torch.manual_seed(2)
    for k in (0, 1, 2):
        seq = torch.randn(3, k + 5, 1, dim)
        with torch.no_grad():
            score = policy._score_windows(seq, 5)
            for t in range(5):
                w = seq[:, : k + t + 1][:, -3:]
                c = torch.full((3,), w.shape[1])
                pad = w[:, torch.arange(3).clamp_max(w.shape[1] - 1)]
                assert torch.allclose(score[:, t], policy._head((pad, c))[:, 0], atol=1e-6)
            future = seq.clone()
            future[:, k + 3:] += 1.0  # tokens after the third scored one
            moved = policy._score_windows(future, 5)
        assert torch.equal(moved[:, :3], score[:, :3])
        assert not torch.allclose(moved[:, 3:], score[:, 3:])


def test_predictor_cem_feeds_the_world_model_and_the_head_the_same_windows():
    """Capture the token windows the world model's predictor reads in CEM's rollout and those
    the head's copy reads when it scores: at each scored token, the same tokens."""
    policy, _ = _played("predictor")
    hist = policy._history()
    assert hist[0]["visual"].shape[1] == 2
    wm_in, head_in = [], []
    wm_fwd, head_fwd = policy.wm.predictor.forward, policy.heads[0]["predictor"].forward
    policy.wm.predictor.forward = lambda x: (wm_in.append(x.clone()), wm_fwd(x))[1]
    policy.heads[0]["predictor"].forward = lambda x: (head_in.append(x.clone()), head_fwd(x))[1]
    cem = policy.cem
    cem.hist = hist
    horizon = 5
    obs = {"visual": torch.as_tensor(policy._store["visual"][-1:])[None],
           "proprio": policy._store["proprio"][-1:][None]}
    visual = policy.preprocessor.preprocess_obs_visual(obs["visual"])
    z_obs = policy.wm.encode_obs({"visual": policy.preprocessor.transform(visual),
                                  "proprio": obs["proprio"]})
    torch.manual_seed(3)
    action = torch.randn(1, 4, horizon, policy.action_dim)
    cem.num_samples = 4
    with torch.no_grad():
        z_0, act = cem._start(z_obs, action, torch.tensor([0]))
        cem._rollout_score(z_0, act, horizon)
    cem.hist = None
    assert len(wm_in) == horizon and len(head_in) == 1  # one predict per token; one head call
    windows = head_in[0].view(4, horizon, 3, -1)  # (samples, scored token, window, dim)
    for j, x in enumerate(wm_in):  # the world model's window predicting token j + 1 after hist
        n = x.shape[1]
        assert n == min(3, 2 + j + 1)
        assert torch.equal(windows[:, j, :n], x)
    with pytest.raises(AssertionError):  # a control: a window shifted by one token differs
        assert torch.equal(windows[:, 1, : wm_in[0].shape[1]], wm_in[0])


def test_predictor_cem_starts_from_the_real_frames_before_the_current_one():
    """At each plan, CEM's hist holds the chunk-start frames before the current one, up to
    num_hist - 1 (the transitions recorded so far), encoded with the actions executed from them;
    it is cleared after the plan, and nothing spans a put-back."""
    policy = _policy(_arch(PredErrorPolicy, "predictor"), 4)
    seen, plan = [], policy.cem.plan

    def capture(**kwargs):
        z_obs, act = policy.cem.hist
        with torch.no_grad():
            tokens = policy._encode_store()
            hist = policy.wm.encode(None, act, z_dct=z_obs)
        k = act.shape[1]
        assert torch.allclose(hist[0], tokens[-k - 1:-1], atol=1e-6)  # before the current
        seen.append(k)
        return plan(**kwargs)
    policy.cem.plan = capture
    pos, buffer = np.array([256.0, 256.0]), ([], [])
    for _ in range(CHUNKS):
        _, pos = _chunk(policy, pos, buffer)
        policy.observe(*buffer)
        assert policy.cem.hist is None
    assert seen == [2] * (CHUNKS - 3)  # CEM plans from chunk 4 (MIN_REPLAY 3)
    policy._drop_transition()
    assert policy._history() is None


def test_proprio_head_keeps_plain_prederrors_rollout():
    policy, _ = _played("mlp_proprio")
    assert policy._history.__func__ is PredErrorPolicy._history and policy.cem.hist is None


@pytest.mark.parametrize("head_arch", ["mlp_proprio", "predictor"])
def test_new_heads_keep_the_stats_and_the_calibration(head_arch):
    """As test_prederror_stats: the estimate before the steps is the head's on the newest
    window, and with a frozen model the last chunk's calibration is this chunk's estimate and
    the replay's target."""
    policy = _policy(_arch(PredErrorPolicy, head_arch), 4)
    pos, buffer, rows = np.array([256.0, 256.0]), ([], []), []
    for k in range(CHUNKS):
        head = copy.deepcopy(policy.heads)
        _, pos = _chunk(policy, pos, buffer)
        stats = policy.observe(*buffer)
        assert stats[CALIBRATION["frames"]] == min(3, k + 1)
        assert all(math.isfinite(stats[v]) for v in CALIBRATION.values())
        if k:
            assert stats[HEAD_STEPS] == 4 and stats[CONTACT_PLAY] is False
            trained, policy.heads = policy.heads, head  # the head before this chunk's steps
            policy._tokens = policy._encode_store()
            x, y = policy._batch(policy._end.new_tensor([len(policy._end) - 1]))
            with torch.no_grad():
                estimate = float(policy._head(x))
            policy._tokens, policy.heads = None, trained
            assert stats[ESTIMATE] == pytest.approx(estimate, rel=1e-5)
            last = rows[-1]
            assert last[CALIBRATION["z_loss"]] == pytest.approx(float(y), rel=1e-5)
            assert last[CALIBRATION["estimate"]] == pytest.approx(stats[ESTIMATE], rel=1e-5)
        rows.append(stats)


def test_predictor_head_steps_only_in_contact_phases():
    """With head_contact_only, the copy and the readout change only at contact chunks' starts,
    and the world model's predictor never."""
    def build(**kwargs):
        return ContactPredErrorPolicy(explore_chunks=3, contact_chunks=2, contact_first=True,
                                      head_contact_only=True, head_arch="predictor", **kwargs)
    policy = _policy(build, 1)
    policy.contact = SimpleNamespace(act=lambda env, obs: np.array([0.001, 0.0]),
                                     set_task=Mock())
    wm_before = copy.deepcopy(policy.wm.predictor.state_dict())
    pos, buffer = np.array([256.0, 256.0]), ([], [])
    for k, contact in enumerate([True, True, False, False, False] * 2):
        before = [p.detach().clone() for p in policy.heads.parameters()]
        _, pos = _chunk(policy, pos, buffer)
        stats = policy.observe(*buffer)
        assert stats[CONTACT_PLAY] == contact
        assert stats[HEAD_STEPS] == int(contact and k > 0)
        changed = any(not torch.equal(a, b) for a, b in zip(before, policy.heads.parameters()))
        assert changed == (contact and k > 0)
        assert math.isfinite(stats[CALIBRATION["z_loss"]])
    for key, v in policy.wm.predictor.state_dict().items():
        assert torch.equal(v, wm_before[key])


@pytest.mark.parametrize("head_arch", ["mlp_proprio", "predictor"])
def test_new_heads_plan_with_dns(head_arch):
    """The arms run DNS search (dns_k 3): its plans score finite, the predictor head's from the
    real history too."""
    cem = {"horizon": None, "horizon_schedule": None, "dns_k": 3}
    policy = _policy(_arch(PredErrorPolicy, head_arch, cem=cem), 4)
    assert policy.cem.dns_k == 3
    pos, buffer = np.array([256.0, 256.0]), ([], [])
    for _ in range(CHUNKS):
        actions, pos = _chunk(policy, pos, buffer)
        policy.observe(*buffer)
        assert np.isfinite(np.stack(actions)).all()
