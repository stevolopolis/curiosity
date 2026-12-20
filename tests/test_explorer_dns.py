"""DNS uses only the search rollout, with the same score as ordinary exploration."""

import pytest
import torch

import online.explorers.curiosity as curiosity
from online.explorers.dns import _children, _competition, _refit
from tests.test_probe_rows import (
    EnsembleDisagreePolicy, NoveltyURLBPolicy, PredErrorPolicy, _env, _policy,
)


def _brute_competition(f, d, k):
    out = []
    for i in range(len(f)):
        dist = sorted(float((d[i] - d[j]).norm()) for j in range(len(f)) if j != i and f[j] >= f[i])
        out.append(sum(dist[:k]) / len(dist[:k]) if dist else float("inf"))
    return torch.tensor(out)


def test_competition_matches_a_brute_force_with_ties_and_few_fitter():
    gen = torch.Generator().manual_seed(0)
    for n in (2, 5, 40, 230):
        f = torch.randint(0, 6, (n,), generator=gen).float()  # many ties
        d = torch.randn(n, 10, generator=gen) * 1e-3  # near-zero distances
        got = _competition(f[None], d[None], 3)[0]
        assert torch.allclose(got, _brute_competition(f, d, 3), rtol=1e-5, atol=0)
    f, d = torch.tensor([[3.0, 2.0, 2.0, 1.0]]), torch.tensor([[[0.0], [1.0], [3.0], [4.0]]])
    got = _competition(f, d, 2)[0]  # by hand: the unique best has no fitter; ties count
    assert got.tolist() == [float("inf"), 1.5, 2.5, 2.0]


def test_a_parent_that_is_also_an_elite_counts_once_in_its_niche():
    """Counted twice, the fittest parent's niche had std ~0 and its children were copies of it
    (run-report's review, 1a)."""
    x0, x1, e1 = (torch.full((1, 1, 1, 1), v) for v in (0.0, 5.0, 2.0))
    parents, elites = torch.cat([x0, x1], 1), torch.cat([x0, e1], 1)
    joins = torch.tensor([[False, True]])
    center, sd = _children(parents, elites, torch.tensor([[0, 1]]), joins, n=4)
    # children 0, 1: the elites' mean 1 and std sqrt(2); 2: parent 0 alone, the elites' std;
    # 3: parent 1's niche {5, 2}, mean 3.5, std 3 / sqrt(2)
    assert torch.allclose(center.flatten(), torch.tensor([1.0, 1.0, 0.0, 3.5]))
    assert torch.allclose(sd.flatten(), torch.tensor([2**0.5, 2**0.5, 2**0.5, 3 / 2**0.5]))


def test_invalid_candidates_never_displace_the_best():
    actions = torch.arange(5.).view(1, 5, 1, 1)
    losses = torch.tensor([[float("nan"), -9., -4., -3., -2.]])
    desc = torch.tensor([[[0.], [float("nan")], [2.], [3.], [4.]]])
    parents, _, _ = _refit(actions, losses, desc, None, 3, 3)
    assert parents[0].flatten().tolist()[0] == 2
    assert set(parents[0].flatten().tolist()) == {2, 3, 4}
    again, _, _ = _refit(actions, losses + 10, desc, parents, 3, 3)
    assert again[1][0, 0] == -4


@pytest.mark.parametrize("cls", [PredErrorPolicy, NoveltyURLBPolicy, EnsembleDisagreePolicy])
def test_dns_uses_only_the_five_predicted_frames(cls, monkeypatch):
    policy, env = _policy(cls), _env()
    obs = env.prepare(0, env._get_obs())[0]
    obs = {key: value[None, None] for key, value in obs.items()}
    cem = policy.cem
    cem.dns_k, cem.num_samples, cem.topk, cem.opt_steps = 3, 12, 4, 3
    if cls is EnsembleDisagreePolicy:
        frames, past = policy._hist
        cem.hist = policy.wm.encode_obs(frames), past
    z_0, _ = cem._encoded(obs, obs)
    goals = torch.arange(1)
    batches = []

    def inspect(action, loss, desc, *args):
        with torch.no_grad():
            if cls is PredErrorPolicy:
                start = {k: v.repeat_interleave(12, 0) for k, v in z_0.items()}
                act = action[0]
            else:
                start, act = cem._start(z_0, action, goals)
            z = cem.wm.rollout(obs_0=None, act=act, z_obs_0=start)[0]["visual"]
            expected = z[:, start["visual"].shape[1]:].flatten(1)
            assert expected.shape[1] == 5 * policy.wm.encoder.emb_dim
            assert torch.equal(desc[0], expected)
            assert torch.equal(loss, -cem._step_scores(z_0, action, goals).sum(1)[None])
        batches.append((action.clone(), loss.clone()))
        return _refit(action, loss, desc, *args)

    monkeypatch.setattr(curiosity, "_refit", inspect)
    torch.manual_seed(4)
    plain = cem.plan(obs, obs)[0]
    assert len(batches) == 3
    samples, loss = (torch.cat(items, dim=1)[0] for items in zip(*batches))
    assert torch.equal(plain[0], samples[loss.argmin()])
    extended = []

    class Recorder:
        fields = True

        def probing(self):
            return True

        def record_long(self, goals, action, scores):
            extended.append(action.shape[2])

        def __getattr__(self, name):
            return lambda *args: None

    cem.recorder = Recorder()
    torch.manual_seed(4)
    cem._score(obs, obs, samples[:12][None], goals)  # score-map call before the plan
    assert torch.equal(plain, cem.plan(obs, obs)[0])
    assert extended == [20] * 3
    assert all(torch.equal(a[0], b[0]) for a, b in zip(batches[:3], batches[3:]))
