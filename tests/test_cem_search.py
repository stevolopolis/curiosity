"""CEM's search options (planning/cem.py), off by default: a horizon per iteration
(horizon_schedule; a fixed longer horizon is just horizon) and DNS search (dns_k).

- Off, CEMPlanner plans as before them, bit for bit, with the same RNG draws: the loop below is
  the planner's loop as it stood at 8f1e035.
- A schedule scores each iteration's candidates over its own horizon, keeps the prefix of the
  elites' mu and sigma, and returns the last iteration's plan; the exploration CEMs score as
  many predicted tokens as the batch has actions.
- DNS keeps the fittest candidate and returns it; on a two-mode toy its children keep both
  modes, where CEM's one Gaussian ends in one; at the plan's size it refines near CEM.

usage (repo root, ts env, CPU): python -m pytest tests
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from online.curiosity import _PredictionScoreCEM
from online.empowerment import _EmpowermentCEM
from online.policies import ContactPolicy, RandomPolicy, score_sub_planner
from planning.cem import CEMPlanner, _children, _competition

A = 2  # action dim of the toys


class _WM(nn.Module):
    """A toy world model: a frame's token is a 2-D position, then the action taken from it. The
    rollout moves the position by each action's first two dims."""

    num_hist = 3

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def encode_obs(self, obs):
        return {"visual": obs["visual"]}

    def visual_only(self, z):
        return z[..., :2]

    def visual_prop(self, z):
        return z[..., :2]

    def rollout(self, obs_0, act, z_obs_0=None):
        """As VWorldModel.rollout: n start frames, then a frame per action past the start's
        first n - 1, (b, len(act) + 1, 1, 2 + A)."""
        pos = [p for p in z_obs_0["visual"][:, :, 0].unbind(1)]  # (b, 2) each
        for t in range(len(pos) - 1, act.shape[1]):
            pos.append(pos[-1] + act[:, t, :2])
        pad = torch.cat([act, torch.zeros_like(act[:, :1])], dim=1)
        z = torch.cat([torch.stack(pos, dim=1), pad], dim=-1)[:, :, None]
        return {"visual": z[..., :2]}, z


class _Preprocessor:
    def transform_obs(self, obs):
        return obs


def _kwargs(**over):
    kw = dict(horizon=5, topk=30, num_samples=200, var_scale=1, opt_steps=10, eval_every=-1,
              wm=_WM(), action_dim=A, preprocessor=_Preprocessor(), evaluator=None,
              wandb_run=SimpleNamespace(log=lambda *a, **k: None), log_filename=None)
    kw.update(over)
    return kw


class _ToyCEM(CEMPlanner):
    """CEM on score(action) (samples, T, A) -> (samples,), maximized; keeps each batch it scores
    and describes each candidate by its actions."""

    def __init__(self, score, **kwargs):
        super().__init__(objective_fn=None, **kwargs)
        self.score, self.batches = score, []

    def _rollout_loss(self, z_obs_0, z_obs_g, action, g, step):
        self.batches.append((g.clone(), action.clone()))
        self._describe(action.flatten(0, 1))
        return -self.score(action.flatten(0, 1)).view(len(g), self.num_samples)


def _peak(action):
    """Highest at actions 1 everywhere."""
    return -((action - 1) ** 2).sum(dim=(-1, -2))


def _reference_plan(cem, obs, actions=None, active=None, project=None):
    """CEMPlanner.plan's loop as it stood at 8f1e035 (no recorder, no evaluator)."""
    mu, sigma = cem.init_mu_sigma(obs, actions)
    n_evals = mu.shape[0]
    goals = torch.arange(n_evals)
    if active is not None:
        goals = goals[torch.as_tensor(active)]
    chunk = max(1, cem.rollout_batch // cem.num_samples)
    for i in range(cem.opt_steps):
        noise = torch.stack([
            torch.randn(cem.num_samples, cem.horizon, cem.action_dim) for _ in range(n_evals)
        ])
        action = noise * sigma[:, None] + mu[:, None]
        action[:, 0] = mu
        if project is not None:
            action = project(action)
        for c in range(0, len(goals), chunk):
            g = goals[c : c + chunk]
            loss = cem._rollout_loss(None, None, action[g], g, None)
            topk_idx = torch.argsort(loss, dim=1)[:, : cem.topk]
            topk_action = action[g[:, None], topk_idx]
            mu[g] = topk_action.mean(dim=1)
            sigma[g] = topk_action.std(dim=1)
    return cem._projected(mu, goals, project)


def _obs(n=1):
    return {"visual": torch.zeros(n, 1, 1, 2)}


def _clamp(action):
    return action.clamp(-0.8, 0.8)


@pytest.mark.parametrize("active", [None, [True, False, True]])
@pytest.mark.parametrize("project", [None, _clamp])
def test_off_plans_as_before_bit_for_bit(active, project):
    warm = torch.randn(3, 4, A, generator=torch.Generator().manual_seed(1))  # a memo, 4 steps
    runs = []
    for planner in ("new", "reference"):
        cem = _ToyCEM(_peak, **_kwargs(rollout_batch=400))
        torch.manual_seed(0)
        if planner == "new":
            plan, _ = cem.plan(_obs(3), _obs(3), actions=warm.clone(), active=active,
                               project=project)
        else:
            plan = _reference_plan(cem, _obs(3), warm.clone(), active, project)
        runs.append((plan, cem.batches, torch.randn(3)))  # the RNG after the call too
    (plan, batches, after), (plan_r, batches_r, after_r) = runs
    assert torch.equal(plan, plan_r) and torch.equal(after, after_r)
    assert len(batches) == len(batches_r)
    for (g, a), (g_r, a_r) in zip(batches, batches_r):
        assert torch.equal(g, g_r) and torch.equal(a, a_r)


@pytest.mark.parametrize("mode", [{}, {"dns_k": 3}, {"horizon_schedule": [5, 3, 1]}])
def test_initial_candidates_are_scored_projected_once_with_the_same_budget(mode):
    cem = _ToyCEM(_peak, **_kwargs(opt_steps=3, rollout_batch=200, **mode))
    calls = []
    cem.recorder = SimpleNamespace(record=lambda g, a, loss, **kw: calls.append(
        (g.clone(), a.clone(), loss.clone(), kw)), planned=lambda *args: None)
    initial = torch.full((3, 4, 5, A), 2.0)
    source = torch.tensor([[1, 1, 2, 2]] * 3)
    torch.manual_seed(4)
    plan, _ = cem.plan(_obs(3), _obs(3), active=[True, False, True], project=_clamp,
                       initial_candidates=initial, initial_sources=source)
    assert len(calls) == 6  # two active goals per iteration, one goal per batch
    for i, (g, action, loss, kw) in enumerate(calls):
        assert torch.equal(-loss, _peak(action.flatten(0, 1)).view_as(loss))
        assert action.abs().max() <= .8
        assert kw["source"].shape == (1, 200)
        if i < 2:
            assert torch.equal(action[:, 1:5], torch.full_like(action[:, 1:5], .8))
            assert kw["source"][0, :6].tolist() == [0, 1, 1, 2, 2, 0]
            assert not action[:, 0].any()  # original mean remains slot zero
        else:
            assert not kw["source"].any()  # neither reinjection nor false lineage labels
    assert cem.cost["candidates"] == 2 * 200 * 3
    assert torch.equal(plan[1], torch.zeros_like(plan[1]))  # inactive goal unchanged
    assert torch.equal(initial, torch.full_like(initial, 2.0))  # caller tensor unchanged


def test_initial_candidates_can_win_and_change_the_returned_plan():
    plans = []
    for enabled in (False, True):
        cem = _ToyCEM(_peak, **_kwargs(topk=2, num_samples=10, opt_steps=1))
        kw = {} if not enabled else dict(initial_candidates=torch.ones(1, 2, 5, A),
                                        initial_sources=torch.tensor([[1, 2]]))
        torch.manual_seed(0)
        plan, _ = cem.plan(_obs(), _obs(), **kw)
        plans.append(plan)
    assert torch.equal(plans[1], torch.ones_like(plans[1]))
    assert not torch.equal(plans[0], plans[1])  # negative control: candidates affect selection


def test_a_fixed_longer_horizon_scores_and_returns_it_every_iteration():
    cem = _ToyCEM(_peak, **_kwargs(horizon=20))
    torch.manual_seed(0)
    plan, _ = cem.plan(_obs(), _obs())
    assert [a.shape[2] for _, a in cem.batches] == [20] * 10
    assert plan.shape == (1, 20, A)
    assert cem.cost == {"calls": 1, "candidates": 2000, "model_steps": 40000,
                        "seconds": cem.cost["seconds"]}


def test_a_schedule_keeps_the_elites_prefix_and_returns_the_last_horizon():
    cem = _ToyCEM(_peak, **_kwargs(horizon=20, horizon_schedule=[20, 15, 10, 5]))
    warm = torch.full((1, 19, A), 0.5)  # a fixed4x-length memo: the first 15 steps survive
    torch.manual_seed(0)
    plan, _ = cem.plan(_obs(), _obs(), actions=warm)
    horizons = [a.shape[2] for _, a in cem.batches]
    assert horizons == [20, 15, 10, 5, 5, 5, 5, 5, 5, 5]
    assert torch.equal(cem.batches[0][1][0, 0, :19], warm[0])  # sample 0: the warm start
    for (_, prev), (_, cur) in zip(cem.batches, cem.batches[1:]):
        loss = -_peak(prev[0])
        elites = prev[0, torch.argsort(loss)[:30]]
        h = cur.shape[2]  # sample 0 is mu: the elites' mean, cut to this horizon
        assert torch.allclose(cur[0, 0], elites.mean(dim=0)[:h])
    last = cem.batches[-1][1][0]
    assert plan.shape == (1, 5, A)
    assert torch.allclose(plan[0], last[torch.argsort(-_peak(last))[:30]].mean(dim=0))
    assert cem.cost["model_steps"] == 200 * sum(horizons)


def test_a_schedule_projects_every_candidate_and_the_plan_and_leaves_inactive_goals():
    cem = _ToyCEM(_peak, **_kwargs(horizon=20, horizon_schedule=[20, 10, 5]))
    warm = torch.full((2, 19, A), 0.3)
    torch.manual_seed(0)
    plan, _ = cem.plan(_obs(2), _obs(2), actions=warm, active=[False, True], project=_clamp)
    assert all(a.abs().max() <= 0.8 for _, a in cem.batches)
    assert all(g.tolist() == [1] for g, _ in cem.batches)
    assert plan[1].abs().max() <= 0.8 and plan.shape == (2, 5, A)
    assert torch.equal(plan[0], warm[0, :5])  # an inactive goal keeps its mu's prefix


@pytest.mark.parametrize("bad", [
    dict(horizon_schedule=[15, 10]),  # not from horizon
    dict(horizon_schedule=[20, 10, 15]),  # grows
    dict(horizon_schedule=[20] * 11),  # past opt_steps
    dict(horizon_schedule=[20, 5], dns_k=3),  # DNS on a schedule
    dict(dns_k=0),
])
def test_bad_search_options_are_refused(bad):
    with pytest.raises(ValueError):
        _ToyCEM(_peak, **_kwargs(horizon=20, **bad))


def _start_with_hist(cem):
    """The real frames before the current one: two, at (-1, 0) and (0, 0), with actions."""
    z_h = {"visual": torch.tensor([[[[-1.0, 0.0]], [[0.0, 0.0]]]])}  # (1, 2, 1, 2)
    act_h = torch.tensor([[[1.0, 0.0], [0.5, 0.5]]])  # executed from them
    cem.hist = (z_h, act_h)
    return {"visual": torch.tensor([[[[0.5, 0.5]]]])}  # the current frame, as act_h moved it


def test_prediction_cems_score_as_many_predicted_tokens_as_actions():
    scored = []

    def score_fn(z_hat):  # each token's distance from the origin
        scored.append(z_hat.shape[1])
        return z_hat.norm(dim=-1)

    cem = _PredictionScoreCEM(score_fn, **_kwargs(horizon=20, horizon_schedule=[20, 15, 5],
                                                  num_samples=7, topk=3))
    cem.dns_k = 1  # keep the descriptors to check them
    z_0 = _start_with_hist(cem)
    for h in (20, 15, 5):
        action = torch.randn(1, 7, h, A)
        loss = cem._rollout_loss(z_0, None, action, torch.tensor([0]), None)
        pos = z_0["visual"][0, 0, 0] + action[0].cumsum(dim=1)  # the predicted positions
        assert torch.allclose(loss[0], -pos.norm(dim=-1).sum(dim=1))
        assert scored[-1] == h and cem._descriptor.shape == (7, h * 2)


def test_empowerment_sums_as_many_steps_as_actions():
    cem = _EmpowermentCEM(**_kwargs(horizon=20, num_samples=3, topk=2))
    cem.dns_k = 1  # keep the descriptors to check them
    steps = []
    cem._empowerment = lambda window, a: (steps.append(window.shape[1]), a[:, 0])[1]
    z_0 = _start_with_hist(cem)
    for h in (20, 10, 5):
        steps.clear()
        cem._rollout_loss(z_0, None, torch.randn(1, 3, h, A), torch.tensor([0]), None)
        assert len(steps) == h and cem._descriptor.shape == (3, h * 2)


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


def _two_modes(action):
    """Two peaks over a 1-step plan: at x = -2 (height 0) and x = 2 (height 0.1)."""
    x = action[:, 0, 0]
    return torch.maximum(-(x + 2) ** 2, 0.1 - (x - 2) ** 2) - action[:, 0, 1] ** 2


def test_dns_keeps_both_modes_and_returns_the_fittest_candidate():
    dns = _ToyCEM(_two_modes, **_kwargs(horizon=1, dns_k=3))
    torch.manual_seed(0)
    plan, _ = dns.plan(_obs(), _obs())
    every = torch.cat([a[0] for _, a in dns.batches])  # every candidate scored
    assert torch.equal(plan[0], every[_two_modes(every).argmax()])  # the fittest, returned
    _, last = dns.batches[-1]
    x = last[0, :, 0, 0]  # the last iteration's children sit around the parents
    assert ((x - 2).abs() < 0.5).sum() >= 5 and ((x + 2).abs() < 0.5).sum() >= 5

    cem = _ToyCEM(_two_modes, **_kwargs(horizon=1))
    torch.manual_seed(0)
    cem.plan(_obs(), _obs())
    x = cem.batches[-1][1][0, :, 0, 0]  # CEM's one Gaussian: one mode left
    assert min(((x - 2).abs() < 0.5).sum(), ((x + 2).abs() < 0.5).sum()) == 0


@pytest.mark.parametrize("target", [1.0, 2.0])
def test_dns_refines_near_cem_at_the_plan_size(target):
    """5 model steps x 10 action dims, as the exploration CEM plans: from the warm start 0 (loss
    50 or 200), DNS cuts the loss by 70% or more, within 3 x CEM's; children of far-apart
    parents with their spread as noise stayed at the warm start (#77's review)."""
    losses = {}
    for dns_k in (None, 3):
        cem = _ToyCEM(lambda a: -((a - target) ** 2).sum(dim=(-1, -2)),
                      **_kwargs(action_dim=10, dns_k=dns_k))
        torch.manual_seed(0)
        plan, _ = cem.plan(_obs(), _obs())
        losses[dns_k] = float(((plan - target) ** 2).sum())
    assert losses[3] < 3 * losses[None] + 1 and losses[3] < 0.3 * 50 * target**2


def test_dns_returns_the_best_finite_scored_candidate_when_some_score_nan():
    """The NaN scores sit on the fittest third of each batch: the plan is the best candidate
    among those scored finite, over every iteration."""
    def score(action):
        s = _peak(action)
        return s.masked_fill(s > s.quantile(2 / 3), float("nan"))

    cem = _ToyCEM(score, **_kwargs(dns_k=3))
    torch.manual_seed(0)
    plan, _ = cem.plan(_obs(), _obs())
    pool = torch.cat([a.flatten(0, 1) for _, a in cem.batches])
    scores = torch.cat([score(a.flatten(0, 1)) for _, a in cem.batches])
    assert scores.isnan().any()
    best = pool[scores.nan_to_num(nan=-torch.inf).argmax()]
    assert torch.equal(plan[0], best)


class _Recorder:
    def __init__(self):
        self.rows = []

    def record(self, g, action, loss, elite=None, dns=None, carried=None):
        self.rows.append((elite.clone(), dns.clone()))

    def planned(self, plan, goals):
        pass


def test_dns_never_keeps_a_candidate_with_a_nan_descriptor():
    """A NaN prediction (descriptor) would have no fitter neighbour, so +inf competition, and
    would stay a parent for good (run-report's review, 1b): it is invalid instead."""
    class _NaNDescribed(_ToyCEM):
        def _describe(self, z):
            super()._describe(z.masked_fill((torch.arange(len(z)) % 3 == 1)[:, None, None],
                                            float("nan")))

    cem = _NaNDescribed(_peak, **_kwargs(dns_k=3))
    cem.recorder = _Recorder()
    torch.manual_seed(0)
    plan, _ = cem.plan(_obs(), _obs())
    bad = torch.arange(cem.num_samples) % 3 == 1
    for elite, competition in cem.recorder.rows:
        assert not elite[0, bad].any() and (competition[0, bad] == -torch.inf).all()
        assert competition[0, ~bad].isnan().sum() == 0
    assert plan.isfinite().all() and float(_peak(plan)) > -5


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


def test_dns_draws_as_cem_does_and_scores_as_many_candidates():
    dns = _ToyCEM(_peak, **_kwargs(dns_k=3))
    cem = _ToyCEM(_peak, **_kwargs())
    for planner in (dns, cem):
        torch.manual_seed(0)
        planner.plan(_obs(), _obs())
    assert torch.equal(dns.batches[0][1], cem.batches[0][1])  # the first iteration: CEM's
    assert dns.cost["candidates"] == cem.cost["candidates"] == 2000


def test_score_sub_planner_converts_env_steps_and_refuses_unknown_keys():
    sub, reuse = score_sub_planner("adajepa_plan_cem_pushobj.yaml", 5)
    assert sub["horizon"] == 5 and "horizon_schedule" not in sub and reuse
    nulls = {"horizon": None, "horizon_schedule": None, "dns_k": None}  # the yaml's defaults
    assert score_sub_planner("adajepa_plan_cem_pushobj.yaml", 5, nulls) == (sub, reuse)
    sub, _ = score_sub_planner("adajepa_plan_cem_pushobj.yaml", 5,
                               {"horizon": 100, "horizon_schedule": [100, 75, 50, 25]})
    assert sub["horizon"] == 20 and sub["horizon_schedule"] == [20, 15, 10, 5]
    assert score_sub_planner("adajepa_plan_cem_pushobj.yaml", 5, {"dns_k": 3})[0]["dns_k"] == 3
    with pytest.raises(ValueError):
        score_sub_planner("adajepa_plan_cem_pushobj.yaml", 5, {"horizons": 100})
    with pytest.raises(ValueError):
        score_sub_planner("adajepa_plan_cem_pushobj.yaml", 5, {"horizon": 102})


def test_policies_without_cem_refuse_its_settings():
    RandomPolicy(preprocessor=None, frameskip=5, action_dim=A, seed=0, cem={"dns_k": None})
    with pytest.raises(ValueError, match="contact plays without CEM"):
        ContactPolicy(seed=0, approach_speed=1, push_speed=1, push_len=[1, 2], lateral=1,
                      wall_margin=1, cem={"dns_k": 3})
    with pytest.raises(ValueError, match="random plays without CEM"):
        RandomPolicy(preprocessor=None, frameskip=5, action_dim=A, seed=0, cem={"dns_k": 3})
