"""The explorers' scores in their prior work's forms (online/explorers/curiosity.py, novelty.py,
ngu.py).
- prederror's target and disagree_ensemble's variance read the visual dims alone: an offset on
  the predictions' proprio dims leaves them as they were; one on the visual dims does not.
- novelty_urlb's bonus is URLB's APT, log(1 + the mean distance to the k nearest latents), on
  points on a line, where Proto-RL's k-th distance differs.
- Its batch: min(knn_batch, n) distinct memory frames, drawn at each add from the memory's own
  generator seeded by the run's seed: the same seed draws the same, the global RNG is untouched.
  One draw per chunk start, and every score of the chunk (its map, each CEM iteration) reads that
  draw's latents; the NGU arms' memories draw as novelty_urlb's does, the warm-up's chunk starts
  joining them.
- NGU's modulator: the errors' running mean and sample std, alpha = 1 + (err - mean) / std, 1
  before two errors or at std 0, its factor clipped to [1, 5]. Each NGU arm's score is the bonus
  of the next token times that factor of its error, and its stats are the real transitions'.
- Where alpha <= 1 everywhere, each NGU arm plans novelty_urlb's plan, bit for bit.
- disagree_ensemble_p2e_lr: the members' optimizers, of the update's class, take member_lr; null
  keeps the update's predictor lr.
- prederror_no_action: the head reads one frame's visual dims, the frame the transition arrived
  at, and regresses that transition's error, prederror's target; CEM sums e over the predicted
  frames 1..T, not the real start frame.
The world model is test_score_map's tiny VWorldModel on the CPU, in eval mode as the loop runs it.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from online.explorers.curiosity import EnsembleDisagreePolicy, PredErrorPolicy
from online.explorers.ngu import NoveltyDisagreePolicy, NoveltyPredErrorPolicy, _Modulator
from online.explorers.novelty import NoveltyURLBPolicy, _APTMemory, _Memory
from online.updaters import FullFinetuner
from online.trajectory import CEMRecorder
from tests.test_contact_warmup import N, _Contact
from tests.test_score_map import EMB, FRAMESKIP, SIDE, _env, _obs, _preprocessor, _wm

PROPRIO = slice(EMB, EMB + 10)  # a token's proprio dims; its visual dims are the first EMB
NGU = [NoveltyPredErrorPolicy, NoveltyDisagreePolicy]
STATS = ["modulator", "modulator_mean", "modulator_std"]


class _Offset(nn.Module):
    """inner's output with offset added to the dims dims of every token."""

    def __init__(self, inner, dims, offset):
        super().__init__()
        self.inner, self.dims, self.offset = inner, dims, offset

    def forward(self, x):
        out = self.inner(x).clone()
        out[..., self.dims] += self.offset
        return out


def _policy(cls, warmup=0, **kwargs):
    """cls as online_train.py builds it, on a fresh tiny world model (seed 0), no cap nor clip."""
    torch.manual_seed(0)
    extra = {"k": 12, "knn_batch": 1024} if cls in (NoveltyURLBPolicy, *NGU) else {}
    if issubclass(cls, PredErrorPolicy):
        extra.update(hidden=16, replay_size=2000, train_steps=1, batch_size=256, lr=1e-3)
    if issubclass(cls, EnsembleDisagreePolicy):
        extra.update(n_members=3)
    return cls(wm=_wm(), preprocessor=_preprocessor(), frameskip=FRAMESKIP,
               action_dim=2 * FRAMESKIP, seed=0, plan_cfg="adajepa_plan_cem_pushobj.yaml",
               warmup=warmup, contact={"_target_": "types.SimpleNamespace"},
               **{**extra, **kwargs})


def _frame(i):
    """Frame i: distinct for each i < 65536."""
    visual = np.zeros((SIDE, SIDE, 3), np.uint8)
    visual[0, 0, :2] = i % 256, i // 256
    return {"visual": visual}


def _chunks(policy, n):
    """n chunks of the policy, each env action moving the agent 100 px per unit: per chunk,
    observe's stats (with an empty buffer for policies that read it: no window)."""
    pos, stats = np.array([256.0, 256.0]), []
    for _ in range(n):
        for _ in range(FRAMESKIP):
            action = policy.act(None, _obs(pos, (0.0, 0.0)))  # no arena clip nor cap
            pos = np.clip(pos + 100 * action, 0, 511)
        stats.append(policy.observe([None], [None]) if isinstance(policy, PredErrorPolicy)
                     else {})
    return stats


@pytest.mark.parametrize("dims, same", [(PROPRIO, True), (slice(0, EMB), False)])
def test_prederror_target_reads_the_visual_dims_alone(dims, same):
    policy = _policy(PredErrorPolicy)
    _chunks(policy, 6)
    idx = torch.arange(policy._replay_len())

    def targets():
        policy._tokens = policy._encode_store()
        return policy._batch(idx)[1]

    before = targets()
    policy.wm.predictor = _Offset(policy.wm.predictor, dims, 3.0)
    assert torch.equal(targets(), before) == same


@pytest.mark.parametrize("dims, same", [(PROPRIO, True), (slice(0, EMB), False)])
def test_ensemble_variance_reads_the_visual_dims_alone(dims, same):
    policy = _policy(EnsembleDisagreePolicy)
    window = torch.randn(4, 3, 1, EMB + 20, generator=torch.Generator().manual_seed(0))
    before = policy._disagreement(window)
    policy.members = nn.ModuleList(_Offset(m, dims, float(i)) for i, m in
                                   enumerate(policy.members))
    assert torch.equal(policy._disagreement(window), before) == same


def _line(n):
    """n latents on a line, at 0, 1, ..., n - 1 along the first dim: (n, EMB)."""
    latents = torch.zeros(n, EMB)
    latents[:, 0] = torch.arange(n, dtype=torch.float32)
    return latents


@pytest.mark.parametrize("n, mean, kth", [(20, 3.0, 5.5), (5, 1.2, 2.0)])  # 12 of 20; all 5
def test_urlb_bonus_is_log_one_plus_the_mean_knn_distance(n, mean, kth):
    memory = _APTMemory(_wm(), _preprocessor(), 1024, seed=0)
    memory.latents = _line(n)
    z = torch.zeros(2, 3, EMB)
    z[..., 0] = (n - 1) / 2  # the line's middle: distances 0.5, 0.5, 1.5, 1.5, ... (20);
    bonus = memory.novelty(z, 12)  # 0, 1, 1, 2, 2 (5)
    assert bonus.shape == (2, 3)
    assert torch.allclose(bonus, torch.full((2, 3), math.log(1 + mean)))
    proto = _Memory(_wm(), _preprocessor())  # Proto-RL's form: the 12th distance
    proto.latents = _line(n)
    assert torch.allclose(proto.novelty(z, 12), torch.full((2, 3), kth))


def _spy(memory):
    """Record each _draw's frames in memory.drawn."""
    draw, memory.drawn = memory._draw, []

    def spied():
        memory.drawn.append(draw())
        return memory.drawn[-1]

    memory._draw = spied
    return memory


def test_the_batch_holds_min_batch_n_distinct_frames():
    memory = _spy(_APTMemory(_wm(), _preprocessor(), 1024, seed=0))
    for i in range(10):
        memory.add(_frame(i))
        idx = memory.drawn[-1]
        assert len(idx) == len(memory.latents) == i + 1 == len(set(idx.tolist()))  # all
    memory.frames = torch.stack([torch.as_tensor(_frame(i)["visual"]) for i in range(1029)])
    memory.add(_frame(1029))
    idx = memory.drawn[-1]
    assert len(memory.frames) == 1030  # the memory keeps every frame
    assert len(idx) == len(memory.latents) == 1024 == len(set(idx.tolist()))
    assert idx.max() < 1030
    expected = memory._encode(idx.sort().values)  # the drawn frames' latents
    assert torch.allclose(memory.latents[idx.argsort()], expected, atol=1e-6)


def test_the_same_seed_draws_the_same_from_its_own_generator():
    draws = []
    for seed in (0, 0, 1):
        memory = _spy(_APTMemory(_wm(), _preprocessor(), 16, seed=seed))
        rng = torch.get_rng_state()
        for i in range(40):
            memory.add(_frame(i))
        assert torch.equal(torch.get_rng_state(), rng)  # the global RNG untouched
        draws.append(torch.cat(memory.drawn))
    assert torch.equal(draws[0], draws[1]) and not torch.equal(draws[0], draws[2])


@pytest.mark.parametrize("cls", [NoveltyURLBPolicy, *NGU])
def test_one_draw_per_chunk_feeds_every_score_of_the_chunk(cls):
    policy = _policy(cls)
    policy._real = None  # no true map: it runs env copies, which this env has none of
    memory = _spy(policy._memory)
    assert type(memory) is _APTMemory and memory.batch == 1024
    nearest, read = memory._nearest, []

    def spied(z, k):
        read.append(memory.latents)
        return nearest(z, k)

    memory._nearest = spied
    env = _env((256.0, 256.0), (0.0, 0.0))
    obs = _obs((256.0, 256.0), (0.0, 0.0))
    policy.cem.recorder = CEMRecorder(env, _preprocessor(), FRAMESKIP,
                                      lambda: (1, obs["proprio"][None]), clip=False,
                                      probe=lambda step: True)  # a probe row: its map
    latents = []
    for i in range(3):
        read.clear()
        start = _obs((100.0 + 100 * i, 256.0), (0.0, 0.0))
        policy._start_chunk(start)  # as _next_step does: the frame joins the memory, one draw
        policy._plan(start)
        assert len(memory.drawn) == i + 1  # one draw at this chunk start
        assert len(read) > policy.cem.opt_steps  # the map's batches, each CEM iteration
        assert all(r is memory.latents for r in read)  # all read the chunk's draw
        latents.append(memory.latents)
    assert latents[0] is not latents[1]
    urlb = _spy(_policy(NoveltyURLBPolicy)._memory)  # novelty_urlb's draws on the same frames
    for frame in memory.frames:
        urlb.add({"visual": frame.numpy()})
    assert all(torch.equal(a, b) for a, b in zip(urlb.drawn, memory.drawn))


@pytest.mark.parametrize("cls", NGU)
def test_the_warm_up_fills_the_ngu_memory(cls):
    policy = _policy(cls, warmup=N)
    policy.contact = _Contact()
    pos, starts = np.array([256.0, 256.0]), []
    for step in range(N * FRAMESKIP + 1):  # N warm-up chunks, then the first planned step
        obs = _obs(pos, (0.0, 0.0))
        if step % FRAMESKIP == 0:
            starts.append(obs["visual"])
        pos = np.clip(pos + 100 * policy.act(None, obs), 0, 511)
    assert len(policy._memory.frames) == N + 1  # the warm-up's chunk starts, then the current
    assert torch.equal(policy._memory.frames, torch.as_tensor(np.stack(starts)))


def test_the_modulator_is_ngus():
    modulator = _Modulator()
    q = torch.tensor([0.0, 0.3, 1.0, 9.0])
    errors = [0.3, 0.1, 0.7, 0.2, 2.5]
    for i, e in enumerate(errors):
        if i < 2:
            assert torch.equal(modulator.alpha(q), torch.ones(4))  # no statistic yet
        modulator.add(torch.tensor(e))
    mean, std = np.mean(errors), np.std(errors, ddof=1)
    assert np.allclose([float(modulator.mean), float(modulator.std())], [mean, std])
    alpha = 1 + (q.double().numpy() - mean) / std
    assert np.allclose(modulator.alpha(q).numpy(), alpha)
    assert alpha.min() < 1 and alpha.max() > 5  # both clips bite
    assert np.allclose(modulator.scale(q).numpy(), np.clip(alpha, 1, 5))
    flat = _Modulator()
    for _ in range(3):
        flat.add(torch.tensor(0.5))
    assert torch.equal(flat.alpha(q), torch.ones(4))  # std 0


def _modulated(modulator, errors):
    """modulator after the errors, and NGU's factor of err as the arms apply it, by hand."""
    for e in errors:
        modulator.add(torch.tensor(e))
    mean, std = np.mean(errors), np.std(errors, ddof=1)
    return lambda err: ((1 + (err.double() - mean) / std).clamp(1, 5)).float()


def _spread(policy, err):
    """policy's modulator after err's quartiles: NGU's factor of err, by hand, 1 below its
    median, above 1 over it."""
    quartiles = np.quantile(err.numpy(), [0.25, 0.5, 0.75]).tolist()
    factor = _modulated(policy._modulator, quartiles)
    assert (factor(err) > 1).any() and (factor(err) == 1).any()
    return factor


def _knn_bonus(latents, z, k=12):
    """URLB's bonus by hand: log(1 + the mean of the k smallest distances), (...)."""
    dist = ((z[..., None, :] - latents) ** 2).sum(-1).sqrt()
    return dist.sort(dim=-1).values[..., :k].mean(-1).log1p()


def _filled(cls):
    """cls with 30 frames in its memory."""
    policy = _policy(cls)
    for i in range(30):
        policy._memory.add(_frame(37 * i))
    return policy


def test_novelty_prederror_scores_the_bonus_times_ngus_factor():
    policy = _filled(NoveltyPredErrorPolicy)
    g = torch.Generator().manual_seed(0)
    z, a = torch.randn(7, 6, EMB, generator=g), torch.randn(7, 5, 2 * FRAMESKIP, generator=g)
    with torch.no_grad():
        err = policy.heads[0](torch.cat([z[:, :-1], a], -1))[..., 0].exp()  # the raw estimate
        factor = _spread(policy, err)
        expected = _knn_bonus(policy._memory.latents, z[:, 1:]) * factor(err)
        assert torch.allclose(policy._score(z, a), expected, rtol=1e-5)


def test_novelty_disagree_scores_the_bonus_times_ngus_factor():
    policy = _filled(NoveltyDisagreePolicy)
    z = torch.randn(7, 7, 1, EMB + 20, generator=torch.Generator().manual_seed(0))
    n, horizon = policy.wm.num_hist, 5
    variance = []
    with torch.no_grad():
        for t in range(2, 7):  # the last 5 tokens, each from the up to num_hist before it
            preds = [policy.wm.predict(z[:, max(t - n, 0):t], m)[:, -1, 0, :EMB]
                     for m in policy.members]
            variance.append(torch.stack(preds).var(dim=0).mean(-1))
        err = torch.stack(variance, 1)
        factor = _spread(policy, err)
        expected = _knn_bonus(policy._memory.latents, z[:, -horizon:, 0, :EMB]) * factor(err)
        assert torch.allclose(policy._score(z, horizon), expected, rtol=1e-5)


def test_novelty_prederror_stats_are_the_real_transitions_errors():
    policy = _policy(NoveltyPredErrorPolicy)
    trained, errors = 0, []
    pos = np.array([256.0, 256.0])
    for _ in range(6):
        for _ in range(FRAMESKIP):
            action = policy.act(None, _obs(pos, (0.0, 0.0)))
            pos = np.clip(pos + 100 * action, 0, 511)
        if policy._stats is not None:  # trained at this chunk's start: its newest transition
            trained += 1
            policy._tokens = policy._encode_store()
            errors.append(float(policy._batch(torch.tensor([policy._replay_len() - 1]))[1].exp()))
            policy._tokens = None
        stats = policy.observe([None], [None])
        if not trained:
            assert set(stats) == {"policy/prederror/log_z_loss"}
            continue
        assert {"policy/prederror/log_z_loss", "policy/prederror/head_loss"} < set(stats)
        mean, std = np.mean(errors), np.std(errors, ddof=1) if len(errors) > 1 else math.nan
        alpha = 1 + (errors[-1] - mean) / std if len(errors) > 1 else 1.0
        got = [stats[f"policy/novelty_prederror/{k}"] for k in STATS]
        assert np.allclose(got, [alpha, mean, std], rtol=1e-5, equal_nan=True)
    assert trained == 5


def _buffer(g, chunks):
    """A loop buffer of chunks segments: per segment, 2 frames transformed as the loop's buffer
    holds them, and the model action between them."""
    obs = [{"visual": torch.rand(1, 2, 3, SIDE, SIDE, generator=g),
            "proprio": torch.randn(1, 2, 4, generator=g)} for _ in range(chunks)]
    return obs, [torch.randn(1, 1, 2 * FRAMESKIP, generator=g) for _ in range(chunks)]


def test_novelty_disagree_stats_are_the_newest_real_transitions_variance():
    policy = _policy(NoveltyDisagreePolicy)
    g, errors = torch.Generator().manual_seed(0), []
    for chunks in (1, 2, 4, 3):
        obs_buffer, act_buffer = _buffer(g, chunks)
        n = min(chunks, policy.wm.num_hist)  # the window's chunk starts
        starts = {k: torch.cat([o[k][:, :1] for o in obs_buffer[-n:]], 1) for k in obs_buffer[0]}
        z = policy.wm.encode(starts, torch.cat(act_buffer[-n:], 1))
        preds = [policy.wm.predict(z, m)[:, -1, 0, :EMB] for m in policy.members]
        errors.append(float(torch.stack(preds).var(dim=0).mean()))
        stats = policy.observe(obs_buffer, act_buffer)
        mean, std = np.mean(errors), np.std(errors, ddof=1) if len(errors) > 1 else math.nan
        alpha = 1 + (errors[-1] - mean) / std if len(errors) > 1 else 1.0
        got = [stats[f"policy/novelty_disagree/{k}"] for k in STATS]
        assert np.allclose(got, [alpha, mean, std], rtol=1e-5, equal_nan=True)
    assert policy.observe([], []) == {} and policy._modulator.n == 4  # a put-back: none


@pytest.mark.parametrize("cls", NGU)
def test_ngu_plans_novelty_urlbs_plan_where_alpha_is_at_most_one(cls):
    plans = []
    for arm in (NoveltyURLBPolicy, cls):
        policy = _policy(arm)
        if arm is cls:  # alpha < 1 at any error the tiny model makes
            _modulated(policy._modulator, [1e6, 2e6])
        torch.manual_seed(1)  # CEM's draws
        start = _obs((100.0, 300.0), (0.0, 0.0))
        policy._start_chunk(start)  # as _next_step does: the frame joins the memory
        plans.append(policy._plan(start))
    assert torch.equal(plans[0], plans[1])


@pytest.mark.parametrize("member_lr, lr", [(6e-4, 6e-4), (None, 5e-6)])
def test_the_members_train_at_member_lr(member_lr, lr):
    policy = _policy(EnsembleDisagreePolicy, member_lr=member_lr)
    trainer = FullFinetuner(policy.wm, 5e-6, 1e-7, 5e-6, persistent_optimizer=True)
    g = torch.Generator().manual_seed(0)
    obs = {"visual": torch.rand(1, 5, 3, SIDE, SIDE, generator=g),
           "proprio": torch.randn(1, 5, 4, generator=g)}
    before = [p.clone() for p in policy.members[0].parameters()]
    policy.update(trainer, [obs], [torch.randn(1, 4, 2 * FRAMESKIP, generator=g)])
    assert [type(o) for o in policy._optimizers] == [torch.optim.AdamW] * 3  # the update's class
    assert all(o.param_groups[0]["lr"] == lr for o in policy._optimizers)
    assert any(not torch.equal(p, q) for p, q in zip(policy.members[0].parameters(), before))


def test_the_no_action_head_reads_the_frame_the_transition_arrived_at():
    policy = _policy(PredErrorPolicy, action_input=False)
    assert policy.heads[0][0].in_features == EMB  # one frame's visual dims, no action
    _chunks(policy, 6)
    with_action = _policy(PredErrorPolicy)  # the same world model, prederror's head
    for k in ("_store", "_end", "_len"):
        setattr(with_action, k, getattr(policy, k))
    idx = torch.arange(policy._replay_len())
    policy._tokens = with_action._tokens = policy._encode_store()
    (x, y), (x_a, y_a) = policy._batch(idx), with_action._batch(idx)
    assert torch.equal(y, y_a)  # prederror's target: the transition's log error
    assert torch.equal(x, policy._tokens[policy._end, 0, :EMB])  # the frame it arrived at
    assert not torch.equal(x, x_a[:, :EMB])  # not the frame it left


def test_the_no_action_cem_sums_e_over_the_predicted_frames():
    policy = _policy(PredErrorPolicy, action_input=False)
    g = torch.Generator().manual_seed(0)
    z, a = torch.randn(7, 6, EMB, generator=g), torch.randn(7, 5, 2 * FRAMESKIP, generator=g)
    with torch.no_grad():
        score = policy._score(z, a)
        assert torch.equal(score, policy.heads[0](z[:, 1:])[..., 0])  # frames 1..T
        moved = z.clone()
        moved[:, 0] += 1  # the real start frame
        assert torch.equal(policy._score(moved, a), score)
