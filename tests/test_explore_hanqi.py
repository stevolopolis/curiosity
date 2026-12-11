"""GoalPhasePolicy's phases (online/explore_hanqi.py) with stubs for the env, the goal CEM, the
novelty plan and the contact policy: which chunks plan toward a goal, that goals end at
go_chunks or once reached, that local goals refill the explore phase while frontier goals hand
it to novelty, and that frontier goals are seen states among the most novel."""

import numpy as np
import pytest
import torch

from online.explore_hanqi import GoalPhasePolicy


class _Contact:
    def set_task(self, task):
        pass

    def act(self, env, obs):
        return np.full(2, -1.0, dtype=np.float32)


class _Goal:
    def __init__(self):
        self.tasks = 0

    def set_task(self, task):
        self.tasks += 1

    def act(self, env, obs):
        return np.full(2, 2.0, dtype=np.float32)


class _Pre:
    def denormalize_actions(self, a):
        return a


class _Env:
    """A 1-object state [ax, ay, x, y, angle, vx, vy]; reached when `reach` says so."""

    def __init__(self):
        self.t, self.reach = 0, lambda goal, t: False

    def _get_obs(self):
        return np.array([self.t, 0, 100 + self.t, 100, 0, 0, 0], np.float32)

    def eval_state(self, goal, cur):
        return {"success": self.reach(goal, self.t)}


def _policy(goals, go_chunks, explore=6, contact=4, frameskip=2, k=2):
    p = object.__new__(GoalPhasePolicy)
    p.preprocessor, p.frameskip, p.arena_clip, p.max_action = _Pre(), frameskip, False, None
    p._queue, p._project = [], None
    p.contact, p.goal, p.device = _Contact(), _Goal(), "cpu"
    p._frames, p._latents, p._memo = None, None, None
    p.explore_chunks, p.contact_chunks, p.contact_first = explore, contact, False
    p._steps, p.in_contact, p.k = 0, False, k
    p.goals, p.go_chunks, p.top_n, p.frontier_space = goals, go_chunks, 3, "wm"
    p.radius, p.max_turn, p.agent_radius, p.movers = 100.0, 0.5, -70.0, 1
    p._goal_rng = np.random.default_rng(0)
    p._render, p._world, p._bodies = (lambda s: {"visual": np.zeros((4, 4, 3), np.uint8)}), None, []
    p._states, p._goal, p._goal_chunks = [], None, 0
    p._dino = p._dino_feats = None
    p.mode, p.counts = None, {"goals": 0, "reached": 0, "no_goal": 0}
    p._local = lambda: np.zeros(7, np.float32)  # always a goal

    def plan(obs):  # NoveltyPolicy._plan's frame handling, without the encoder or CEM
        f = torch.as_tensor(obs["visual"])[None]
        p._frames = f if p._frames is None else torch.cat([p._frames, f])
        return torch.ones(1, 1, 2 * frameskip)

    p._plan = plan
    # the memory's features: frame i at i**2, so the later frames lie farthest apart
    p._encode_memory = lambda: p._frames.flatten(1).float()[:, :1] ** 2
    return p


def _run(p, env, chunks):
    kinds = []
    for c in range(chunks):
        env.t = c
        for j in range(p.frameskip):
            obs = {"visual": np.full((4, 4, 3), c, dtype=np.uint8)}
            a = p.act(env, obs)
            if j == 0:
                kinds.append({-1.0: "c", 2.0: "g", 1.0: "n"}[float(a[0])])
    return "".join(kinds)


def test_local_goals_fill_the_explore_phase():
    p, env = _policy("local", go_chunks=4), _Env()
    assert _run(p, env, 20) == "ggggggcccc" * 2
    assert p.goal.tasks == 4  # each explore phase: a goal of 4 chunks, then a new one
    assert len(p._frames) == len(p._states) == 20  # every chunk start joins the memory once


def test_reached_goal_ends_early():
    p, env = _policy("local", go_chunks=4), _Env()
    env.reach = lambda goal, t: t in (2, 4)
    _run(p, env, 10)
    assert p.counts["reached"] == 2
    assert p.goal.tasks == 3  # chunks 0-1, 2-3, 4-5


def test_frontier_goal_then_novelty():
    p, env = _policy("frontier", go_chunks=2), _Env()
    kinds = _run(p, env, 20)
    # the first explore phase: memory too small, novelty; the second: 2 goal chunks, then novelty
    assert kinds[:10] == "nnnnnncccc" and kinds[10:] == "ggnnnncccc"
    assert p.counts["goals"] == 1


def test_frontier_goal_is_a_novel_seen_state():
    p, env = _policy("frontier", go_chunks=2), _Env()
    _run(p, env, 10)
    p._states.append(env._get_obs())  # the next chunk start, its frame not in yet
    picks = {float(p._frontier()[0]) for _ in range(30)}
    assert picks <= {7.0, 8.0, 9.0} and picks  # the 3 states farthest from the rest (top_n 3)


@pytest.mark.parametrize("goals,missing", [("local", "_render"), ("frontier", "_render"), ("local", "_bodies")])
def test_missing_render_or_world_raises(goals, missing):
    # 2026-12-10: full runs without online_train.py's render/world fell back to novelty silently
    p, env = _policy(goals, go_chunks=2), _Env()
    setattr(p, missing, None)
    with pytest.raises(RuntimeError, match="render"):
        _run(p, env, 20)


@pytest.mark.parametrize("bad", [dict(goals="x"), dict(frontier_space="x"), dict(go_chunks=0)])
def test_rejects_bad_settings(bad):
    kw = dict(goals="local", go_chunks=2, frontier_space="wm", **{})
    kw.update(bad)
    with pytest.raises(ValueError):
        GoalPhasePolicy(**kw)
