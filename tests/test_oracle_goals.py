"""The oracle goals: online/collect_oracle_goals.py's kinds, goal bounds, teleport pairs,
halves, acceptance and tags, and online_eval.py's goal_set (the standard's checks of the part are
in test_environment.py).

usage (repo root, ts env, CPU): python -m pytest tests
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

import online_eval
from env.pusht.pusht_env import marker_box
from env.pusht.pusht_wrapper import PushTWrapper
from online.collect import _pose_xy
from online import collect_oracle_goals as C
from online.environment import (
    ENV_DIR, block_polygons, check_state, load, stage_world, validate, write,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = OmegaConf.load(ENV_DIR.parent / "train.yaml")
MODEL_CFG = {  # the released model's hydra.yaml, the part _planner and online_eval.py read
    "frameskip": 5,
    "num_action_repeat": 1,
    "env": {
        "name": "pushobj",
        "args": [],
        "kwargs": {"with_velocity": True, "with_target": True},
        "dataset": {"transform": {"_target_": "datasets.img_transforms.default_transform",
                                  "img_size": 224}},
    },
}
DRAWS = 200  # goals drawn per kind
TOL = 1e-3  # px, rad: float32 round-off of a state's numbers


def _world(name):
    cfg = OmegaConf.load(ENV_DIR / f"{name}.yaml")
    world = stage_world(cfg, 0)
    bodies = [unary_union([Polygon(p) for p in block_polygons(o)]) for o in world["objects"]]
    return cfg, world, bodies


def _turn(a, b):
    return abs((b - a + np.pi) % (2 * np.pi) - np.pi)


def _model(tmp_path):
    (tmp_path / "model").mkdir(exist_ok=True)
    OmegaConf.save(OmegaConf.create(MODEL_CFG), tmp_path / "model" / "hydra.yaml")
    return tmp_path / "model"


def test_the_kinds_split_150_pairs_over_the_moved_objects():
    """square: 150 pairs move the block; square_circle: 63 the square alone, 62 the circle alone
    (125 with one object fixed), 25 both; square_teleport: 100 move the block, 50 are teleport
    pairs."""
    assert C._kinds(1) == [{"moved": [0], "n": 150}]
    assert C._kinds(1, True) == [{"moved": [0], "n": 100},
                                 {"moved": [0], "n": 50, "teleport": True}]
    assert C._kinds(2) == [{"moved": [0], "n": 63}, {"moved": [1], "n": 62},
                           {"moved": [0, 1], "n": 25}]


@pytest.mark.parametrize("name", ["square", "square_circle"])
def test_a_goal_keeps_its_bounds(name):
    """Each kind's goals: a moved object shifted at most R px, a square turned at most THETA, a
    circle not turned, and each outside eval_state's tolerance of its start pose; the agent at
    rest within R_AGENT px of a moved object's centre, at the start and at the goal; both states
    pass check_state, and no start meets its goal. The draws fill the bounds (over 0.9 of each),
    so the bounds are not met by moving less. When two objects move, the agent starts near
    either and ends near either, all four ways."""
    cfg, world, bodies = _world(name)
    env = PushTWrapper(with_velocity=True)
    env.update_env(world)
    rng = np.random.default_rng(0)
    shifts, turns, agents, picks = [], [], [], set()
    for kind in C._kinds(len(world["objects"])):
        for _ in range(DRAWS):
            start, goal = C._pair(rng, bodies, world["objects"], kind["moved"], [])
            for i in kind["moved"]:
                xy, a = slice(2 + 3 * i, 4 + 3 * i), 4 + 3 * i
                shifts.append(np.linalg.norm(goal[xy] - start[xy]))
                turn = _turn(start[a], goal[a])
                if world["objects"][i]["shape"] == "circle":
                    assert turn == 0
                else:
                    turns.append(turn)
                alone = start.copy()  # the start, object i alone at its goal pose
                alone[2 + 3 * i : 5 + 3 * i] = goal[2 + 3 * i : 5 + 3 * i]
                assert not env.eval_state(alone, start)["success"]
            gaps = np.array([[np.linalg.norm(s[:2] - s[2 + 3 * i : 4 + 3 * i])
                              for i in kind["moved"]] for s in (start, goal)])
            agents.append(gaps.min(1))  # the agent to its nearest moved object: start, goal
            if len(kind["moved"]) == 2 and ((gaps <= C.R_AGENT + TOL).sum(1) == 1).all():
                picks.add(tuple(gaps.argmin(1).tolist()))  # the one object near: start, goal
            assert np.array_equal(goal[-2:], [0, 0]) and np.array_equal(start[-2:], [0, 0])
            check_state(env, cfg, "start", start)
            check_state(env, cfg, "goal", goal)
            assert not env.eval_state(goal, start)["success"]
    assert C.R * 0.9 < max(shifts) <= C.R + TOL
    assert 0.15 < np.mean(np.array(shifts) < C.R / 2) < 0.38  # a quarter, uniform in the disk
    assert C.THETA * 0.9 < max(turns) <= C.THETA + TOL
    assert (C.R_AGENT * 0.9 < np.max(agents, 0)).all()
    assert (np.max(agents, 0) <= C.R_AGENT + TOL).all()
    assert picks == ({(0, 0), (0, 1), (1, 0), (1, 1)} if name == "square_circle" else set())


def test_a_teleport_pair_follows_its_recipe():
    """square_teleport's teleport pairs, by TELEPORT: the block starts within start_r px of the
    marker and off its square, the agent 15 to 40 px from its footprint and within the cone of
    the ray from the marker through it; at the goal the block lies within goal_r px of `to`,
    turned within `turn`, the agent 15 to 40 px from its footprint, on any side (some over 150
    deg from that ray); both states pass check_state. The draws fill the bounds (over 0.9 of
    each)."""
    cfg, world, (body,) = _world("square_teleport")
    env = PushTWrapper(with_velocity=True)
    env.update_env(world)
    marker, to = np.array(world["teleport"]["marker"]), np.array(world["teleport"]["to"])
    rng, recipe = np.random.default_rng(0), C.TELEPORT
    assert recipe == {"start_r": 100.0, "agent": [15.0, 40.0], "cone": 60.0, "goal_r": 10.0,
                      "turn": 10.0}  # PR #107's tight-behind
    starts, ends, turns, gaps, cones, sides = [], [], [], [], [], []
    for _ in range(DRAWS):
        start, goal = C._teleport_pair(rng, body, world["objects"][0], world["teleport"])
        feet = [Polygon(_pose_xy(body, *state[2:5])) for state in (start, goal)]
        assert not feet[0].intersects(marker_box(marker))
        starts.append(np.linalg.norm(start[2:4] - marker))
        ends.append(np.linalg.norm(goal[2:4] - to))
        turns.append(np.degrees(_turn(start[4], goal[4])))
        gaps.append([foot.distance(Point(state[:2])) for foot, state in zip(feet, (start, goal))])
        ray = start[2:4] - marker
        for state, angles in ((start, cones), (goal, sides)):  # the agent as its block sees it
            v = state[:2] - state[2:4]
            angles.append(np.degrees(np.arccos(ray @ v / np.linalg.norm(ray) / np.linalg.norm(v))))
        check_state(env, cfg, "start", start)
        check_state(env, cfg, "goal", goal)
    for values, bound in ((starts, recipe["start_r"]), (ends, recipe["goal_r"]),
                          (turns, recipe["turn"]), (cones, recipe["cone"]),
                          (np.max(gaps, 1), recipe["agent"][1])):
        assert bound * 0.9 < max(values) <= bound + 0.01  # px, deg: float32 round-off
    assert np.min(gaps) >= recipe["agent"][0] - 0.01 and max(sides) > 150


def test_a_rest_float32_moves_off_is_drawn_again(monkeypatch):
    """A rest whose float32 poses no longer fit (round-off at a margin; here the block through
    a wall) is drawn again: no agent is drawn about it."""
    _, world, bodies = _world("square")
    rest, near, rests = C._rest, C._near, []

    def _off_first(bodies, rng, keep_off):
        rests.append(rest(bodies, rng, keep_off))
        if len(rests) == 1:
            rests[0][2] = 0
        return rests[-1]

    def _near(rng, centre):
        assert len(rests) == 2, "the agent drawn about a rest that does not fit"
        return near(rng, centre)

    monkeypatch.setattr(C, "_rest", _off_first)
    monkeypatch.setattr(C, "_near", _near)
    start, _ = C._pair(np.random.default_rng(0), bodies, world["objects"], [0], [])
    assert np.array_equal(start[2:], rests[1][2:])


def test_a_fixed_object_keeps_its_start_pose():
    """In square_circle, an object outside the kind's moved set has its goal pose bit for bit its
    start's."""
    _, world, bodies = _world("square_circle")
    rng = np.random.default_rng(1)
    for moved, fixed in (([0], 1), ([1], 0)):
        for _ in range(DRAWS):
            start, goal = C._pair(rng, bodies, world["objects"], moved, [])
            pose = slice(2 + 3 * fixed, 5 + 3 * fixed)
            assert np.array_equal(goal[pose], start[pose])


def test_a_pair_is_kept_when_eval_state_meets_it_within_16_replans(tmp_path):
    """The oracle's batch (a small CEM): a goal the agent reaches by moving alone is reached at a
    replan r > 0, its rows' reached flags eval_state's at each replan's end ([False] * r +
    [True]) and its play (r + 1) replans long; a goal far off is never reached, its play REPLANS
    replans (80 env steps) long."""
    mpc, make, _ = C._planner(_model(tmp_path), 2)
    mpc.num_samples, mpc.opt_steps, mpc.topk = 20, 2, 5  # a small CEM: the test is the loop's
    world = {"objects": [{"shape": "square"}]}
    start = np.array([100, 100, 350, 350, 0, 0, 0], np.float32)
    near = np.array([250, 100, 350, 350, 0, 0, 0], np.float32)  # the agent 150 px on
    far = np.array([150, 300, 200, 300, np.pi / 4, 0, 0], np.float32)  # the block moved, turned
    hits, actions, finals = C._attempt(mpc, make, world, [(start, near), (start, far)], 0)
    env = make()
    env.update_env(world)
    rows, margin = C._rows(env, start, near, actions[0], finals[0], 5, 0, 0)
    assert hits[0] is not None and hits[0] > 0
    assert [r["reached"] for r in rows] == [False] * hits[0] + [True]
    assert margin < 0 and actions[0].shape == ((hits[0] + 1) * 5, 2)
    assert hits[1] is None and actions[1].shape == (C.REPLANS * 5, 2) == (80, 2)
    hits, actions, _ = C._attempt(mpc, make, world, [(start, far)], 0, 5)  # the short set's
    assert hits[0] is None and actions[0].shape == (25, 2)


REACHED = []  # the starts of the pairs the faked oracle reached
CEM = {}  # the CEM seed of each batch the faked oracle played, by its first pair's start


BARE = []  # the CEM seeds of the faked oracle's calls in square_teleport without its teleport
BUDGETS = []  # per batch of the faked oracle: (its world has a teleport, the replans given)


def _at_rest(make, world, pairs, replans=1):
    """Each pair's play with the agent at rest for the replans: the actions and final states."""
    env = make()
    env.update_env(world)
    actions = [np.zeros((5 * replans, 2), np.float32) for _ in pairs]  # relative: the agent stays
    return actions, [env.rollout(0, start, a)[1][-1] for (start, _), a in zip(pairs, actions)]


def _fake_attempt(mpc, make, world, pairs, cem_seed, replans):
    """The oracle's batch, faked: two pairs of every three reached at their first replan (34 of a
    part's 50), each play the agent at rest for one replan. A batch played again comes with
    the CEM seed it came with before. BUDGETS takes the replans each batch was given."""
    assert CEM.setdefault(pairs[0][0].tobytes(), cem_seed) == cem_seed
    BUDGETS.append(("teleport" in world, replans))
    hits = [0 if k % 3 < 2 else None for k in range(len(pairs))]
    REACHED.extend(start.tobytes() for (start, _), hit in zip(pairs, hits) if hit is not None)
    return hits, *_at_rest(make, world, pairs)


def _fake_teleport_attempt(mpc, make, world, pairs, cem_seed, replans):
    """The oracle's batch in square_teleport, faked: with the teleport, _fake_attempt's; without
    it, the c-th such call reaches every fourth pair from pair c % 3, so a part's three calls
    leave its reached pairs 3, 7, 11, ... unreached."""
    if "teleport" in world:
        return _fake_attempt(mpc, make, world, pairs, cem_seed, replans)
    BARE.append(cem_seed)
    BUDGETS.append((False, replans))
    hits = [0 if k % 4 == (len(BARE) - 1) % 3 else None for k in range(len(pairs))]
    return hits, *_at_rest(make, world, pairs)


def test_the_tags_match_the_kept_pairs(tmp_path, monkeypatch):
    """collect, its oracle faked (34 of a part's 50 pairs reached): per stage 150 pairs, each one
    the oracle reached, in kind order (63 the square alone, 62 the circle alone, 25 both: a
    kind's first reached pairs, in part and draw order, out of two parts, the second the last
    allowed, or one; a part's file holds all 50 of its plays), each tag the objects whose
    goal pose is not their start's, no teleport; the plays' rows a replan per kept pair; written
    as environment.write writes, the file reads back, its tags ints and bools, and passes
    validate."""
    monkeypatch.setattr(C, "_attempt", _fake_attempt)
    monkeypatch.setattr(C, "MAX_PARTS", 2)  # the part that fills a kind's share is the last
    cfg, _, _ = _world("square_circle")
    mpc, make, _ = C._planner(_model(tmp_path), 2)
    stages, plays, summaries = C.collect(cfg, mpc, make, 0, tmp_path / "out", lambda line: None)
    tags = stages[0]["eval_tags"]
    assert all(pair["start"].tobytes() in REACHED for pair in stages[0]["eval"])
    assert [t["moved"] for t in tags] == [[0]] * 63 + [[1]] * 62 + [[0, 1]] * 25
    for pair, tag in zip(stages[0]["eval"], tags):
        start, goal = pair["start"], pair["goal"]
        same = [np.array_equal(start[2 + 3 * i : 5 + 3 * i], goal[2 + 3 * i : 5 + 3 * i])
                for i in (0, 1)]
        assert tag == {"moved": [i for i in (0, 1) if not same[i]], "teleport": False}
    kinds = [(k["parts"], k["tried"], k["reached"]) for k in summaries[0]["kinds"]]
    assert kinds == [(2, 100, 68), (2, 100, 68), (1, 50, 34)]
    for j, (n, at) in enumerate(((63, 0), (62, 63), (25, 125))):  # check a kind's share from `at`
        parts = [np.load(tmp_path / "out" / "parts" / f"stage0-kind{j}-part{p}.npz")
                 for p in range(kinds[j][0])]
        assert all(np.array_equal(t["episode"], np.arange(50)) for t in parts)  # a replan each
        firsts = np.concatenate([t["start"][t["success"]] for t in parts])[:n]
        assert np.array_equal(firsts, [pair["start"] for pair in stages[0]["eval"][at : at + n]])
    rows, margins = plays[0]
    assert [r["episode"] for r in rows] == list(range(150)) and len(margins) == 150
    assert summaries[0]["env_steps_to_goal"] == [5] * 150
    write(tmp_path / "oracle.json", {"stages": stages})
    back = json.loads((tmp_path / "oracle.json").read_text())["stages"][0]
    assert back["eval_tags"] == tags
    assert all(type(t["teleport"]) is bool and all(type(i) is int for i in t["moved"])
               for t in back["eval_tags"])
    cfg.oracle_long_goals = str(tmp_path / "oracle.json")  # absolute: read in place of one beside
    validate(cfg, RUN.steps, RUN.chunks_per_target)


def test_a_teleport_tag_says_no_play_without_the_teleport_reached_the_pair(tmp_path, monkeypatch):
    """collect on square_teleport, its oracle faked: a part's reached pairs are played again
    without the teleport, three CEM seeds; a pair is tagged teleport when none of the three
    reached it (every fourth of a part's reached pairs, by the fake). The 100 pairs that move
    the block keep every reached pair, tagged or not; the 50 teleport pairs, the recipe's (the
    block from near the marker to its landing), keep the tagged alone. No pair's block rests on
    the marker, at its start or its goal. The summary counts,
    per kind, the reached pairs each play without the teleport reached, and the pairs tagged;
    the file passes validate."""
    monkeypatch.setattr(C, "_attempt", _fake_teleport_attempt)
    BARE.clear()
    cfg, world, (body,) = _world("square_teleport")
    mpc, make, _ = C._planner(_model(tmp_path), 2)
    stages, plays, summaries = C.collect(cfg, mpc, make, 0, tmp_path / "out", lambda line: None)
    tags = [t["teleport"] for t in stages[0]["eval_tags"]]
    part = ([False] * 3 + [True]) * 8 + [False] * 2  # a part's 34 reached pairs
    assert tags[:100] == (part * 3)[:100] and tags[100:] == [True] * 50
    assert all(t["moved"] == [0] for t in stages[0]["eval_tags"])
    box = marker_box(world["teleport"]["marker"])
    for pair in stages[0]["eval"]:
        assert pair["start"].tobytes() in REACHED
        for state in (pair["start"], pair["goal"]):
            assert not Polygon(_pose_xy(body, *state[2:5])).intersects(box)
    marker, to = (np.array(world["teleport"][k]) for k in ("marker", "to"))
    for pair in stages[0]["eval"][100:]:
        assert np.linalg.norm(pair["start"][2:4] - marker) <= C.TELEPORT["start_r"] + 0.01
        assert np.linalg.norm(pair["goal"][2:4] - to) <= C.TELEPORT["goal_r"] + 0.01
    assert len(set(BARE)) == len(BARE) == 3 * (3 + 7)  # three seeds a part, each its own
    kinds = [{k: v for k, v in kind.items() if k not in ("moved", "n")}
             for kind in summaries[0]["kinds"]]
    assert kinds == [
        {"parts": 3, "tried": 150, "reached": 102, "reached_without_teleport": [27, 27, 24],
         "reached_without_teleport_within_replans": [27, 27, 24]},
        {"teleport": True, "parts": 7, "tried": 350, "reached": 238,
         "reached_without_teleport": [63, 63, 56],
         "reached_without_teleport_within_replans": [63, 63, 56]}]
    assert summaries[0]["teleport"] == 74 and len(plays[0][1]) == 150
    write(tmp_path / "oracle.json", {"stages": stages})
    cfg.oracle_long_goals = str(tmp_path / "oracle.json")  # absolute: read in place of one beside
    validate(cfg, RUN.steps, RUN.chunks_per_target)


def test_a_part_cut_short_is_played_again(tmp_path, monkeypatch):
    """A part's own file is written last, and each file under a name of its own first: a run cut
    at a part's 4th write (after the three files of its plays without the teleport) leaves no
    part file, and the run after it plays the part again and equals a run never cut."""
    monkeypatch.setattr(C, "_attempt", _fake_teleport_attempt)
    BARE.clear()
    cfg, _, _ = _world("square_teleport")
    mpc, make, _ = C._planner(_model(tmp_path), 2)
    save, names = C.save_success, []

    def _cut(path, *args, **kwargs):
        names.append(path.name)
        if len(names) == 4:
            raise RuntimeError("cut")
        save(path, *args, **kwargs)

    monkeypatch.setattr(C, "save_success", _cut)
    with pytest.raises(RuntimeError, match="cut"):
        C.collect(cfg, mpc, make, 0, tmp_path / "cut", lambda line: None, only=0)
    assert sorted(f.name for f in (tmp_path / "cut" / "parts").iterdir()) \
        == [f"stage0-kind0-part0-no-teleport{k}.npz" for k in range(3)]
    assert len(set(names)) == 4 and all(name.count(".") == 2 for name in names)
    monkeypatch.setattr(C, "save_success", save)
    stages = [C.collect(cfg, mpc, make, 0, tmp_path / d, lambda line: None, only=0)[0]
              for d in ("cut", "clean")]
    assert json.dumps(stages[0], default=np.ndarray.tolist) \
        == json.dumps(stages[1], default=np.ndarray.tolist)


def _replayed(*args):
    raise AssertionError("a part on disk was played again")


def test_a_kind_is_its_parts_alone(tmp_path, monkeypatch):
    """A kind's pairs depend on the seed and its own parts alone: filled alone into an empty dir
    (only=2) they are the whole run's; no two parts share a stream, of one kind or of two (the
    150 kept pairs' objects start at 150 different poses); a part on disk is read, not played
    again; and a span of a kind's parts played first (fill) is that part alone, which the run
    after it reads."""
    monkeypatch.setattr(C, "_attempt", _fake_attempt)
    cfg, _, _ = _world("square_circle")
    mpc, make, _ = C._planner(_model(tmp_path), 2)
    stages, _, _ = C.collect(cfg, mpc, make, 0, tmp_path / "all", lambda line: None)
    alone, _, _ = C.collect(cfg, mpc, make, 0, tmp_path / "alone", lambda line: None, only=2)
    C.fill(cfg, mpc, make, 0, tmp_path / "span", lambda line: None, 0, (1, 2))
    assert [f.name for f in (tmp_path / "span" / "parts").iterdir()] == ["stage0-kind0-part1.npz"]
    lines = []
    span, _, _ = C.collect(cfg, mpc, make, 0, tmp_path / "span", lines.append, only=0)
    assert [l.split(":")[0] for l in lines if "played" in l] == ["stage0-kind0-part0.npz"]
    monkeypatch.setattr(C, "_attempt", _replayed)
    again, _, _ = C.collect(cfg, mpc, make, 0, tmp_path / "all", lambda line: None)
    pairs = stages[0]["eval"]
    for mine, theirs in ((alone[0]["eval"], pairs[125:]), (span[0]["eval"], pairs[:63]),
                         (again[0]["eval"], pairs)):
        assert len(mine) == len(theirs)
        for a, b in zip(mine, theirs):
            assert np.array_equal(a["start"], b["start"]) and np.array_equal(a["goal"], b["goal"])
    assert len({pair["start"][2:8].tobytes() for pair in pairs}) == 150


def _oracle_file(tmp_path, cfg, pairs):
    """An oracle goals file of the pairs (one stage), tagged: its path."""
    tags = [C._tag(np.array(p["start"]), np.array(p["goal"]), len(cfg.setup.objects), False)
            for p in pairs]
    write(tmp_path / "oracle.json", {"stages": [{"eval": pairs, "eval_tags": tags}]})
    return str(tmp_path / "oracle.json")


def test_the_short_kinds_move_one_object_a_pair():
    """oracle_short: square 150; square_circle 75 the square, 75 the circle, no pair moves both;
    square_teleport 100 and 50 teleport pairs. Its oracle has 5 replans (25 env steps), the long
    set's 16, and its parts' seed streams are its own."""
    short, long = C.SETS["oracle_short"], C.SETS["oracle_long"]
    assert (short["replans"], long["replans"]) == (5, 16)
    assert (short["stream"], long["stream"]) == ([1], [])
    assert (short["behind"], long["behind"]) == (True, False)
    assert C._kinds(1, False, short["all_move"]) == [{"moved": [0], "n": 150}]
    assert C._kinds(2, False, short["all_move"]) == [{"moved": [0], "n": 75},
                                                     {"moved": [1], "n": 75}]
    assert C._kinds(1, True, short["all_move"]) == [{"moved": [0], "n": 100},
                                                    {"moved": [0], "n": 50, "teleport": True}]
    assert C.oracle_split(3, 150, False) == [([0], 50), ([1], 50), ([2], 50)]


def test_the_plays_without_the_teleport_keep_16_replans_in_the_short_set(tmp_path, monkeypatch):
    """square_teleport's kind 0, the oracle faked, in both sets: the batches in the world with
    the teleport get the set's replans (5 short, 16 long), the plays without it 16 in both, so
    the tag means one thing. The faked plays without the teleport reach half of their pairs at
    replan 5 and half at replan 6: the summary counts all as reached without it, and as
    reached within the set's replans those at replan 5 alone in the short set (5), all in the
    long set (16)."""
    fifth = []  # per faked play without the teleport: the pairs it reached at replan 5

    def _late_without(mpc, make, world, pairs, cem_seed, replans):
        hits, actions, finals = _fake_teleport_attempt(mpc, make, world, pairs, cem_seed, replans)
        if "teleport" not in world:  # stretch its plays: reached at replan 5, or at replan 6
            hits = [h if h is None else 4 + k // 4 % 2 for k, h in enumerate(hits)]
            actions, finals = _at_rest(make, world, pairs, 6)
            actions = [a if h is None else a[: 5 * (h + 1)] for a, h in zip(actions, hits)]
            fifth.append(hits.count(4))
        return hits, actions, finals

    monkeypatch.setattr(C, "_attempt", _late_without)
    cfg, _, _ = _world("square_teleport")
    mpc, make, _ = C._planner(_model(tmp_path), 2)
    for goal_set, replans in (("oracle_short", 5), ("oracle_long", 16)):
        BUDGETS.clear()
        BARE.clear()
        fifth.clear()
        _, _, summaries = C.collect(cfg, mpc, make, 0, tmp_path / goal_set, lambda line: None,
                                    only=0, goal_set=goal_set)
        assert set(BUDGETS) == {(True, replans), (False, 16)}
        kind = summaries[0]["kinds"][0]
        without = kind["reached_without_teleport"]
        soon = [sum(fifth[k::3]) for k in range(3)]  # a part's three plays, in order
        assert all(0 < a < b for a, b in zip(soon, without))
        assert kind["reached_without_teleport_within_replans"] == \
            (soon if goal_set == "oracle_short" else without)


def test_a_rest_no_agent_fits_behind_is_drawn_again(monkeypatch):
    """_pair_behind draws the rest again when TRIES goals from it place no pair (here no agent
    is found behind a push from the first rest), after TRIES goals and no sooner: the pair is
    the second rest's. And _beside with tries gives None when none of its draws fits (the
    footprint all ahead of the ray)."""
    _, world, bodies = _world("square")
    rested, beside, shifted, rests, calls, goals = C._rested, C._beside, C._shifted, [], [], []

    def _counted(rng, bodies, keep_off):
        rests.append(rested(rng, bodies, keep_off))
        return rests[-1]

    def _goal(rng, start, objects, moved):
        goals.append(len(rests))  # note the rest each goal is drawn from
        return shifted(rng, start, objects, moved)

    def _none_at_first(rng, foot, centre, ray, tries=None):
        if len(rests) > 1:
            return beside(rng, foot, centre, ray, tries)
        calls.append(tries)
        assert len(calls) <= 2 * C.TRIES, "the first rest is never drawn again"
        return None

    monkeypatch.setattr(C, "_rested", _counted)
    monkeypatch.setattr(C, "_shifted", _goal)
    monkeypatch.setattr(C, "_beside", _none_at_first)
    start, _ = C._pair_behind(np.random.default_rng(0), bodies, world["objects"], [0], [])
    assert len(rests) == 2 and np.array_equal(start[2:], rests[1][2:])
    assert goals.count(1) == C.TRIES == 500 and set(calls) == {C.TRIES}
    foot = Polygon(_pose_xy(bodies[0], *start[2:5]))
    off = start[2:4].astype(np.float64) + [1000, 0]  # see the footprint from 1000 px ahead
    assert beside(np.random.default_rng(0), foot, off, np.array([1.0, 0]), 50) is None


@pytest.mark.parametrize("name", ["square", "square_circle"])
def test_a_short_goal_has_its_agent_behind_the_push(name):
    """oracle_short's pairs (_pair_behind), each kind: the moved object shifted at most R px, a
    square turned at most THETA, a circle not turned, and moved past eval_state's tolerance (20
    px or 20 deg); the other object at its start pose; the agent 15 to 40 px from the moved
    object's footprint and within 60 deg of straight behind its push, at the start (the start
    footprint) and at the goal (the goal footprint); both states pass check_state. The draws
    fill the bounds."""
    cfg, world, bodies = _world(name)
    env = PushTWrapper(with_velocity=True)
    env.update_env(world)
    rng = np.random.default_rng(0)
    gaps, angles, shifts = [], [], []
    for kind in C._kinds(len(world["objects"]), False, False):
        (i,) = kind["moved"]
        xy, pose = slice(2 + 3 * i, 4 + 3 * i), slice(2 + 3 * i, 5 + 3 * i)
        for _ in range(DRAWS):
            start, goal = C._pair_behind(rng, bodies, world["objects"], kind["moved"], [])
            push = (goal[xy] - start[xy]).astype(np.float64)
            shifts.append(np.linalg.norm(push))
            turn = _turn(start[4 + 3 * i], goal[4 + 3 * i])
            if world["objects"][i]["shape"] == "circle":
                assert turn == 0
            assert turn <= C.THETA + TOL and (shifts[-1] >= 20 or turn >= np.pi / 9)
            for state in (start, goal):
                check_state(env, cfg, name, state)
                foot = Polygon(_pose_xy(bodies[i], *state[pose]))
                gaps.append(foot.distance(Point(state[:2])))
                back = (state[xy] - state[:2]).astype(np.float64)  # from the agent to the object
                cos = back @ push / np.linalg.norm(back) / np.linalg.norm(push)
                angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
            assert all((start[2 + 3 * k : 5 + 3 * k] == goal[2 + 3 * k : 5 + 3 * k]).all()
                       for k in range(len(bodies)) if k != i)
    assert 15 - TOL <= min(gaps) and 36 < max(gaps) <= 40 + TOL
    assert 54 < max(angles) <= 60.1
    assert 0.9 * C.R < max(shifts) <= C.R + TOL


def test_the_short_set_plays_5_replans_from_its_own_streams(tmp_path, monkeypatch):
    """collect with goal_set=oracle_short in square_circle, its oracle faked: 150 pairs, 75 that
    move the square then 75 the circle, none both, each with its agent within 60 deg of behind
    the push at the start (_pair_behind's draw); every batch is given 5 replans (the long
    set's 16); the objects' rests are not the long set's of the same seed (streams of its
    own); the file passes validate as oracle_short_goals and, named as oracle_long_goals,
    fails the long set's split."""
    monkeypatch.setattr(C, "_attempt", _fake_attempt)
    cfg, _, _ = _world("square_circle")
    mpc, make, _ = C._planner(_model(tmp_path), 2)
    BUDGETS.clear()
    stages, _, _ = C.collect(cfg, mpc, make, 0, tmp_path / "short", lambda line: None,
                             goal_set="oracle_short")
    assert set(BUDGETS) == {(False, 5)}
    assert [t["moved"] for t in stages[0]["eval_tags"]] == [[0]] * 75 + [[1]] * 75
    for pair, tag in zip(stages[0]["eval"], stages[0]["eval_tags"]):
        xy = slice(2 + 3 * tag["moved"][0], 4 + 3 * tag["moved"][0])
        push = (pair["goal"][xy] - pair["start"][xy]).astype(np.float64)
        back = (pair["start"][xy] - pair["start"][:2]).astype(np.float64)
        assert back @ push >= np.cos(np.radians(60.1)) * np.linalg.norm(back) * np.linalg.norm(push)
    BUDGETS.clear()
    long, _, _ = C.collect(cfg, mpc, make, 0, tmp_path / "long", lambda line: None, only=0)
    assert set(BUDGETS) == {(False, 16)}
    assert not (stages[0]["eval"][0]["start"][2:] == long[0]["eval"][0]["start"][2:]).all()
    write(tmp_path / "short.json", {"stages": stages})
    cfg.oracle_short_goals = str(tmp_path / "short.json")  # absolute: read in place of one beside
    validate(cfg, RUN.steps, RUN.chunks_per_target)
    cfg.oracle_long_goals = str(tmp_path / "short.json")
    with pytest.raises(ValueError, match="oracle_long_goals stage 0: its eval pairs move"):
        validate(cfg, RUN.steps, RUN.chunks_per_target)


def test_a_rotated_control_splits_the_short_set_in_halves(tmp_path, monkeypatch):
    """collect with goal_set=oracle_short in square_rotated_control, its oracle faked: 75 left
    pairs then 75 right (_kinds' halves), each tagged with its half; at both ends of each, the
    agent's x on its half's side of the control's x and the block's centre HALF_MARGIN (40) px
    or more past it, the draws coming within 5 px of that margin; the file passes validate."""
    assert C._kinds(1, False, False, True) == [{"moved": [0], "n": 75, "half": "left"},
                                               {"moved": [0], "n": 75, "half": "right"}]
    monkeypatch.setattr(C, "_attempt", _fake_attempt)
    CEM.clear()  # square's first batch, from the same stream, shares this one's first pair
    cfg, world, _ = _world("square_rotated_control")
    x = world["rotated_control"]["x"]
    mpc, make, _ = C._planner(_model(tmp_path), 2)
    stages, _, _ = C.collect(cfg, mpc, make, 0, tmp_path / "short", lambda line: None,
                             goal_set="oracle_short")
    tags = stages[0]["eval_tags"]
    assert tags == [{"moved": [0], "teleport": False, "half": half}
                    for half in ["left"] * 75 + ["right"] * 75]
    agents, blocks = [], []
    for pair, tag in zip(stages[0]["eval"], tags):
        side = 1.0 if tag["half"] == "right" else -1.0
        agents += [side * (state[0] - x) for state in (pair["start"], pair["goal"])]
        blocks += [side * (state[2] - x) for state in (pair["start"], pair["goal"])]
    assert min(agents) > 0 and C.HALF_MARGIN == 40 <= min(blocks) < 45
    write(tmp_path / "short.json", {"stages": stages})
    cfg.oracle_short_goals = str(tmp_path / "short.json")  # absolute: read in place of one beside
    validate(cfg, RUN.steps, RUN.chunks_per_target)


def test_goal_set_picks_the_oracle_pairs(tmp_path, monkeypatch):
    """online_eval.py's workspace (its model and envs stubbed) plans the goals file's eval pairs
    under goal_set=contact and in a variant's dir from before goal_set, the oracle goals file's
    under goal_set=oracle_long."""
    cfg = OmegaConf.load(ENV_DIR / "square.yaml")
    contact = load(cfg, "goals")["stages"][0]["eval"]
    cfg.oracle_long_goals = _oracle_file(tmp_path, cfg, contact[::-1])  # the pairs reversed
    oracle = load(cfg, "oracle_long_goals")["stages"][0]["eval"]
    assert oracle != contact
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "model_step0.pth").write_bytes(b"")
    OmegaConf.save(OmegaConf.create(MODEL_CFG), run / "hydra.yaml")
    run_cfg = OmegaConf.create({"environment": cfg, "steps": RUN.steps})
    monkeypatch.setattr(online_eval, "load_model", lambda *a, **k: SimpleNamespace(eval=int))
    monkeypatch.setattr(online_eval, "SubprocVectorEnv", lambda fns: SimpleNamespace(close=int))
    monkeypatch.setattr(online_eval, "make_workspace", lambda plan, wm, dset, envs, model_cfg,
                        pairs, world, seed: pairs)
    defaults = OmegaConf.load(ROOT / "conf" / "online" / "eval.yaml")
    old = OmegaConf.create({k: defaults[k] for k in ("seed", "plan_cfg", "planner", "objective")})
    for goal_set, want in (("contact", contact), ("oracle_long", oracle), (None, contact)):
        settings = old if goal_set is None else OmegaConf.merge(defaults, {"goal_set": goal_set})
        with online_eval._workspace(settings, run, run_cfg, 0) as (pairs, s):
            assert s == 0 and pairs == want


def test_a_run_from_before_a_goal_set_is_scored_on_the_checkouts_file(tmp_path, monkeypatch):
    """online_eval.py's workspace (its model and envs stubbed), goal_set=oracle_long: a run whose
    saved environment lacks oracle_long_goals plans the pairs of the file the checkout's yaml of
    its environment names, in its own saved world (the checkout's yaml holds another: that one
    key alone is read from it); a run whose saved environment names a file keeps its own; and a
    goal set neither names (oracle_short) fails, saying so."""
    cfg = OmegaConf.load(ENV_DIR / "square.yaml")
    contact = load(cfg, "goals")["stages"][0]["eval"]
    for key in ("oracle_long_goals", "oracle_short_goals"):  # a run saved before the oracle goals
        cfg.pop(key, None)
    (tmp_path / "theirs").mkdir()
    (tmp_path / "mine").mkdir()
    theirs = _oracle_file(tmp_path / "theirs", cfg, contact[::-1])  # the checkout's: reversed
    mine = _oracle_file(tmp_path / "mine", cfg, contact[1:] + contact[:1])  # the run's: rotated
    theirs_pairs, mine_pairs = (load({"file": f}, "file")["stages"][0]["eval"]
                                for f in (theirs, mine))
    assert theirs_pairs != mine_pairs
    checkout = OmegaConf.merge(cfg, {"oracle_long_goals": theirs,
                                     "setup": {"objects": [{"shape": "circle"}]}})
    OmegaConf.save(checkout, tmp_path / "square.yaml")
    monkeypatch.setattr(online_eval, "ENV_DIR", tmp_path)  # the checkout's yaml of the run's env
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "model_step0.pth").write_bytes(b"")
    OmegaConf.save(OmegaConf.create(MODEL_CFG), run / "hydra.yaml")
    monkeypatch.setattr(online_eval, "load_model", lambda *a, **k: SimpleNamespace(eval=int))
    monkeypatch.setattr(online_eval, "SubprocVectorEnv", lambda fns: SimpleNamespace(close=int))
    monkeypatch.setattr(online_eval, "make_workspace", lambda plan, wm, dset, envs, model_cfg,
                        pairs, world, seed: (pairs, world))
    defaults = OmegaConf.load(ROOT / "conf" / "online" / "eval.yaml")
    settings = OmegaConf.merge(defaults, {"goal_set": "oracle_long"})
    before = OmegaConf.create({"environment": cfg, "steps": RUN.steps})
    saved = stage_world(cfg, 0)
    assert saved != stage_world(checkout, 0)
    with online_eval._workspace(settings, run, before, 0) as ((pairs, world), s):
        assert pairs == theirs_pairs and world == saved
        assert "oracle_long_goals" not in before.environment
    own = OmegaConf.create({"environment": OmegaConf.merge(cfg, {"oracle_long_goals": mine}),
                            "steps": RUN.steps})
    with online_eval._workspace(settings, run, own, 0) as ((pairs, world), s):
        assert pairs == mine_pairs and world == saved
    settings = OmegaConf.merge(defaults, {"goal_set": "oracle_short"})
    with pytest.raises(ValueError, match="square has no oracle_short_goals: neither"):
        with online_eval._workspace(settings, run, before, 0):
            pass


def test_goal_set_needs_a_variant_and_is_saved_with_it(tmp_path):
    """online_eval.py (step=null, the table alone) refuses goal_set=oracle_long without a variant,
    and saves it in the variant's config.yaml with one; a contact variant's config.yaml from before
    goal_set (no such key) still matches, and stays as it is."""
    cfg = OmegaConf.load(ENV_DIR / "square.yaml")
    cfg.oracle_long_goals = _oracle_file(tmp_path, cfg, load(cfg, "goals")["stages"][0]["eval"])
    run = tmp_path / "run"
    (run / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"environment": cfg, "steps": RUN.steps,
                                     "chunks_per_target": RUN.chunks_per_target}),
                   run / ".hydra" / "config.yaml")

    def _eval(*overrides):
        return subprocess.run([sys.executable, "online_eval.py", f"run_dir={run}", *overrides],
                              cwd=ROOT, capture_output=True, text=True)

    out = _eval("goal_set=oracle_long")
    assert out.returncode != 0 and "goal_set differ from conf/online/eval.yaml's" in out.stderr
    out = _eval("goal_set=oracle_long", "variant=oracle-long-goals")
    assert out.returncode == 0, out.stderr[-2000:]
    saved = OmegaConf.load(run / "success" / "oracle-long-goals" / "config.yaml")
    assert saved.goal_set == "oracle_long"
    defaults = OmegaConf.load(ROOT / "conf" / "online" / "eval.yaml")
    before = OmegaConf.create({k: defaults[k] for k in
                               ("seed", "plan_cfg", "planner", "record_trajectory")})
    (run / "success" / "before").mkdir()
    OmegaConf.save(before, run / "success" / "before" / "config.yaml")
    out = _eval("variant=before")
    assert out.returncode == 0, out.stderr[-2000:]
    assert OmegaConf.load(run / "success" / "before" / "config.yaml") == before
