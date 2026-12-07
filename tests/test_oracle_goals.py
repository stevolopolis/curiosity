"""The oracle goals: online/collect_oracle_goals.py's kinds, goal bounds, acceptance and tags, and
online_eval.py's goal_set (the standard's checks of the part are in test_environment.py).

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
from shapely.geometry import Polygon
from shapely.ops import unary_union

import online_eval
from env.pusht.pusht_wrapper import PushTWrapper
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


def test_the_kinds_split_150_pairs_evenly_over_the_moved_objects():
    """square: 150 pairs move the block; square_circle: 50 the square alone, 50 the circle alone
    (100 with one object fixed), 50 both."""
    assert C._kinds(1) == [{"moved": [0], "n": 150}]
    assert C._kinds(2) == [{"moved": [0], "n": 50}, {"moved": [1], "n": 50},
                           {"moved": [0, 1], "n": 50}]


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
    assert C.THETA * 0.9 < max(turns) <= C.THETA + TOL
    assert (C.R_AGENT * 0.9 < np.max(agents, 0)).all()
    assert (np.max(agents, 0) <= C.R_AGENT + TOL).all()
    assert picks == ({(0, 0), (0, 1), (1, 0), (1, 1)} if name == "square_circle" else set())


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


REACHED = []  # the starts of the pairs the faked oracle reached


def _fake_attempt(mpc, make, world, pairs, cem_seed):
    """The oracle's batch, faked: two pairs of every three reached at their first replan (34 of a
    part's 50), each play the agent at rest for one replan."""
    env = make()
    env.update_env(world)
    actions = [np.zeros((5, 2), np.float32) for _ in pairs]  # relative: the agent stays
    finals = [env.rollout(0, start, a)[1][-1] for (start, _), a in zip(pairs, actions)]
    hits = [0 if k % 3 < 2 else None for k in range(len(pairs))]
    REACHED.extend(start.tobytes() for (start, _), hit in zip(pairs, hits) if hit is not None)
    return hits, actions, finals


def test_the_tags_match_the_kept_pairs(tmp_path, monkeypatch):
    """collect, its oracle faked (34 of a part's 50 pairs reached): per stage 150 pairs, each one
    the oracle reached, in kind order (50 the square alone, 50 the circle alone, 50 both: the
    first 50 of each kind's two parts, the second the last allowed), each tag the objects whose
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
    assert [t["moved"] for t in tags] == [[0]] * 50 + [[1]] * 50 + [[0, 1]] * 50
    for pair, tag in zip(stages[0]["eval"], tags):
        start, goal = pair["start"], pair["goal"]
        same = [np.array_equal(start[2 + 3 * i : 5 + 3 * i], goal[2 + 3 * i : 5 + 3 * i])
                for i in (0, 1)]
        assert tag == {"moved": [i for i in (0, 1) if not same[i]], "teleport": False}
    rows, margins = plays[0]
    assert [r["episode"] for r in rows] == list(range(150)) and len(margins) == 150
    assert [(k["parts"], k["tried"], k["reached"]) for k in summaries[0]["kinds"]] \
        == [(2, 100, 68)] * 3
    assert summaries[0]["env_steps_to_goal"] == [5] * 150
    write(tmp_path / "oracle.json", {"stages": stages})
    back = json.loads((tmp_path / "oracle.json").read_text())["stages"][0]
    assert back["eval_tags"] == tags
    assert all(type(t["teleport"]) is bool and all(type(i) is int for i in t["moved"])
               for t in back["eval_tags"])
    cfg.oracle_goals = str(tmp_path / "oracle.json")  # absolute: read in place of one beside it
    validate(cfg, RUN.steps, RUN.chunks_per_target)


def _replayed(*args):
    raise AssertionError("a part on disk was played again")


def test_a_kind_is_its_parts_alone(tmp_path, monkeypatch):
    """A kind's pairs depend on the seed and its own parts alone: filled alone into an empty dir
    (only=2) they are the whole run's; no two parts share a stream, of one kind or of two (the
    150 kept pairs' objects start at 150 different poses); and a part on disk is read, not
    played again."""
    monkeypatch.setattr(C, "_attempt", _fake_attempt)
    cfg, _, _ = _world("square_circle")
    mpc, make, _ = C._planner(_model(tmp_path), 2)
    stages, _, _ = C.collect(cfg, mpc, make, 0, tmp_path / "all", lambda line: None)
    alone, _, _ = C.collect(cfg, mpc, make, 0, tmp_path / "alone", lambda line: None, only=2)
    monkeypatch.setattr(C, "_attempt", _replayed)
    again, _, _ = C.collect(cfg, mpc, make, 0, tmp_path / "all", lambda line: None)
    pairs = stages[0]["eval"]
    for mine, theirs in ((alone[0]["eval"], pairs[100:]), (again[0]["eval"], pairs)):
        assert len(mine) == len(theirs)
        for a, b in zip(mine, theirs):
            assert np.array_equal(a["start"], b["start"]) and np.array_equal(a["goal"], b["goal"])
    assert len({pair["start"][2:8].tobytes() for pair in pairs}) == 150


def _oracle_file(tmp_path, cfg, pairs):
    """An oracle goals file of the pairs (one stage), tagged: its path."""
    tags = [C._tag(np.array(p["start"]), np.array(p["goal"]), len(cfg.setup.objects))
            for p in pairs]
    write(tmp_path / "oracle.json", {"stages": [{"eval": pairs, "eval_tags": tags}]})
    return str(tmp_path / "oracle.json")


def test_goal_set_picks_the_oracle_pairs(tmp_path, monkeypatch):
    """online_eval.py's workspace (its model and envs stubbed) plans the goals file's eval pairs
    under goal_set=contact and in a variant's dir from before goal_set, the oracle goals file's
    under goal_set=oracle."""
    cfg = OmegaConf.load(ENV_DIR / "square.yaml")
    contact = load(cfg, "goals")["stages"][0]["eval"]
    cfg.oracle_goals = _oracle_file(tmp_path, cfg, contact[::-1])  # the pairs reversed
    oracle = load(cfg, "oracle_goals")["stages"][0]["eval"]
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
    old = OmegaConf.create({k: defaults[k] for k in ("seed", "plan_cfg", "planner")})
    for goal_set, want in (("contact", contact), ("oracle", oracle), (None, contact)):
        settings = old if goal_set is None else OmegaConf.merge(defaults, {"goal_set": goal_set})
        with online_eval._workspace(settings, run, run_cfg, 0) as (pairs, s):
            assert s == 0 and pairs == want


def test_goal_set_needs_a_variant_and_is_saved_with_it(tmp_path):
    """online_eval.py (step=null, the table alone) refuses goal_set=oracle without a variant, and
    saves it in the variant's config.yaml with one; a contact variant's config.yaml from before
    goal_set (no such key) still matches, and stays as it is."""
    cfg = OmegaConf.load(ENV_DIR / "square.yaml")
    cfg.oracle_goals = _oracle_file(tmp_path, cfg, load(cfg, "goals")["stages"][0]["eval"])
    run = tmp_path / "run"
    (run / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"environment": cfg, "steps": RUN.steps,
                                     "chunks_per_target": RUN.chunks_per_target}),
                   run / ".hydra" / "config.yaml")

    def _eval(*overrides):
        return subprocess.run([sys.executable, "online_eval.py", f"run_dir={run}", *overrides],
                              cwd=ROOT, capture_output=True, text=True)

    out = _eval("goal_set=oracle")
    assert out.returncode != 0 and "goal_set differ from conf/online/eval.yaml's" in out.stderr
    out = _eval("goal_set=oracle", "variant=oracle-goals")
    assert out.returncode == 0, out.stderr[-2000:]
    saved = OmegaConf.load(run / "success" / "oracle-goals" / "config.yaml")
    assert saved.goal_set == "oracle"
    defaults = OmegaConf.load(ROOT / "conf" / "online" / "eval.yaml")
    before = OmegaConf.create({k: defaults[k] for k in
                               ("seed", "plan_cfg", "planner", "record_trajectory")})
    (run / "success" / "before").mkdir()
    OmegaConf.save(before, run / "success" / "before" / "config.yaml")
    out = _eval("variant=before")
    assert out.returncode == 0, out.stderr[-2000:]
    assert OmegaConf.load(run / "success" / "before" / "config.yaml") == before
