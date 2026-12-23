"""Collect an environment's oracle goals, one of two sets (--set, SETS): per stage, N_PAIRS eval
(start, goal) pairs drawn at random and kept when the oracle reaches them within the set's
replans. oracle_long: REPLANS, 16 (80 env steps, 20 under the eval's 100). oracle_short: 5 (25
env steps, CEM's horizon), a goal one planning horizon away, as DINO-WM's and AdaJEPA's goals
and the contact goals are; the long set's pairs take the oracle a median of 35 env steps.
Steps 1 to 4 are the long set's; step 5 is what the short set changes.

Why: the environment's eval goals (online/collect.py) are its collector's play, the contact
policy's, so they favour the contact arm. No policy draws these. The oracle is
planning/oracle_hanqi.py's OracleMPC: the success eval's MPC over CEM with the simulator as the
model.

Per stage, in the stage's world (stage_world), a part of PART pairs at a time, each part from
its own stream, default_rng([seed, stage, kind, part]):
1. Start: the objects as collect.py's rest (_rest): each at a uniform pose START_MARGIN px
   inside the walls, clear of the others and of a teleport's marker. The agent at rest,
   uniform within R_AGENT px of the centre of an object the pair moves, in ARENA and clear of
   the objects (_fits).
2. Goal, from the start: each object the pair moves shifted by a vector uniform in the disk of
   radius R px and, unless a circle (its angle is free), turned uniformly within THETA; every
   other object at its start pose; the agent at rest, uniform within R_AGENT px of the goal
   centre of an object the pair moves. When the pair moves two objects, the one the agent starts
   near and the one it ends near are drawn independently. A goal is drawn again until its poses
   fit as a rest's do (_fits) and each object it moves lies outside eval_state's tolerance of
   its start pose (_hard), so the pair needs that move.
   The agent is drawn near an object because the oracle seldom reaches a pair whose agent
   starts or ends far from the objects it moves (PR #106): CEM parks the agent on its own goal
   and leaves them behind.
3. Kinds (_kinds): the pairs split over the nonempty sets of objects they move, as the standard
   says (environment.oracle_split): square, all 150 move the block; square_circle, 63 the
   square alone, 62 the circle alone, 25 both (the oracle reaches about 2% of the both-move
   pairs, 25 of the first 1,350 drawn, so 50 of them would keep the easiest 2%). In a
   world with a teleport (square_teleport) a third of the pairs, 50, are teleport pairs, a kind
   of their own drawn by TELEPORT's recipe (_teleport_pair, PR #107's): the block starts within
   100 px of the marker, the agent beside it (15-40 px from its footprint) and behind it as the
   marker sees it (within 60 deg); its goal lies within 10 px of where the teleport lands it,
   turned within 10 deg, the agent beside it. The other 100 split as above. In a world with a
   rotated control (square_rotated_control), each kind splits in two halves (HALVES), left and
   right of the control's x, the earlier taking the remainder: a pair is drawn again until it
   lies in its kind's half (_in_half), the agent's x and each moved object's x on the half's
   side at both ends, the objects at least HALF_MARGIN px from x, so the turn is off (left) or
   on (right) for the whole pair, but where the oracle's play crosses x.
4. Keep: a kind's pairs are drawn and tried in parts, in order, until the kind has its share:
   part p draws PART pairs from default_rng([seed, stage, kind, p]) and plays them as one
   OracleMPC loop (its _loop, run's loop, which also returns the executed actions), with the
   success eval's settings (conf/online/eval.yaml over its plan_cfg: CEM 200 samples, 10
   iterations, top 30, horizon 25 env steps, 5 env steps a replan, the staged objective) but
   REPLANS replans, each env prepared with EPISODE_SEED (as collect.py's; the env seed draws
   kicks alone, and these worlds have none) and CEM's draws seeded from the part's generator. A
   pair is kept when a replan ends within eval_state's tolerance of its goal, in part and draw
   order. In a world with a teleport, the part's reached pairs are played again in the world
   without it, NO_TELEPORT times, a CEM seed each, for REPLANS replans in both sets: a pair's
   tag says teleport when none of them reaches it within 80 env steps, and a teleport pair is
   kept only then. A part depends on the seed and its own
   indices alone, and a part whose file exists is read, not played again: --kind plays one
   kind's parts and stops, so the kinds can run as parallel jobs, a job that ends early is
   carried on by the next, and the run without --kind plays what is missing and writes the
   files. --parts plays a span of a kind's parts, so a kind the oracle seldom reaches is
   played by several jobs at once. A kind short after MAX_PARTS parts raises.
5. oracle_short, three changes. A pair is kept when the oracle reaches it within 5 replans (the
   plays without the teleport keep 16: at 5, such a play on another CEM seed misses about half
   of the reached ordinary pairs, which need no teleport, so the tag would say little of the
   teleport; the summary's reached_without_teleport_within_replans counts, of every reached
   pair of the parts read, those a play without the teleport reached within 5). The agent sits
   behind the push at both ends (_pair_behind): at the start, at TELEPORT's agent distance
   (15-40 px) from the footprint of an object the pair moves and within TELEPORT's cone (60
   deg) of straight behind its push, the ray from its start centre away from its goal centre;
   at the goal, the same of its goal footprint; a rest that places no such pair in TRIES goals
   is drawn again. No pair moves two objects: the pairs split evenly over the objects
   (square_circle: 75 the square, 75 the circle). The shift, the turn, the rest, the eval's
   tolerance and the teleport pairs' recipe are the long set's. Its parts draw from streams of
   their own, default_rng([seed, stage, kind, part, 1]). SETS holds the two recipes: replans;
   behind, the agent's rule (_pair_behind, else _pair); all_move, whether a kind moves every
   object of several; stream, what ends the parts' seed streams.

Writes conf/online/environment/<name>.<set>.goals.json, {"stages": [{"eval": [{"start",
"goal"}, ...], "eval_tags": [{"moved": [the objects whose goal pose is not their start pose],
"teleport": bool[, "half": "left" | "right", in a world with a rotated control]}, ...]}]}
(environment.write's format; the yaml names it under <set>_goals; the two sets' files have the
same fields), the pairs in kind order; and, as
oracle_eval_hanqi.py writes its own (run outputs, not committed), in
eval_outputs/oracle_goals/<name>/ (oracle_short: eval_outputs/oracle_short_goals/<name>/):
config.yaml, the settings; parts/stage<s>-kind<j>-part<p>.npz,
the oracle's plays of a part's PART pairs, reached or not, in the eval's format
(online/trajectory.py: per pair success and log margin; a row per pair and replan, up to its
success, the executed actions replayed from the start), and beside it, in a world with a
teleport, <the same stem>-no-teleport<k>.npz, the plays of its reached pairs without the
teleport; per stage success/stage<k>.npz, the kept pairs' plays out of the parts, in the same
format; summary.json, per stage and kind the parts read and their pairs tried and reached
(and how many of the reached each play without the teleport reached), each kept pair's env
steps to its goal, and the count of pairs tagged teleport.

usage (repo root, ts env, CPU):
  python -m online.collect_oracle_goals <environment name> --set oracle_long|oracle_short
      --ckpt-base-path <release model dir> [--seed 0] [--workers 32]
      [--kind <index in _kinds' order> [--parts <first> <end>]]
"""

import argparse
import itertools
import json
import math
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from env.pusht.pusht_env import marker_box
from online.collect import START_MARGIN, _pose_xy, _rest
from online.collect_oracle_hanqi import _hard, _planner
from online.environment import (
    AGENT_RADIUS, ARENA, ENV_DIR, EPISODE_SEED, MIN_EVAL, WALLS, block_polygons, oracle_split,
    stage_world, write,
)
from online.trajectory import COLUMNS, load, save_config, save_success

ROOT = Path(__file__).resolve().parents[1]
N_PAIRS = MIN_EVAL  # pairs per stage
REPLANS = 16  # the long set's replans to reach a goal: 80 env steps, 20 under the eval's 100
R, THETA = 150.0, np.pi / 4  # bound a moved object's goal: px shifted, rad turned
R_AGENT = 150.0  # bound the agent: px from a moved object's centre, at the start and the goal
PART = 50  # pairs a part draws and plays as one batch
MAX_PARTS = 100  # parts before a kind gives up
NO_TELEPORT = 3  # the oracle's plays without the teleport, a CEM seed each, behind a pair's tag
SETS = {  # hold each goal set's recipe (the module's step 5 names the four entries)
    "oracle_long": {"replans": REPLANS, "behind": False, "all_move": True, "stream": []},
    "oracle_short": {"replans": 5, "behind": True, "all_move": False, "stream": [1]},
}
TRIES = 500  # draws of an agent behind a push, and of a goal from a rest, before a new draw
HALVES = ("left", "right")  # a rotated control's sides of its x: the turn off, then on
HALF_MARGIN = 40.0  # px a half pair's moved objects lie from the control's x, at least
TELEPORT = {  # the teleport pairs' recipe (PR #107's tight-behind), px and deg
    "start_r": 100.0,  # the start block's centre: uniform in this disk about the marker
    "agent": [float(AGENT_RADIUS), 40.0],  # the agent's distance from the block's footprint
    "cone": 60.0,  # the start agent: this near the ray from the marker through the block
    "goal_r": 10.0,  # the goal block's centre: uniform in this disk about `to`
    "turn": 10.0,  # the goal block's angle: the start's, turned uniformly within this
}


def _kinds(n_objects, teleport=False, all_move=True, halves=False):
    """The kinds of pair, each the objects it moves and its share of the pairs, [{"moved", "n"}]:
    the standard's split (environment.oracle_split; all_move: the set has the kind that moves
    every object). In a world with a teleport, a third of N_PAIRS are the teleport recipe's, a
    last kind of their own ({"teleport": True}), and the other kinds split the rest. With
    halves (a world with a rotated control), each kind splits over HALVES ({"half"}), the
    first taking the remainder."""
    third = N_PAIRS // 3 if teleport else 0
    kinds = [{"moved": m, "n": n}
             for m, n in oracle_split(n_objects, N_PAIRS - third, all_move)]
    kinds += [{"moved": [0], "n": third, "teleport": True}] * teleport
    if halves:
        kinds = [{**kind, "n": n, "half": half} for kind in kinds
                 for half, n in zip(HALVES, (kind["n"] - kind["n"] // 2, kind["n"] // 2))]
    return kinds


def _in_half(start, goal, moved, half, x):
    """The pair lies in the half of the rotated control's x: at both ends the agent's x on the
    half's side (left: below x) and each moved object's x HALF_MARGIN px or more past x."""
    side = -1.0 if half == HALVES[0] else 1.0
    agents = [side * (state[0] - x) > 0 for state in (start, goal)]
    objects = [side * (state[2 + 3 * i] - x) >= HALF_MARGIN for state in (start, goal)
               for i in moved]
    return all(agents) and all(objects)


def _foot(body, pose, keep_off):
    """The body's footprint (its polygon in its body frame) at the pose (x, y, angle); None
    unless it lies START_MARGIN px inside the walls' inner faces and clear of keep_off's
    polygons."""
    lo, hi = WALLS[0] + START_MARGIN, WALLS[1] - START_MARGIN
    xy = _pose_xy(body, *pose)
    polygon = Polygon(xy)
    if xy.min() < lo or xy.max() > hi or any(polygon.intersects(p) for p in keep_off):
        return None
    return polygon


def _fits(state, bodies, keep_off):
    """The state's poses fit as a rest's do (collect.py's _rest): each body START_MARGIN px
    inside the walls' inner faces and clear of the others and of keep_off's polygons (a
    teleport's marker), the agent in ARENA and clear of the bodies."""
    placed = []
    for i, body in enumerate(bodies):
        polygon = _foot(body, state[2 + 3 * i : 5 + 3 * i], [*keep_off, *placed])
        if polygon is None:
            return False
        placed.append(polygon)
    agent = state[:2]
    inside = ARENA[0] <= agent.min() and agent.max() <= ARENA[1]
    return inside and min(p.distance(Point(agent)) for p in placed) >= AGENT_RADIUS


def _moves(start, goal, i, obj):
    """Object i's goal pose lies outside eval_state's tolerance of its start pose (_hard on the
    object alone)."""
    pose = slice(2 + 3 * i, 5 + 3 * i)
    return _hard([0, 0, *start[pose]], [0, 0, *goal[pose]], [obj])


def _near(rng, centre):
    """A point uniform in the disk of radius R_AGENT px about centre."""
    r, phi = R_AGENT * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
    return centre + np.array([r * np.cos(phi), r * np.sin(phi)], np.float32)


def _rested(rng, bodies, keep_off):
    """collect.py's rest (_rest), the objects clear of keep_off's polygons, drawn again when
    float32 moved it off."""
    start = _rest(bodies, rng, keep_off)
    while not _fits(start, bodies, keep_off):  # draw the rest again when float32 moved it off
        start = _rest(bodies, rng, keep_off)
    return start


def _shifted(rng, start, objects, moved):
    """The start with each object of `moved` shifted by a vector uniform in the disk of R and,
    unless a circle, turned uniformly within THETA: a goal's objects, before its agent."""
    goal = start.copy()
    for i in moved:
        r, phi = R * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)  # uniform in the disk
        goal[2 + 3 * i : 4 + 3 * i] += r * np.cos(phi), r * np.sin(phi)
        if objects[i]["shape"] != "circle":
            goal[4 + 3 * i] = (goal[4 + 3 * i] + rng.uniform(-THETA, THETA)) % (2 * np.pi)
    return goal


def _pair(rng, bodies, objects, moved, keep_off):
    """A (start, goal) pair that moves the objects `moved` (the module's steps 1 and 2), every
    object clear of keep_off's polygons (a teleport's marker)."""
    start = _rested(rng, bodies, keep_off)
    first, last = rng.choice(moved, 2)  # pick the moved objects the agent starts and ends near
    while True:  # draw the agent's start until it fits
        start[:2] = _near(rng, start[2 + 3 * first : 4 + 3 * first])
        if _fits(start, bodies, keep_off):
            break
    while True:  # draw the goal until it fits and needs each move
        goal = _shifted(rng, start, objects, moved)
        goal[:2] = _near(rng, goal[2 + 3 * last : 4 + 3 * last])
        if _fits(goal, bodies, keep_off) and all(_moves(start, goal, i, objects[i]) for i in moved):
            return start, goal


def _disk(rng, radius):
    """A vector uniform in the disk of the radius."""
    r, phi = radius * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
    return np.array([r * np.cos(phi), r * np.sin(phi)])


def _block(rng, body, centre, radius, angle, keep_off):
    """A block's pose [x, y, angle] and footprint: its centre uniform in the disk of the radius
    about centre, its angle from the callable, drawn until the footprint fits (_foot)."""
    while True:
        pose = [*(centre + _disk(rng, radius)), angle()]
        foot = _foot(body, pose, keep_off)
        if foot is not None:
            return pose, foot


def _beside(rng, foot, centre, ray, tries=None):
    """A point uniform in ARENA at TELEPORT's agent distance from the footprint and, with a ray
    (a unit vector), within TELEPORT's cone of it as centre sees the point. With tries: None
    when that many draws find no such point (a block against a wall may have none)."""
    lo, hi = TELEPORT["agent"]
    x0, y0, x1, y1 = foot.bounds
    low, high = np.maximum([x0 - hi, y0 - hi], ARENA[0]), np.minimum([x1 + hi, y1 + hi], ARENA[1])
    for _ in itertools.count() if tries is None else range(tries):
        point = rng.uniform(low, high)
        v = point - centre
        near = ray is None or v @ ray >= np.cos(np.radians(TELEPORT["cone"])) * np.linalg.norm(v)
        if lo <= foot.distance(Point(point)) <= hi and near:
            return point
    return None


def _pair_behind(rng, bodies, objects, moved, keep_off):
    """The short set's (start, goal) pair: _pair's rest, shifts and turns, with the agent behind
    the push at both ends. At the start it sits at TELEPORT's agent distance from the footprint
    of a moved object and within TELEPORT's cone of straight behind its push (the ray from its
    start centre away from its goal centre); at the goal, the same of a moved object's goal
    footprint and its push. The goal's blocks are drawn first: the push places both agents. A
    rest that places no pair in TRIES goals (an object boxed in, no room behind its pushes) is
    drawn again."""
    while True:  # draw a rest until one of TRIES goals from it places a pair
        start = _rested(rng, bodies, keep_off)
        first, last = rng.choice(moved, 2)  # pick the moved objects the agents sit behind
        foot = _foot(bodies[first], start[2 + 3 * first : 5 + 3 * first], [])
        for _ in range(TRIES):  # draw a goal and both agents: they fit, the goal needs each move
            goal = _shifted(rng, start, objects, moved)
            foot_goal = _foot(bodies[last], goal[2 + 3 * last : 5 + 3 * last], keep_off)
            pushes = [(goal[2 + 3 * i : 4 + 3 * i]
                       - start[2 + 3 * i : 4 + 3 * i]).astype(np.float64) for i in (first, last)]
            if foot_goal is None or min(np.linalg.norm(push) for push in pushes) == 0:
                continue
            rays = [-push / np.linalg.norm(push) for push in pushes]  # point back along a push
            centres = (start[2 + 3 * first : 4 + 3 * first], goal[2 + 3 * last : 4 + 3 * last])
            agents = [_beside(rng, f, c.astype(np.float64), ray, TRIES)
                      for f, c, ray in zip((foot, foot_goal), centres, rays)]
            if agents[0] is None or agents[1] is None:
                continue
            begin = start.copy()
            begin[:2], goal[:2] = agents
            if (_fits(begin, bodies, keep_off) and _fits(goal, bodies, keep_off)
                    and all(_moves(begin, goal, i, objects[i]) for i in moved)):
                return begin, goal


def _teleport_pair(rng, body, obj, teleport):
    """A teleport pair, by TELEPORT's recipe, each piece drawn until it fits: the block starts
    near the marker, off it, at any angle, the agent beside it and behind it as the marker sees
    it; at the goal the block lies where the teleport lands it (`to`), turned a little, the
    agent beside it on any side. The pair is drawn again until both states fit as a rest's do
    (_fits) and the block has to move."""
    marker, to = np.array(teleport["marker"], float), np.array(teleport["to"], float)
    keep_off, turn = [marker_box(marker)], np.radians(TELEPORT["turn"])
    while True:
        first, foot = _block(rng, body, marker, TELEPORT["start_r"],
                             lambda: rng.uniform(0, 2 * np.pi), keep_off)
        ray = (first[:2] - marker) / np.linalg.norm(first[:2] - marker)  # point to the block
        last, landed = _block(rng, body, to, TELEPORT["goal_r"],
                              lambda: (first[2] + rng.uniform(-turn, turn)) % (2 * np.pi), [])
        agents = _beside(rng, foot, first[:2], ray), _beside(rng, landed, last[:2], None)
        start, goal = (np.array([*agent, *pose, 0, 0], np.float32)
                       for agent, pose in zip(agents, (first, last)))
        if _fits(start, [body], keep_off) and _fits(goal, [body], keep_off) \
                and _moves(start, goal, 0, obj):
            return start, goal


def _attempt(mpc, make, world, pairs, cem_seed, replans=REPLANS):
    """The oracle's plays toward each pair's goal, the pairs as one batch of OracleMPC's loop for
    `replans` replans (the set's), a goal's play stopping at its success: per pair, the replan it
    was reached at (None if never), its executed env actions (T, 2) and its final env state."""
    goals = [{"world": world, "seed": EPISODE_SEED, "init_state": start, "goal_state": goal}
             for start, goal in pairs]
    envs = []
    for g in goals:  # each pair's env at its start in the world, as the eval's
        env = make()
        env.update_env(world)
        env.prepare(EPISODE_SEED, g["init_state"])
        envs.append(env)
    out = mpc._loop(goals, envs, cem_seed, replans, stop_at_goal=True)
    return out["reached"], out["actions"], out["final_state"]


def _rows(env, start, goal, actions, final, frameskip, episode, stage):
    """The eval's rows of a play (online/success_eval.py's): its actions replayed from
    prepare(EPISODE_SEED, start) by env.rollout, as eval_actions replays them, a row per replan of
    frameskip env steps; and the log margin of its end. Raises unless the replay ends on the
    play's final state."""
    _, states = env.rollout(EPISODE_SEED, start, actions)
    if not np.array_equal(states[-1], final):
        raise ValueError(f"pair {episode}: the replay ends off the oracle's play")
    rows = []
    for r in range(len(actions) // frameskip):
        rows.append({"episode": episode, "step": r, "stage": stage, "goal": goal, "start": start,
                     "seed": EPISODE_SEED,
                     "states": states[r * frameskip : (r + 1) * frameskip + 1],
                     "actions": actions[r * frameskip : (r + 1) * frameskip],
                     "reached": bool(env.eval_state(goal, states[(r + 1) * frameskip])["success"]),
                     "planned": True})
    return rows, float(env.eval_state(goal, states[-1])["margin"])


def _plays(mpc, make, world, pairs, cem_seed, stage, replans=REPLANS):
    """The oracle's plays of the pairs in the world, as one batch, as save_success takes them:
    per pair its success, the rows of all (a row per replan of a play) and the log margins."""
    hits, actions, finals = _attempt(mpc, make, world, pairs, cem_seed, replans)
    env = make()
    env.update_env(world)
    rows, margins = [], []
    for g, ((start, goal), a, final) in enumerate(zip(pairs, actions, finals)):
        mine, margin = _rows(env, start, goal, a, final, mpc.frameskip, g, stage)
        rows += mine
        margins.append(margin)
    return [hit is not None for hit in hits], rows, margins


def _store(path, success, rows, margins, stage):
    """save_success to path, written under a name of this call's own first: two jobs that play
    one part write the same file, and neither reads or renames the other's half-written one."""
    own = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.npz")
    save_success(own, success, rows, margin=margins, ckpt_stage=stage)
    own.replace(path)


def _part(mpc, make, world, kind, rng, stage, path, recipe=SETS["oracle_long"]):
    """One part: PART pairs of the kind, drawn from rng, and the oracle's plays of them as one
    batch, written to path in the eval's format: per pair its success and log margin, and a row
    per replan of its play. In a world with a teleport, first the plays of the part's reached
    pairs in the world without it, in draw order, NO_TELEPORT times, a CEM seed each, to
    <path's stem>-no-teleport<k>.npz in the same format."""
    objects = world["objects"]
    bodies = [unary_union([Polygon(p) for p in block_polygons(o)]) for o in objects]
    keep_off = [marker_box(world["teleport"]["marker"])] if "teleport" in world else []
    if kind.get("teleport"):
        pairs = [_teleport_pair(rng, bodies[0], objects[0], world["teleport"])
                 for _ in range(PART)]
    else:
        draw = _pair_behind if recipe["behind"] else _pair
        pairs = []
        while len(pairs) < PART:  # draw again a pair off its kind's half
            pair = draw(rng, bodies, objects, kind["moved"], keep_off)
            if "half" not in kind or _in_half(*pair, kind["moved"], kind["half"],
                                              world["rotated_control"]["x"]):
                pairs.append(pair)
    replans = recipe["replans"]
    success, rows, margins = _plays(mpc, make, world, pairs, int(rng.integers(2**31)), stage,
                                    replans)
    reached = [pair for pair, ok in zip(pairs, success) if ok]
    if "teleport" in world and reached:
        bare = {k: v for k, v in world.items() if k != "teleport"}
        for k in range(NO_TELEPORT):
            again = _plays(mpc, make, bare, reached, int(rng.integers(2**31)), stage, REPLANS)
            _store(path.with_name(f"{path.stem}-no-teleport{k}.npz"), *again, stage)
    _store(path, success, rows, margins, stage)  # write the part's own file last: it is whole


def _played(mpc, make, world, seed, s, j, kind, p, parts, log,
            recipe=SETS["oracle_long"]):
    """The file of part p of stage s's kind j, parts/stage<s>-kind<j>-part<p>.npz, played and
    written when missing. log(line) reports a part played."""
    path = parts / f"stage{s}-kind{j}-part{p}.npz"
    if not path.exists():
        t0 = time.perf_counter()
        rng = np.random.default_rng([seed, s, j, p, *recipe["stream"]])
        _part(mpc, make, world, kind, rng, s, path, recipe)
        log(f"{path.name}: played in {time.perf_counter() - t0:.0f} s")
    return path


def _kind(mpc, make, world, seed, s, j, kind, parts, log, recipe=SETS["oracle_long"]):
    """Stage s's kind j out of its parts in order (_played), until it has its share: the kept
    pairs' plays, each (its rows, its log margin, its teleport tag), in part and draw order; and
    the kind's summary. In a world with a teleport, a reached pair's tag is that none of the
    NO_TELEPORT plays without the teleport reached it, and a teleport kind keeps the tagged
    pairs alone."""
    plays, tried, reached, without = [], 0, 0, np.zeros(NO_TELEPORT, int)
    within = np.zeros(NO_TELEPORT, int)  # count, per play without, the pairs reached in the set's
    for p in range(MAX_PARTS):
        path = _played(mpc, make, world, seed, s, j, kind, p, parts, log, recipe)
        table = load(path)
        hits = np.flatnonzero(table["success"])  # take the part's reached pairs, in draw order
        tried, reached = tried + len(table["success"]), reached + len(hits)
        needed = np.zeros(len(hits), bool)
        if "teleport" in world and len(hits):
            bare = [load(path.with_name(f"{path.stem}-no-teleport{k}.npz"))
                    for k in range(NO_TELEPORT)]
            none = [t["success"] for t in bare]
            soon = [t["success"] & (np.bincount(t["episode"], minlength=len(hits))
                                    <= recipe["replans"]) for t in bare]  # in the set's replans
            without, needed = without + np.sum(none, 1), ~np.any(none, 0)
            within = within + np.sum(soon, 1)
        for e, tag in zip(hits, needed):
            rows = [{k: v[i] for k, v in table.items() if k in COLUMNS["success"]}
                    for i in np.flatnonzero(table["episode"] == e)]
            if tag or not kind.get("teleport"):
                plays.append((rows, float(table["margin"][e]), bool(tag)))
        if len(plays) >= kind["n"]:
            break
    else:
        raise ValueError(f"stage {s} kind {j}: {len(plays)} of {kind['n']} pairs after "
                         f"{MAX_PARTS} parts")
    summary = {**kind, "parts": p + 1, "tried": tried, "reached": reached}
    if "teleport" in world:  # count the reached pairs each play without the teleport reached
        summary["reached_without_teleport"] = without.tolist()
        summary["reached_without_teleport_within_replans"] = within.tolist()
    log(f"stage {s} kind {j}: {summary}")
    return plays[: kind["n"]], summary


def _log(line):
    print(line, flush=True)


def _tag(start, goal, n_objects, teleport, half=None):
    """The pair's tag: the objects whose goal pose is not their start pose, whether the oracle
    needs the teleport to reach it and, in a world with a rotated control, its half."""
    moved = [i for i in range(n_objects)
             if (start[2 + 3 * i : 5 + 3 * i] != goal[2 + 3 * i : 5 + 3 * i]).any()]
    return {"moved": moved, "teleport": teleport, **({} if half is None else {"half": half})}


def collect(env_cfg, mpc, make, seed, out_dir, log, only=None, goal_set="oracle_long"):
    """Per stage: its part of the oracle goals file, {"eval": [{"start", "goal"}], "eval_tags":
    [{"moved", "teleport"[, "half"]}]}, the kept pairs in kind order; the oracle's plays of them,
    (the eval's rows, each pair's log margin); and its summary. The parts are read from
    out_dir/parts, or played into it. only: the one kind to fill (the lists then hold that kind
    alone)."""
    stages, plays, summaries = [], [], []
    for s in range(len(env_cfg.curriculum) + 1):
        world = stage_world(env_cfg, s)
        rows, margins, tags, kinds = [], [], [], []
        kinds_ = _kinds(len(world["objects"]), "teleport" in world, SETS[goal_set]["all_move"],
                        "rotated_control" in world)
        for j, kind in enumerate(kinds_):
            if only in (None, j):
                mine, summary = _kind(mpc, make, world, seed, s, j, kind, out_dir / "parts", log,
                                      SETS[goal_set])
                for play, margin, teleport in mine:
                    rows += [{**row, "episode": len(margins)} for row in play]
                    margins.append(margin)
                    tags.append(_tag(play[0]["start"], play[0]["goal"], len(world["objects"]),
                                     teleport, kind.get("half")))
                kinds.append(summary)
        pairs = [(row["start"], row["goal"]) for row in rows if row["step"] == 0]
        stages.append({"eval": [{"start": start, "goal": goal} for start, goal in pairs],
                       "eval_tags": tags})
        plays.append((rows, margins))
        steps = np.bincount([row["episode"] for row in rows]) * mpc.frameskip  # count replans
        summaries.append({"stage": s, "kinds": kinds, "env_steps_to_goal": steps.tolist(),
                          "teleport": sum(tag["teleport"] for tag in tags)})
    return stages, plays, summaries


def fill(env_cfg, mpc, make, seed, out_dir, log, j, span, goal_set="oracle_long"):
    """Play kind j's missing parts span[0] .. span[1] - 1, per stage, whatever the parts before
    them hold: a kind with a low reach takes many parts, and jobs over spans apart play them
    at once."""
    for s in range(len(env_cfg.curriculum) + 1):
        world = stage_world(env_cfg, s)
        kind = _kinds(len(world["objects"]), "teleport" in world, SETS[goal_set]["all_move"],
                      "rotated_control" in world)[j]
        for p in range(*span):
            _played(mpc, make, world, seed, s, j, kind, p, out_dir / "parts", log, SETS[goal_set])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("environment", help="a conf/online/environment/ name")
    parser.add_argument("--set", required=True, choices=list(SETS), dest="goal_set",
                        help="the goal set: oracle_long (80 env steps), oracle_short (25)")
    parser.add_argument("--ckpt-base-path", required=True, help="the released model dir")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=32, help="simulator processes")
    parser.add_argument("--kind", type=int,
                        help="play this kind's parts alone: no goals file, kept plays or summary")
    parser.add_argument("--parts", type=int, nargs=2, metavar=("FIRST", "END"),
                        help="with --kind: play its missing parts FIRST .. END - 1 and stop")
    args = parser.parse_args()
    if args.parts is not None and (args.kind is None
                                   or not 0 <= args.parts[0] < args.parts[1] <= MAX_PARTS):
        parser.error(f"--parts takes --kind and 0 <= FIRST < END <= {MAX_PARTS}")
    env_cfg = OmegaConf.load(ENV_DIR / f"{args.environment}.yaml")
    mpc, make, _ = _planner(args.ckpt_base_path, args.workers)  # build the eval's MPC, as oracle
    eval_cfg = OmegaConf.load(ROOT / "conf" / "online" / "eval.yaml")
    plan = OmegaConf.to_container(OmegaConf.merge(
        OmegaConf.load(ROOT / "conf" / eval_cfg.plan_cfg), {"planner": eval_cfg.planner}
    ))
    recipe, short = SETS[args.goal_set], args.goal_set != "oracle_long"
    out_dir = ROOT / "eval_outputs" / (f"{args.goal_set}_goals" if short else "oracle_goals") \
        / args.environment  # the long set's dir keeps its name from before the sets
    settings = {
        "planner": {**plan["planner"], "max_iter": recipe["replans"]},
        "objective": plan["objective"],
        "seed": args.seed, "env_seed": EPISODE_SEED, "part": PART,
        "bounds": {"R": R, "R_AGENT": R_AGENT, "THETA_deg": math.degrees(THETA)},
        "world": {s: stage_world(env_cfg, s) for s in range(len(env_cfg.curriculum) + 1)},
    }
    if short:  # name the set and its agent's rule; the long set's settings stay as its dirs hold
        settings["goal_set"] = args.goal_set
        settings["bounds"] = {"R": R, "THETA_deg": math.degrees(THETA),
                              "agent_px": TELEPORT["agent"], "agent_cone_deg": TELEPORT["cone"]}
    if any("teleport" in world for world in settings["world"].values()):
        settings["teleport"] = {**TELEPORT, "plays_without": NO_TELEPORT}  # add the recipe
        if short:  # the plays without the teleport keep the long set's replans (the tag's rule)
            settings["teleport"]["replans_without"] = REPLANS
    save_config(out_dir / "config.yaml", settings)  # save the settings, or check the dir's
    if args.parts is not None:
        fill(env_cfg, mpc, make, args.seed, out_dir, _log, args.kind, args.parts, args.goal_set)
        return
    stages, plays, summaries = collect(env_cfg, mpc, make, args.seed, out_dir, _log, args.kind,
                                       args.goal_set)
    if args.kind is not None:
        return
    for s, (rows, margins) in enumerate(plays):
        save_success(out_dir / "success" / f"stage{s}.npz", [True] * len(margins), rows,
                     margin=margins, ckpt_stage=s)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    (out_dir / "summary.json").write_text(json.dumps(
        {"environment": args.environment, "commit": commit, "seed": args.seed,
         "stages": summaries}, indent=1) + "\n")
    write(ENV_DIR / f"{args.environment}.{args.goal_set}.goals.json", {"stages": stages})


if __name__ == "__main__":
    main()
