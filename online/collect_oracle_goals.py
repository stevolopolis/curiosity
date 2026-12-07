"""Collect an environment's oracle goals: per stage, N_PAIRS eval (start, goal) pairs drawn at
random and kept when the oracle reaches them within REPLANS replans (80 env steps, 20 under the
eval's 100).

Why: the environment's eval goals (online/collect.py) are its collector's play, the contact
policy's, so they favour the contact arm. No policy draws these. The oracle is
planning/oracle_hanqi.py's OracleMPC: the success eval's MPC over CEM with the simulator as the
model.

Per stage, in the stage's world (stage_world), from default_rng([seed, stage]):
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
3. Kinds (_kinds): the pairs split evenly over the nonempty sets of objects they move: square, all
   150 move the block; square_circle, 50 the square alone, 50 the circle alone, 50 both.
4. Keep: a kind's pairs are drawn and tried in parts, in order, until the kind has its share:
   part p draws PART pairs from default_rng([seed, stage, kind, p]) and plays them as one
   OracleMPC loop (its _loop, run's loop, which also returns the executed actions), with the
   success eval's settings (conf/online/eval.yaml over its plan_cfg: CEM 200 samples, 10
   iterations, top 30, horizon 25 env steps, 5 env steps a replan, the staged objective) but
   REPLANS replans, each env prepared with EPISODE_SEED (as collect.py's; the env seed draws
   kicks alone, and these worlds have none) and CEM's draws seeded from the part's generator. A
   pair is kept when a replan ends within eval_state's tolerance of its goal, in part and draw
   order. A part depends on the seed and its own indices alone, and a part whose file exists is
   read, not played again: --kind plays one kind's parts and stops, so the kinds can run as
   parallel jobs, a job that ends early is carried on by the next, and the run without --kind
   plays what is missing and writes the files. A kind short after MAX_PARTS parts raises.

Writes conf/online/environment/<name>.oracle.goals.json, {"stages": [{"eval": [{"start", "goal"},
...], "eval_tags": [{"moved": [the objects whose goal pose is not their start pose], "teleport":
false}, ...]}]} (environment.write's format; the yaml names it under oracle_goals), the pairs in
kind order; and, as oracle_eval_hanqi.py writes its own (run outputs, not committed), in
eval_outputs/oracle_goals/<name>/: config.yaml, the settings; parts/stage<s>-kind<j>-part<p>.npz,
the oracle's plays of a part's PART pairs, reached or not, in the eval's format
(online/trajectory.py: per pair success and log margin; a row per pair and replan, up to its
success, the executed actions replayed from the start); per stage success/stage<k>.npz, the
kept pairs' plays out of the parts, in the same format; summary.json, per stage and kind the
parts read and their pairs tried and reached, and each kept pair's env steps to its goal.

usage (repo root, ts env, CPU):
  python -m online.collect_oracle_goals <environment name> --ckpt-base-path <release model dir>
      [--seed 0] [--workers 32] [--kind <index in _kinds' order>]
"""

import argparse
import itertools
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from env.pusht.pusht_env import marker_box
from online.collect import START_MARGIN, _pose_xy, _rest
from online.collect_oracle_hanqi import _hard, _planner
from online.environment import (
    AGENT_RADIUS, ARENA, ENV_DIR, EPISODE_SEED, MIN_EVAL, WALLS, block_polygons, stage_world,
    write,
)
from online.trajectory import COLUMNS, load, save_config, save_success

ROOT = Path(__file__).resolve().parents[1]
N_PAIRS = MIN_EVAL  # pairs per stage
REPLANS = 16  # the oracle's replans to reach a goal: 80 env steps, 20 under the eval's 100
R, THETA = 150.0, np.pi / 4  # bound a moved object's goal: px shifted, rad turned
R_AGENT = 150.0  # bound the agent: px from a moved object's centre, at the start and the goal
PART = 50  # pairs a part draws and plays as one batch
MAX_PARTS = 100  # parts before a kind gives up


def _kinds(n_objects):
    """The kinds of pair, each the objects it moves, N_PAIRS split evenly over the nonempty sets of
    objects (the first kinds take the remainder): [{"moved", "n"}]."""
    sets = [list(c) for k in range(1, n_objects + 1)
            for c in itertools.combinations(range(n_objects), k)]
    return [{"moved": m, "n": N_PAIRS // len(sets) + (j < N_PAIRS % len(sets))}
            for j, m in enumerate(sets)]


def _fits(state, bodies, keep_off):
    """The state's poses fit as a rest's do (collect.py's _rest): each body (its polygon in its body
    frame) START_MARGIN px inside the walls' inner faces and clear of the others and of
    keep_off's polygons (a teleport's marker), the agent in ARENA and clear of the bodies."""
    lo, hi = WALLS[0] + START_MARGIN, WALLS[1] - START_MARGIN
    placed = []
    for i, body in enumerate(bodies):
        xy = _pose_xy(body, *state[2 + 3 * i : 5 + 3 * i])
        polygon = Polygon(xy)
        if xy.min() < lo or xy.max() > hi or any(polygon.intersects(p)
                                                 for p in [*keep_off, *placed]):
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


def _pair(rng, bodies, objects, moved, keep_off):
    """A (start, goal) pair that moves the objects `moved` (the module's steps 1 and 2), every
    object clear of keep_off's polygons (a teleport's marker)."""
    start = _rest(bodies, rng, keep_off)
    first, last = rng.choice(moved, 2)  # the moved objects the agent starts near and ends near
    while True:  # draw the agent's start until it fits
        start[:2] = _near(rng, start[2 + 3 * first : 4 + 3 * first])
        if _fits(start, bodies, keep_off):
            break
    while True:  # draw the goal until it fits and needs each move
        goal = start.copy()
        for i in moved:
            r, phi = R * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)  # uniform in the disk
            goal[2 + 3 * i : 4 + 3 * i] += r * np.cos(phi), r * np.sin(phi)
            if objects[i]["shape"] != "circle":
                goal[4 + 3 * i] = (goal[4 + 3 * i] + rng.uniform(-THETA, THETA)) % (2 * np.pi)
        goal[:2] = _near(rng, goal[2 + 3 * last : 4 + 3 * last])
        if _fits(goal, bodies, keep_off) and all(_moves(start, goal, i, objects[i]) for i in moved):
            return start, goal


def _attempt(mpc, make, world, pairs, cem_seed):
    """The oracle's plays toward each pair's goal, the pairs as one batch of OracleMPC's loop for
    REPLANS replans, a goal's play stopping at its success: per pair, the replan it was reached
    at (None if never), its executed env actions (T, 2) and its final env state."""
    goals = [{"world": world, "seed": EPISODE_SEED, "init_state": start, "goal_state": goal}
             for start, goal in pairs]
    envs = []
    for g in goals:  # each pair's env at its start in the world, as the eval's
        env = make()
        env.update_env(world)
        env.prepare(EPISODE_SEED, g["init_state"])
        envs.append(env)
    out = mpc._loop(goals, envs, cem_seed, REPLANS, stop_at_goal=True)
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


def _part(mpc, make, world, moved, rng, stage, path):
    """One part: PART pairs that move `moved`, drawn from rng, and the oracle's plays of them as
    one batch, written to path in the eval's format: per pair its success and log margin, and a
    row per replan of its play."""
    objects = world["objects"]
    bodies = [unary_union([Polygon(p) for p in block_polygons(o)]) for o in objects]
    keep_off = [marker_box(world["teleport"]["marker"])] if "teleport" in world else []
    pairs = [_pair(rng, bodies, objects, moved, keep_off) for _ in range(PART)]
    hits, actions, finals = _attempt(mpc, make, world, pairs, int(rng.integers(2**31)))
    env = make()
    env.update_env(world)
    rows, margins = [], []
    for g, ((start, goal), a, final) in enumerate(zip(pairs, actions, finals)):
        mine, margin = _rows(env, start, goal, a, final, mpc.frameskip, g, stage)
        rows += mine
        margins.append(margin)
    save_success(path, [hit is not None for hit in hits], rows, margin=margins, ckpt_stage=stage)


def _kind(mpc, make, world, seed, s, j, kind, parts, log):
    """Stage s's kind j out of its parts in order (parts/stage<s>-kind<j>-part<p>.npz: read, or
    played and written when missing), until it has its share: the kept pairs' plays, each (its
    rows, its log margin), in part and draw order; and the kind's summary. log(line) reports each
    part played."""
    plays, tried, reached = [], 0, 0
    for p in range(MAX_PARTS):
        path = parts / f"stage{s}-kind{j}-part{p}.npz"
        if not path.exists():
            t0 = time.perf_counter()
            _part(mpc, make, world, kind["moved"], np.random.default_rng([seed, s, j, p]), s, path)
            log(f"{path.name}: played in {time.perf_counter() - t0:.0f} s")
        table = load(path)
        tried, reached = tried + len(table["success"]), reached + int(table["success"].sum())
        for e in np.flatnonzero(table["success"]):  # the part's reached pairs, in draw order
            rows = [{k: v[i] for k, v in table.items() if k in COLUMNS["success"]}
                    for i in np.flatnonzero(table["episode"] == e)]
            plays.append((rows, float(table["margin"][e])))
        if len(plays) >= kind["n"]:
            break
    else:
        raise ValueError(f"stage {s} kind {j}: {len(plays)} of {kind['n']} pairs after "
                         f"{MAX_PARTS} parts")
    log(f"stage {s} kind {j} {kind['moved']}: {reached} of {tried} reached, {p + 1} parts")
    return plays[: kind["n"]], {**kind, "parts": p + 1, "tried": tried, "reached": reached}


def _tag(start, goal, n_objects):
    """The pair's tag: the objects whose goal pose is not their start pose; no teleport."""
    moved = [i for i in range(n_objects)
             if (start[2 + 3 * i : 5 + 3 * i] != goal[2 + 3 * i : 5 + 3 * i]).any()]
    return {"moved": moved, "teleport": False}


def collect(env_cfg, mpc, make, seed, out_dir, log, only=None):
    """Per stage: its part of the oracle goals file, {"eval": [{"start", "goal"}], "eval_tags":
    [{"moved", "teleport"}]}, the kept pairs in kind order; the oracle's plays of them, (the
    eval's rows, each pair's log margin); and its summary. The parts are read from out_dir/parts,
    or played into it. only: the one kind to fill (the lists then hold that kind alone)."""
    stages, plays, summaries = [], [], []
    for s in range(len(env_cfg.curriculum) + 1):
        world = stage_world(env_cfg, s)
        rows, margins, kinds = [], [], []
        for j, kind in enumerate(_kinds(len(world["objects"]))):
            if only in (None, j):
                mine, summary = _kind(mpc, make, world, seed, s, j, kind, out_dir / "parts", log)
                for play, margin in mine:
                    rows += [{**row, "episode": len(margins)} for row in play]
                    margins.append(margin)
                kinds.append(summary)
        pairs = [(row["start"], row["goal"]) for row in rows if row["step"] == 0]
        stages.append({"eval": [{"start": start, "goal": goal} for start, goal in pairs],
                       "eval_tags": [_tag(start, goal, len(world["objects"]))
                                     for start, goal in pairs]})
        plays.append((rows, margins))
        steps = np.bincount([row["episode"] for row in rows]) * mpc.frameskip  # a row a replan
        summaries.append({"stage": s, "kinds": kinds, "env_steps_to_goal": steps.tolist()})
    return stages, plays, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("environment", help="a conf/online/environment/ name")
    parser.add_argument("--ckpt-base-path", required=True, help="the released model dir")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=32, help="simulator processes")
    parser.add_argument("--kind", type=int, help="play this kind's parts alone, write no file")
    args = parser.parse_args()
    env_cfg = OmegaConf.load(ENV_DIR / f"{args.environment}.yaml")
    mpc, make, _ = _planner(args.ckpt_base_path, args.workers)  # build the eval's MPC, as oracle
    eval_cfg = OmegaConf.load(ROOT / "conf" / "online" / "eval.yaml")
    plan = OmegaConf.to_container(OmegaConf.merge(
        OmegaConf.load(ROOT / "conf" / eval_cfg.plan_cfg), {"planner": eval_cfg.planner}
    ))
    out_dir = ROOT / "eval_outputs" / "oracle_goals" / args.environment
    save_config(out_dir / "config.yaml", {  # save the settings, or check the dir's
        "planner": {**plan["planner"], "max_iter": REPLANS}, "objective": plan["objective"],
        "seed": args.seed, "env_seed": EPISODE_SEED, "part": PART,
        "bounds": {"R": R, "R_AGENT": R_AGENT, "THETA_deg": math.degrees(THETA)},
        "world": {s: stage_world(env_cfg, s) for s in range(len(env_cfg.curriculum) + 1)},
    })
    stages, plays, summaries = collect(env_cfg, mpc, make, args.seed, out_dir,
                                       lambda line: print(line, flush=True), args.kind)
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
    write(ENV_DIR / f"{args.environment}.oracle.goals.json", {"stages": stages})


if __name__ == "__main__":
    main()
