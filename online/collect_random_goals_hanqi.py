"""Collect an environment's random eval goals that the oracle reaches (Hanqi, 2026-12-09).

The standard eval pairs come from 25 env steps of play: the release's draws (square) or the
contact collector's (online/collect.py), so the goals lie where that play goes. Here both ends
are drawn at random, and a pair is kept only if the oracle reaches it fast:

1. Draw: `candidates` pairs from default_rng([seed, stage, SPLIT_INDEX]). The start is a random
   rest (collect.py's _rest: each object at a random pose START_MARGIN px inside the walls, clear
   of the others; the agent at rest at a random spot in ARENA clear of them). The goal is local
   (_local_goal): each object uniformly within `radius` px of its start position, turned
   uniformly within `max_turn_deg` of its start angle (default any angle), inside the same
   margin and clear of the others; the agent uniformly within `agent_radius` px of its start
   (default anywhere in ARENA; negative: within -agent_radius px of a random object's goal
   centre, as a push ends beside its block), clear of them. The play-derived goals end with the
   agent 55-75 px from a block's centre, and pilots with the agent's goal far from the blocks
   kept 0-15%: the 20 px check on the agent's position is what the oracle misses. With
   `movers`, only that many objects (a random subset) move and the others keep their start
   pose: in square_circle's play-derived goals one object moves in 112 of 150 pairs, and moving
   both kept 4% in a pilot. radius <= 0 draws the goal as an independent rest instead: in a pilot
   (100 pairs each) the oracle reached 15% of those on square and 1% on square_circle, so
   independent goals are mostly out of reach. check_state on both ends; no pair whose start
   already meets its goal (eval_state).
2. Oracle: oracle_eval_hanqi.py's OracleMPC (the eval's MPC over CEM, the simulator as the model)
   plans every pair under conf/online/eval.yaml's settings, max_iter replans included, and
   records the replan at which each pair is reached. A replan's plan does not depend on the
   budget left, so "reached by replan k" is the same under any max_iter >= k.
3. Keep: the first `keep` pairs, in draw order, that the oracle reaches within `max_replan`
   replans. The eval then has its full max_iter (20 by default) for each: a buffer of
   max_iter / max_replan times the oracle's need.

Writes conf/online/environment/<name>.random.goals.json: the environment's own train pairs
(stream targets, unchanged) and the kept eval pairs; and eval_outputs/random_goals_hanqi/<name>/
meta.json: per candidate its start, goal, reach replan (null: not within max_iter), and the
largest object displacement and rotation from start to goal; and the settings and counts.
A run scores on these with online_eval.py goals=<name>.random.goals.json variant=<name>.

usage (worktree root, CPU):
  python -m online.collect_random_goals_hanqi <environment name> --ckpt-base-path <release dir>
      [--candidates 300] [--keep 150] [--max-replan 10] [--radius 120] [--seed 0]
      [--workers 16]
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import gym
import numpy as np
from omegaconf import OmegaConf
from shapely.geometry import Polygon
from shapely.ops import unary_union

from env.pusht.pusht_wrapper import PushTWrapper
from shapely.geometry import Point

from online.collect import START_MARGIN, _rest
from online.environment import (
    AGENT_RADIUS, ENV_DIR, block_polygons, check_state, load, stage_world, write,
)
from online.policies import ARENA, WALLS
from plan import segments_dset
from planning.oracle_hanqi import OracleMPC
from preprocessor import Preprocessor

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "conf"
SPLIT_INDEX = 4  # collect.py draws splits 0-2, collect_oracle_hanqi.py 3
TRIES = 1000  # draws per object before a goal gives up and its pair is drawn again


def _local_goal(bodies, start, rng, radius, max_turn, agent_radius, movers=None):
    """A goal near start: each body uniformly within radius px of its start position, turned
    uniformly within max_turn rad of its start angle (None: any angle), inside _rest's margin
    and clear of the bodies placed before it; the agent uniformly within agent_radius px of its
    start (None: anywhere in ARENA; negative: within -agent_radius px of a random body's goal
    centre, as a push ends beside its block), inside ARENA and clear of them all. None if something does
    not fit. movers: how many bodies move (a random subset; None: all); the others keep their
    start pose, and a negative agent_radius places the agent beside a moved one."""
    lo, hi = WALLS[0] + START_MARGIN, WALLS[1] - START_MARGIN
    poses, placed = [], []
    moving = set(range(len(bodies))) if movers is None else set(
        rng.choice(len(bodies), size=movers, replace=False).tolist())
    for i, body in enumerate(bodies):
        sx, sy = start[2 + 3 * i], start[3 + 3 * i]
        if i not in moving:  # its start pose, as placed at the start
            angle = start[4 + 3 * i]
            c, s = np.cos(angle), np.sin(angle)
            xy = np.array(body.exterior.coords) @ np.array([[c, s], [-s, c]]) + (sx, sy)
            poses += [sx, sy, angle]
            placed.append(Polygon(xy))
            continue
        for _ in range(TRIES):
            r, phi = radius * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            turn = rng.uniform(0, 2 * np.pi) if max_turn is None else rng.uniform(-max_turn, max_turn)
            angle = turn if max_turn is None else (start[4 + 3 * i] + turn) % (2 * np.pi)
            x, y = sx + r * np.cos(phi), sy + r * np.sin(phi)
            c, s = np.cos(angle), np.sin(angle)
            xy = np.array(body.exterior.coords) @ np.array([[c, s], [-s, c]]) + (x, y)
            polygon = Polygon(xy)
            if xy.min() >= lo and xy.max() <= hi and not any(polygon.intersects(p) for p in placed):
                break
        else:
            return None
        poses += [x, y, angle]
        placed.append(polygon)
    for _ in range(TRIES):
        if agent_radius is None:
            agent = rng.uniform(*ARENA, 2)
        elif agent_radius < 0:  # beside an object: within -agent_radius px of a random one's centre
            i = int(rng.choice(sorted(moving)))
            r, phi = -agent_radius * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            agent = np.array(poses[3 * i: 3 * i + 2]) + r * np.array([np.cos(phi), np.sin(phi)])
        else:
            r, phi = agent_radius * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            agent = start[:2] + r * np.array([np.cos(phi), np.sin(phi)])
        inside = ARENA[0] <= agent.min() and agent.max() <= ARENA[1]
        if inside and min(p.distance(Point(agent)) for p in placed) >= AGENT_RADIUS:
            return np.array([*agent, *poses, 0, 0], np.float32)
    return None


def draw_pairs(env_cfg, stage, n, seed, radius, max_turn=None, agent_radius=None, movers=None):
    """n random (start, goal) pairs in the stage's world (a local goal within radius px, or an
    independent rest for radius <= 0), each state taken by check_state, no start meeting its
    goal."""
    world = PushTWrapper(with_velocity=True)
    info = stage_world(env_cfg, stage)
    world.update_env(info)
    bodies = [unary_union([Polygon(p) for p in block_polygons(o)]) for o in info["objects"]]
    rng = np.random.default_rng([seed, stage, SPLIT_INDEX])
    pairs = []
    while len(pairs) < n:
        start = _rest(bodies, rng)
        goal = _rest(bodies, rng) if radius <= 0 else _local_goal(bodies, start, rng, radius, max_turn,
                                                                       agent_radius, movers)
        if goal is None:
            continue
        try:
            check_state(world, env_cfg, "start", start)
            check_state(world, env_cfg, "goal", goal)
        except ValueError:
            continue
        if world.eval_state(goal, start)["success"]:
            continue
        pairs.append({"start": start, "goal": goal})
    return pairs


def _motion(start, goal, objects):
    """The largest object displacement (px) and rotation (rad, a circle's left out)."""
    move, turn = 0.0, 0.0
    for i, o in enumerate(objects):
        move = max(move, float(np.linalg.norm(goal[2 + 3 * i: 4 + 3 * i] - start[2 + 3 * i: 4 + 3 * i])))
        if o["shape"] != "circle":
            d = abs((goal[4 + 3 * i] - start[4 + 3 * i] + np.pi) % (2 * np.pi) - np.pi)
            turn = max(turn, float(d))
    return move, turn


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("environment")
    p.add_argument("--ckpt-base-path", required=True)
    p.add_argument("--candidates", type=int, default=300)
    p.add_argument("--keep", type=int, default=150)
    p.add_argument("--max-replan", type=int, default=10)
    p.add_argument("--radius", type=float, default=120.0,
                   help="px: each object's goal within this of its start; <= 0: independent")
    p.add_argument("--movers", type=int, default=None,
                   help="objects moved per goal, a random subset (default: all)")
    p.add_argument("--max-turn-deg", type=float, default=None,
                   help="each object's goal angle within this of its start's (default: any)")
    p.add_argument("--agent-radius", type=float, default=None,
                   help="px: the agent's goal within this of its start (default: anywhere); "
                        "negative: within -this of a random object's goal centre")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--stage", type=int, default=0)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--no-write", action="store_true", help="meta.json only (a pilot)")
    args = p.parse_args()

    env_cfg = OmegaConf.load(ENV_DIR / f"{args.environment}.yaml")
    model_cfg = OmegaConf.load(Path(args.ckpt_base_path) / "hydra.yaml")
    eval_cfg = OmegaConf.load(CONF / "online" / "eval.yaml")
    plan = OmegaConf.to_container(
        OmegaConf.merge(OmegaConf.load(CONF / eval_cfg.plan_cfg), {"planner": eval_cfg.planner}))
    dset = segments_dset(model_cfg)
    preprocessor = Preprocessor(
        action_mean=dset.action_mean, action_std=dset.action_std, state_mean=dset.state_mean,
        state_std=dset.state_std, proprio_mean=dset.proprio_mean, proprio_std=dset.proprio_std,
        transform=dset.transform)
    env_tuple = (model_cfg.env.name, list(model_cfg.env.args), dict(model_cfg.env.kwargs))
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    seed = eval_cfg.seed
    if args.max_replan > plan["planner"]["max_iter"]:
        raise ValueError("max_replan exceeds the eval's max_iter")

    t0 = time.perf_counter()
    pairs = draw_pairs(env_cfg, args.stage, args.candidates, args.seed, args.radius,
                       None if args.max_turn_deg is None else np.deg2rad(args.max_turn_deg),
                       args.agent_radius, args.movers)
    world = stage_world(env_cfg, args.stage)
    goals, envs = [], []
    for n, pair in enumerate(pairs):
        g = {"world": world, "seed": seed * n + 1, "init_state": pair["start"],
             "goal_state": pair["goal"]}
        env = gym.make(env_tuple[0], *env_tuple[1], **env_tuple[2]).unwrapped
        env.update_env(world)
        env.prepare(g["seed"], g["init_state"])
        goals.append(g)
        envs.append(env)
    mpc = OracleMPC(plan["planner"], plan["objective"], model_cfg.frameskip, preprocessor,
                    env_tuple, args.workers, "known")
    reached, gap, _ = mpc.run(goals, envs, seed)
    t_oracle = time.perf_counter() - t0

    records = []
    for pair, r in zip(pairs, reached):
        move, turn = _motion(pair["start"], pair["goal"], world["objects"])
        records.append({"start": pair["start"].tolist(), "goal": pair["goal"].tolist(),
                        "reached_replan": r, "move_px": move, "turn_rad": turn})
    kept = [r for r in records
            if r["reached_replan"] is not None and r["reached_replan"] <= args.max_replan]
    summary = {
        "environment": args.environment, "stage": args.stage, "commit": commit,
        "seed": args.seed, "split_index": SPLIT_INDEX, "radius": args.radius, "max_turn_deg": args.max_turn_deg,
        "agent_radius": args.agent_radius, "movers": args.movers, "candidates": len(records),
        "oracle_max_iter": plan["planner"]["max_iter"], "max_replan": args.max_replan,
        "reached_any": sum(r["reached_replan"] is not None for r in records),
        "reached_within_max_replan": len(kept), "keep": args.keep,
        "max_pred_gap_px": float(np.max(gap)), "t_s": t_oracle, "workers": args.workers,
    }
    out = Path(args.out_dir or ROOT / "eval_outputs" / "random_goals_hanqi" / args.environment)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps({"summary": summary, "pairs": records}) + "\n")
    print(json.dumps(summary))
    if args.no_write:
        return
    if len(kept) < args.keep:
        raise SystemExit(f"only {len(kept)} of {len(records)} pairs reached within "
                         f"{args.max_replan} replans; draw more candidates")
    own = load(env_cfg, "goals")["stages"]
    stages = [{"train": s["train"], "eval": s["eval"]} for s in own]
    stages[args.stage]["eval"] = [{"start": r["start"], "goal": r["goal"]}
                                  for r in kept[: args.keep]]
    path = ENV_DIR / f"{args.environment}.random.goals.json"
    write(path, {"stages": stages})
    print(f"wrote {path}: {args.keep} eval pairs (of {len(kept)} reached within "
          f"{args.max_replan} replans, {len(records)} drawn)")


if __name__ == "__main__":
    main()
