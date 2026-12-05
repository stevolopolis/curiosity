"""Collect an environment's oracle held-out set: per stage, segments of the oracle's goal-directed
play, in the held-out file format that online_train.py's held-out losses read.

Why: the world-model papers this repo builds on test on held-out goal-directed play, not on the
play of the policy under test. Steven's held-out segments (online/collect.py) are the scripted
contact policy's play, the same policy as the contact baseline, so contact's training data looks
like its test data. No human expert plays these worlds; the oracle (planning/oracle_hanqi.py:
the success eval's MPC over CEM, with the simulator as the model) is the closest stand-in.

Per stage, in the stage's world (stage_world):
1. Pairs: `pairs` (start, goal) pairs by collect.py's own recipe and checks (its _episodes: the
   collector's play from a seeded random rest, `warmup` env steps to the start, `pair_steps` more
   to the goal; check_state on both; no start that already meets its goal), drawn `pairs` at a
   time from the seeds [seed, stage, SPLIT_INDEX, batch], batch 0, 1, ... collect.py's splits
   draw from [seed, stage, 0..2] (train, eval, heldout), so these share no episode with them;
   the script also checks that no state is one of the goals or held-out files' own. Only hard
   pairs are kept (_hard): the goal holds some object outside eval_state's tolerance of its
   start pose, so no play reaches the goal without moving an object, as AdaJEPA kept only test
   trajectories with a contact. A world without a recipe (square: its files are the release's
   draws) uses DEFAULT_RECIPE, the other worlds' recipe.
2. Play: from each start, in an env prepared with EPISODE_SEED (as the held-out replay prepares
   it, so kicks replay), the oracle plays toward the goal for exactly SEGMENT_STEPS env steps
   (SEGMENT_STEPS / n_taken_actions chunks, replanning every chunk with the success eval's CEM
   settings, kicks known), with the goal as a deadline: each replan plans only the chunks left
   and scores a plan by its state at the segment's end (OracleMPC.play). The eval's planning
   instead aims 25 env steps past each replan, past the segment's end: played that way, the
   oracle mostly moved the agent and left the objects in place. It goes on acting once it
   reaches the goal. Each pair is played once per CEM seed in `cem_seeds`.
3. Check: each segment replayed as probe_segments replays it (env.rollout from its start with
   EPISODE_SEED) must end where the oracle's play ended (max position gap <= REPLAY_TOL px).

Writes conf/online/environment/<name>.oracle.heldout.json ({"stages": [{"segments": [{"start",
"actions"}]}]}, as collect.py writes), once it reads back as played; and in
eval_outputs/oracle_heldout_hanqi/<name>/ (run outputs, not committed) its per-segment record
meta.json (pair, CEM seed, goal, reached, final margin) and summary.json, per stage: how many
pairs were drawn and how many of them were hard, the oracle's reach rate, and per object how far
it moves over a
segment (median px) and the share of segments in which the agent touches it, in the oracle's
segments, in the contact play of the same pairs, and in the environment's own held-out
segments. A run logs the oracle set in place of
its own with environment.heldout=<name>.oracle.heldout.json; heldout_eval_hanqi.py scores a
checkpoint on both.

usage (worktree root, CPU):
  python -m online.collect_oracle_hanqi <environment name> --ckpt-base-path <release model dir>
      [--pairs 100] [--cem-seeds 0 1] [--seed 0] [--workers 16]
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import gym
import numpy as np
from omegaconf import OmegaConf
from shapely.geometry import Polygon
from shapely.ops import unary_union

from online.collect import SEGMENT_STEPS, _episodes
from online.environment import (
    ENV_DIR, EPISODE_SEED, block_polygons, load, stage_world, validate, write,
)
from plan import segments_dset
from planning.oracle_hanqi import ANGLE_TOL, POS_TOL, OracleMPC, position_index
from preprocessor import Preprocessor

ROOT = Path(__file__).resolve().parents[1]
SPLIT_INDEX = 3  # collect.py's train, eval and heldout draw from split indices 0, 1, 2
DEFAULT_RECIPE = {"warmup": 50, "pair_steps": 25}  # the four new worlds' recipe
REPLAY_TOL = 1e-3  # px: a replayed segment's end against the oracle's play
MOVE_PX = 1.0  # px an object must move over a segment to count as moved
MAX_BATCHES = 20  # batches of drawn pairs before a stage gives up on enough hard ones


def _hard(start, goal, objects):
    """The goal holds some object outside eval_state's tolerance of its start pose (its xy
    POS_TOL px or more away, or, not a circle, its angle ANGLE_TOL or more off), so no play
    reaches the goal without moving an object."""
    for i, obj in enumerate(objects):
        xy = slice(2 + 3 * i, 4 + 3 * i)
        if np.linalg.norm(np.asarray(goal[xy]) - np.asarray(start[xy])) >= POS_TOL:
            return True
        a = 4 + 3 * i
        turn = abs((goal[a] - start[a] + np.pi) % (2 * np.pi) - np.pi)
        if obj["shape"] != "circle" and turn >= ANGLE_TOL:
            return True
    return False


def _hard_pairs(env, bodies, env_cfg, where, n, seed, objects):
    """n hard pairs (_hard), drawn n at a time by _episodes from [*seed, batch], in draw order;
    how many were drawn, and how many of those were hard."""
    pairs, drawn = [], 0
    for batch in range(MAX_BATCHES):
        episodes = _episodes(env, bodies, env_cfg, where, n, env_cfg.recipe.pair_steps,
                             [*seed, batch])
        drawn += len(episodes)
        pairs += [p for p in episodes if _hard(p["start"], p["end"], objects)]
        if len(pairs) >= n:
            return pairs[:n], drawn, len(pairs)
    raise ValueError(f"{where}: {len(pairs)} hard pairs of {drawn} drawn, fewer than {n}")


def _planner(ckpt_base_path, workers):
    """The success eval's MPC settings (conf/online/eval.yaml over its plan_cfg) as an OracleMPC,
    and the env factory, from the release's hydra.yaml."""
    model_cfg = OmegaConf.load(Path(ckpt_base_path) / "hydra.yaml")
    eval_cfg = OmegaConf.load(ROOT / "conf" / "online" / "eval.yaml")
    plan = OmegaConf.to_container(OmegaConf.merge(
        OmegaConf.load(ROOT / "conf" / eval_cfg.plan_cfg), {"planner": eval_cfg.planner}
    ))
    dset = segments_dset(model_cfg)
    preprocessor = Preprocessor(
        action_mean=dset.action_mean, action_std=dset.action_std,
        state_mean=dset.state_mean, state_std=dset.state_std,
        proprio_mean=dset.proprio_mean, proprio_std=dset.proprio_std,
        transform=dset.transform,
    )
    env_cfg = (model_cfg.env.name, list(model_cfg.env.args), dict(model_cfg.env.kwargs))
    mpc = OracleMPC(plan["planner"], plan["objective"], model_cfg.frameskip, preprocessor,
                    env_cfg, workers)
    make = lambda: gym.make(env_cfg[0], *env_cfg[1], **env_cfg[2]).unwrapped  # noqa: E731
    n_taken = plan["planner"]["n_taken_actions"]  # env steps per chunk
    if SEGMENT_STEPS % n_taken:
        raise ValueError(f"a segment's {SEGMENT_STEPS} env steps are not whole chunks of {n_taken}")
    return mpc, make, SEGMENT_STEPS // n_taken


def _states_of(files, s):
    """Every state the stage's goals and held-out files hold, as tuples of float32s."""
    goals, heldout = files
    out = {tuple(np.float32(p[k]).tolist()) for split in ("train", "eval")
           for p in goals["stages"][s][split] for k in ("start", "goal")}
    return out | {tuple(np.float32(seg["start"]).tolist()) for seg in heldout["stages"][s]["segments"]}


def _moves(env, world, segments):
    """Each segment replayed as probe_segments replays it (env.rollout's prepare, then step):
    per segment, how far each object moves start to end (px), the env steps in which the agent
    touches each object, and the end state."""
    env.update_env(world)
    moves, touches, ends = [], [], []
    n = len(world["objects"])
    xy = lambda st: np.array([st[2 + 3 * i: 4 + 3 * i] for i in range(n)])  # noqa: E731
    for seg in segments:
        _, start = env.prepare(EPISODE_SEED, np.asarray(seg["start"], np.float32))
        touched = np.zeros(n, dtype=int)
        for a in np.asarray(seg["actions"], np.float32):
            _, _, _, info = env.step(a)
            touched += ~np.isnan(info["contacts"][0, 1:-1, 0])  # the agent's with each object
        moves.append(np.linalg.norm(xy(info["state"]) - xy(start), axis=-1))
        touches.append(touched)
        ends.append(info["state"])
    return np.array(moves), np.array(touches), ends


def _move_summary(moves, touches):
    """Per object: the median px moved over a segment, the share of segments that move it more
    than MOVE_PX, the share in which the agent touches it, and the median env steps touching."""
    return {"median_px": np.median(moves, axis=0).round(2).tolist(),
            "moved_share": (moves > MOVE_PX).mean(axis=0).round(3).tolist(),
            "touched_share": (touches > 0).mean(axis=0).round(3).tolist(),
            "median_touch_steps": np.median(touches, axis=0).tolist()}


def collect(name, ckpt_base_path, n_pairs, cem_seeds, seed, workers):
    env_cfg = OmegaConf.load(ENV_DIR / f"{name}.yaml")
    validate(env_cfg, 2000, 20)
    if env_cfg.get("recipe") is None:
        env_cfg = OmegaConf.merge(env_cfg, {"recipe": DEFAULT_RECIPE})
    mpc, make, n_replans = _planner(ckpt_base_path, workers)
    files = (load(env_cfg, "goals"), load(env_cfg, "heldout"))
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    stages, meta, summary = [], [], {"environment": name, "commit": commit, "seed": seed,
                                     "split_index": SPLIT_INDEX, "cem_seeds": cem_seeds,
                                     "recipe": OmegaConf.to_container(env_cfg.recipe),
                                     "stages": []}
    replay_env = make()
    for s in range(len(env_cfg.curriculum) + 1):
        t0 = time.perf_counter()
        world = stage_world(env_cfg, s)
        bodies = [unary_union([Polygon(p) for p in block_polygons(o)]) for o in world["objects"]]
        pair_env = make()
        pair_env.update_env(world)
        pairs, drawn, hard = _hard_pairs(pair_env, bodies, env_cfg, f"{name} stage {s} oracle",
                                         n_pairs, [seed, s, SPLIT_INDEX], world["objects"])
        theirs = _states_of(files, s)
        shared = sum(tuple(np.float32(p[k]).tolist()) in theirs
                     for p in pairs for k in ("start", "end"))
        if shared:
            raise ValueError(f"{name} stage {s}: {shared} pair states are in the goals or "
                             f"held-out files")
        goals = [{"world": world, "seed": EPISODE_SEED, "init_state": p["start"],
                  "goal_state": p["end"]} for p in pairs]
        segments, rows = [], []
        for cem_seed in cem_seeds:
            envs = []
            for g in goals:  # each pair's env at its start, prepared as the held-out replay is
                env = make()
                env.update_env(world)
                env.prepare(EPISODE_SEED, g["init_state"])
                envs.append(env)
            out = mpc.play(goals, envs, cem_seed, n_replans)
            for i, g in enumerate(goals):
                actions = out["actions"][i]
                if actions.shape != (SEGMENT_STEPS, 2):
                    raise ValueError(f"{name} stage {s}: a play of {actions.shape} actions")
                segments.append({"start": g["init_state"], "actions": actions})
                ev = envs[i].eval_state(g["goal_state"], out["final_state"][i])
                rows.append({"pair": i, "cem_seed": cem_seed, "goal": g["goal_state"].tolist(),
                             "reached_replan": out["reached"][i],
                             "final_success": bool(ev["success"]),
                             "final_margin": float(ev["margin"]),
                             "final_state": np.asarray(out["final_state"][i]).tolist(),
                             "max_pred_gap_px": float(out["pred_gap"][i]),
                             "kicked_env_steps": int(out["kicks"][i])})
        oracle_moves, oracle_touches, ends = _moves(replay_env, world, segments)
        pos = position_index(len(world["objects"]))
        replay_gap = max(float(np.abs(np.asarray(e)[pos] - np.asarray(r["final_state"])[pos]).max())
                         for e, r in zip(ends, rows))
        if replay_gap > REPLAY_TOL:
            raise ValueError(f"{name} stage {s}: a replayed segment ends {replay_gap:.3g} px from "
                             f"the oracle's play")
        contact = _moves(replay_env, world, pairs)[:2]  # the same pairs' contact play
        own_set = _moves(replay_env, world, files[1]["stages"][s]["segments"])[:2]
        reached = np.array([r["reached_replan"] is not None for r in rows])
        summary["stages"].append({
            "stage": s, "objects": [o["shape"] for o in world["objects"]],
            "pairs": len(pairs), "pairs_drawn": drawn, "pairs_drawn_hard": hard,
            "segments": len(segments),
            "reached": int(reached.sum()),
            "reached_per_cem_seed": {str(c): int(reached[[r["cem_seed"] == c for r in rows]].sum())
                                     for c in cem_seeds},
            "final_success": int(sum(r["final_success"] for r in rows)),
            "median_final_margin": float(np.median([r["final_margin"] for r in rows])),
            "max_pred_gap_px": max(r["max_pred_gap_px"] for r in rows),
            "max_replay_gap_px": replay_gap,
            "kicked_env_steps": int(sum(r["kicked_env_steps"] for r in rows)),
            "moves": {"oracle": _move_summary(oracle_moves, oracle_touches),
                      "contact_same_pairs": _move_summary(*contact),
                      "environment_heldout": _move_summary(*own_set)},
            "t_s": time.perf_counter() - t0,
        })
        print(json.dumps(summary["stages"][-1]), flush=True)
        stages.append({"segments": segments})
        meta.append({"rows": rows})
    out_dir = ROOT / "eval_outputs" / "oracle_heldout_hanqi" / name  # the run's record first
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(
        json.dumps({"stages": meta, **{k: v for k, v in summary.items() if k != "stages"}}) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    path = ENV_DIR / f"{name}.oracle.heldout.json"
    tmp = path.with_suffix(".tmp")
    write(tmp, {"stages": stages})
    try:
        _check_reads_back(tmp, stages)
    except ValueError:
        tmp.unlink()  # leave no half-checked file beside the environment's
        raise
    os.replace(tmp, path)
    return summary


def _check_reads_back(path, stages):
    """The written file holds the play's stages and segments, each start and action to the
    bit."""
    back = json.loads(path.read_text())["stages"]
    if [len(s["segments"]) for s in back] != [len(s["segments"]) for s in stages]:
        raise ValueError(f"{path}: its stages' segment counts are not the play's")
    for mine, read in zip(stages, back):
        for a, b in zip(mine["segments"], read["segments"]):
            for key in ("start", "actions"):
                if not np.array_equal(np.float32(a[key]), np.float32(b[key])):
                    raise ValueError(f"{path}: a segment's {key} does not read back")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("environment", help="a conf/online/environment/ name")
    parser.add_argument("--ckpt-base-path", required=True, help="the released model dir")
    parser.add_argument("--pairs", type=int, default=100, help="pairs per stage")
    parser.add_argument("--cem-seeds", type=int, nargs="+", default=[0, 1],
                        help="one play of each pair per CEM seed")
    parser.add_argument("--seed", type=int, default=0, help="collect.py's seed")
    parser.add_argument("--workers", type=int, default=16, help="simulator processes")
    args = parser.parse_args()
    collect(args.environment, args.ckpt_base_path, args.pairs, args.cem_seeds, args.seed,
            args.workers)


if __name__ == "__main__":
    main()
