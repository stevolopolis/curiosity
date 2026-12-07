"""Collect an environment's goal pairs and held-out segments: per stage, in the stage's world, its
collector, a heuristic policy (conf/online/policy/<collector>.yaml), plays episodes from seeded
random rests: each object at a random pose START_MARGIN px inside the walls, clear of the objects
placed before it and of a teleport's marker, the agent at rest at a random spot in ARENA clear of
them all. The yaml's
recipe sets the play: `warmup` env steps into the episode, whose state is the start, then, from
the start loaded as a run loads it, `pair_steps` for a train or eval pair (the start, the state
it ends in) or SEGMENT_STEPS, the release's length, for a held-out segment (the start, the env
actions). An episode is drawn again when online/environment.py's check rejects its start or end,
or when its start already meets its end by the env's success check (eval_state, a trivial goal).
Each split of each stage draws from its own seed, so the splits share no episode. Writes
<out>.goals.json and <out>.heldout.json, which the yaml names.

usage (repo root, ts env, CPU):
  python -m online.collect <environment name> <out> [--train 100] [--eval 150] [--heldout 100]
      [--seed 0]
"""

import argparse

import hydra
import numpy as np
from omegaconf import OmegaConf
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from env.pusht.pusht_env import marker_box
from env.pusht.pusht_wrapper import PushTWrapper
from online.environment import (
    AGENT_RADIUS, ARENA, ENV_DIR, EPISODE_SEED, MIN_EVAL, MIN_HELDOUT, WALLS, block_polygons,
    check_state, stage_world, write,
)

SEGMENT_STEPS = 25  # env steps per held-out segment, as the release's
START_MARGIN = 20  # px a rest's objects keep from the walls' inner faces
SPLITS = ("train", "eval", "heldout")


def _collect(env_cfg, counts, seed):
    """Per stage, counts[split] episodes of the collector's play per split, from the seed
    [seed, stage, split index]: the goals file's {"start", "goal"} pairs (train, eval) and the
    heldout file's {"start", "actions"} segments."""
    steps = {"train": env_cfg.recipe.pair_steps, "eval": env_cfg.recipe.pair_steps,
             "heldout": SEGMENT_STEPS}
    world = PushTWrapper(with_velocity=True)
    goals, heldout = [], []
    for s in range(len(env_cfg.curriculum) + 1):
        info = stage_world(env_cfg, s)
        world.update_env(info)
        bodies = [unary_union([Polygon(p) for p in block_polygons(o)]) for o in info["objects"]]
        episodes = {}
        for j, split in enumerate(SPLITS):
            episodes[split] = _episodes(world, bodies, env_cfg, f"stage {s} {split}",
                                        counts[split], steps[split], [seed, s, j])
        goals.append({split: [{"start": e["start"], "goal": e["end"]} for e in episodes[split]]
                      for split in ("train", "eval")})
        heldout.append({"segments": [{"start": e["start"], "actions": e["actions"]}
                                     for e in episodes["heldout"]]})
    return {"stages": goals}, {"stages": heldout}


def _episodes(world, bodies, env_cfg, where, n, steps, seed):
    """n episodes of the collector in the world, `steps` long after the recipe's warmup, from
    rests drawn by default_rng(seed): {"start", "actions", "end"}, each start and end taken by
    check_state and the start short of the end by eval_state. bodies: each object's polygon in
    its body frame."""
    rng = np.random.default_rng(seed)
    policy = hydra.utils.instantiate(
        OmegaConf.load(ENV_DIR.parent / "policy" / f"{env_cfg.collector}.yaml"),
        seed=int(rng.integers(2**31)),
    )
    keep_off = [] if world.teleport is None else [marker_box(world.teleport["marker"])]
    episodes = []
    while len(episodes) < n:
        obs, _ = world.prepare(EPISODE_SEED, _rest(bodies, rng, keep_off))
        policy.set_task({})
        for _ in range(env_cfg.recipe.warmup):  # play into the episode
            obs, _, _, _ = world.step(policy.act(world, obs))
        start = world._get_obs()
        obs, _ = world.prepare(EPISODE_SEED, start)  # load it, as the held-out replay does
        actions = []
        for _ in range(steps):
            actions.append(policy.act(world, obs))
            obs, _, _, info = world.step(actions[-1])
        end = info["state"]
        try:
            for key, state in (("start", start), ("end", end)):
                check_state(world, env_cfg, f"{where} {key}", state)
        except ValueError:  # an object past a wall or in another, the agent in one: draw again
            continue
        if world.eval_state(end, start)["success"]:  # a trivial goal: draw again
            continue
        episodes.append({"start": start, "actions": np.stack(actions), "end": end})
    return episodes


def _rest(bodies, rng, keep_off):
    """A rest state: each body (its polygon in its body frame) at a random pose START_MARGIN px
    inside the walls' inner faces and clear of the bodies placed before it and of keep_off's
    polygons (a teleport's marker), the agent at rest at a random spot in ARENA clear of them
    all."""
    lo, hi = WALLS[0] + START_MARGIN, WALLS[1] - START_MARGIN
    poses, placed = [], []
    for body in bodies:
        while True:  # draw the pose until the object fits, clear of the others
            x, y, angle = rng.uniform(lo, hi), rng.uniform(lo, hi), rng.uniform(0, 2 * np.pi)
            xy = _pose_xy(body, x, y, angle)
            inside, polygon = xy.min() >= lo and xy.max() <= hi, Polygon(xy)
            if inside and not any(polygon.intersects(p) for p in [*keep_off, *placed]):
                break
        poses += [x, y, angle]
        placed.append(polygon)
    while True:  # draw the agent until it clears the objects
        agent = rng.uniform(*ARENA, 2)
        if min(p.distance(Point(agent)) for p in placed) >= AGENT_RADIUS:
            return np.array([*agent, *poses, 0, 0], np.float32)


def _pose_xy(body, x, y, angle):
    """The body's polygon (its body frame's, shapely) at the pose (x, y, angle): (n, 2) px."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array(body.exterior.coords) @ np.array([[c, s], [-s, c]]) + (x, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("environment", help="a conf/online/environment/ name")
    parser.add_argument("out", help="writes <out>.goals.json and <out>.heldout.json")
    parser.add_argument("--train", type=int, default=100, help="train pairs per stage")
    parser.add_argument("--eval", type=int, default=MIN_EVAL, help="eval pairs per stage")
    parser.add_argument("--heldout", type=int, default=MIN_HELDOUT, help="segments per stage")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    env_cfg = OmegaConf.load(ENV_DIR / f"{args.environment}.yaml")
    counts = {split: getattr(args, split) for split in SPLITS}
    goals, heldout = _collect(env_cfg, counts, args.seed)
    write(f"{args.out}.goals.json", goals)
    write(f"{args.out}.heldout.json", heldout)


if __name__ == "__main__":
    main()
