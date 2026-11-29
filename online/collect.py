"""Collect an environment's held-out segments: its collector, a heuristic policy
(conf/online/policy/<collector>.yaml), plays SEGMENT_STEPS env steps, the length of the release's
segments, from each of n seeded random start states per stage. A start is the env's own random
state (sample_random_init_goal_states), redrawn until online/environment.py's check takes it.
Writes the held-out file, which the environment's yaml then names under heldout.

usage (repo root, ts env, CPU):
  python -m online.collect <environment name> <out .json> [--n 100] [--seed 0]
"""

import argparse

import hydra
import numpy as np
from omegaconf import OmegaConf

from env.pusht.pusht_wrapper import PushTWrapper
from online.environment import ENV_DIR, MIN_HELDOUT, check_state, write

SEGMENT_STEPS = 25  # env steps per segment, as the release's


def _collect(env_cfg, n, seed):
    """Per stage, n segments of the collector's play: {"start": state, "actions": env actions}.
    The world of every stage is the setup: no curriculum change type exists yet."""
    policy = hydra.utils.instantiate(
        OmegaConf.load(ENV_DIR.parent / "policy" / f"{env_cfg.collector}.yaml"), seed=seed
    )
    world = PushTWrapper(with_velocity=True)
    world.update_env({"shape": env_cfg.setup.objects[0].shape})
    rs = np.random.RandomState(seed)
    stages = []
    for s in range(len(env_cfg.curriculum) + 1):
        segments = []
        while len(segments) < n:
            start, _ = world.sample_random_init_goal_states(rs.randint(2**31))
            start = start.astype(np.float32)
            start[4] %= 2 * np.pi  # the angle as the env's state holds it
            try:
                check_state(world, env_cfg, f"stage {s} start", start)
            except ValueError:  # the agent in the object: draw again
                continue
            obs, _ = world.prepare(seed, start)
            policy.set_task({})
            actions = []
            for _ in range(SEGMENT_STEPS):
                actions.append(policy.act(world, obs))
                obs, _, _, _ = world.step(actions[-1])
            segments.append({"start": start, "actions": np.stack(actions)})
        stages.append({"segments": segments})
    return {"stages": stages}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("environment", help="a conf/online/environment/ name")
    parser.add_argument("out", help="the held-out file to write")
    parser.add_argument("--n", type=int, default=MIN_HELDOUT, help="segments per stage")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    env_cfg = OmegaConf.load(ENV_DIR / f"{args.environment}.yaml")
    write(args.out, _collect(env_cfg, args.n, args.seed))


if __name__ == "__main__":
    main()
