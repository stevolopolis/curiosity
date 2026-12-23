"""Check a run's success files: per goal set and checkpoint, 150 goals in order, each with its
rows; goal_latent_dist finite, one per state; each goal's success the env's own check (eval_state)
on its last row. Exits non-zero at the first file that fails.

usage (repo root, ts env): python launch/check_success.py <run dir> <goal set> ...
  goal set: contact | oracle_short, as online_eval.py's goal_set"""

import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo root, for env and online
from env.pusht.pusht_wrapper import PushTWrapper  # noqa: E402
from online.environment import stage_world  # noqa: E402
from online.trajectory import load, success_path  # noqa: E402


def check(run, goal_set):
    """Checks the goal set's file of every checkpoint of the run; prints a line per file."""
    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    variant = None if goal_set == "contact" else f"{goal_set.replace('_', '-')}-goals"
    for step in sorted({*range(0, cfg.steps, cfg.eval.every), cfg.steps}):
        t = load(success_path(run, step, variant))
        episode = t["episode"]
        last = np.flatnonzero(np.append(episode[1:] != episode[:-1], True))  # each goal's end
        world = PushTWrapper(with_velocity=True)
        world.update_env(stage_world(cfg.environment, int(t["ckpt_stage"])))
        reached = [bool(world.eval_state(t["goal"][i], t["states"][i, -1])["success"])
                   for i in last]
        dist = t["goal_latent_dist"]
        ok = (np.array_equal(episode[last], np.arange(150)) and reached == t["success"].tolist()
              and dist.shape == t["states"].shape[:2] and np.isfinite(dist).all())
        print(f"{run.name} {goal_set} step {step}: {int(t['success'].sum())}/{len(t['success'])}"
              f"{'' if ok else ': FAILS the check'}")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        check(Path(sys.argv[1]), name)
