"""Oracle MPC success on an environment's eval goals: the cap on its runs' MPC success.

online_eval.py scores a run's checkpoint by frozen MPC with the world model on the eval pairs of
its environment's current stage (conf/online/environment/<name>.yaml and its goals file). This
plans the same pairs, in the same stage's world (online/environment.py's stage_world), with
planning/oracle_hanqi.py's OracleMPC, which scores CEM's plans in the simulator, under the eval's
MPC settings: conf/online/eval.yaml's planner over its plan_cfg, its seed for CEM's draws, and
PlanWorkspace's env seed per goal (seed * n + 1). No run or checkpoint is needed: the goals
depend only on the environment, so every run in it shares the result. The model's config (the
release's hydra.yaml) gives the env and the action scaling.

future_kicks (planning/oracle_hanqi.py) matters only in a world with kicks: known, the
simulator's plans draw the env's own kicks; unknown, each plan draws its own.

It writes, in online/trajectory.py's format, <out_dir>/config.yaml, the settings (planner,
objective, seed, workers, future_kicks, the commit, and the world of each of the environment's
stages), and per stage <out_dir>/success/stage<s>.npz: success per goal in goal order, and
ckpt_stage. Under future_kicks=unknown, the variant kicks-unknown, both go under
<out_dir>/success/kicks-unknown/. A dir whose config.yaml holds other settings fails. Per stage it
logs the successes, the largest gap (px) between a simulated and an executed chunk end (0 while
the simulator's copies are exact, and a warning if not under known kicks; under unknown kicks,
nonzero whenever the env or the copy kicked in the chunk and the other did not) and the env steps
in which the env kicked an object.

usage: python oracle_eval_hanqi.py env_name=<name> ckpt_base_path=<release model dir>
         [stages=[<s>, ...]] [future_kicks=known|unknown] [workers=<n>] [out_dir=<dir>]
         [n_goals=<n>]
"""

import logging
import subprocess
import time
from pathlib import Path

import gym
import hydra
import numpy as np
from omegaconf import OmegaConf

from online.environment import ENV_DIR, load, stage_world, validate
from online.trajectory import save_config, save_success
from plan import segments_dset
from planning.oracle_hanqi import OracleMPC
from preprocessor import Preprocessor

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
CONF = ROOT / "conf"


@hydra.main(config_path="conf/online", config_name="oracle_hanqi")
def main(cfg: OmegaConf):
    env_cfg = OmegaConf.load(ENV_DIR / f"{cfg.env_name}.yaml")
    validate(env_cfg, cfg.check_steps, cfg.check_chunks_per_target)
    model_cfg = OmegaConf.load(Path(cfg.ckpt_base_path) / "hydra.yaml")
    eval_cfg = OmegaConf.load(CONF / "online" / "eval.yaml")
    plan = OmegaConf.to_container(
        OmegaConf.merge(OmegaConf.load(CONF / eval_cfg.plan_cfg), {"planner": eval_cfg.planner})
    )
    dset = segments_dset(model_cfg)
    preprocessor = Preprocessor(
        action_mean=dset.action_mean,
        action_std=dset.action_std,
        state_mean=dset.state_mean,
        state_std=dset.state_std,
        proprio_mean=dset.proprio_mean,
        proprio_std=dset.proprio_std,
        transform=dset.transform,
    )
    env_cfg_tuple = (model_cfg.env.name, list(model_cfg.env.args), dict(model_cfg.env.kwargs))
    make = lambda: gym.make(  # noqa: E731
        env_cfg_tuple[0], *env_cfg_tuple[1], **env_cfg_tuple[2]
    ).unwrapped
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    goal_file = load(env_cfg, "goals")["stages"]
    stages = list(range(len(goal_file))) if cfg.stages is None else list(cfg.stages)
    out_dir = Path(cfg.out_dir or ROOT / "eval_outputs" / "oracle_hanqi" / cfg.env_name)
    variant = None if cfg.future_kicks == "known" else f"kicks-{cfg.future_kicks}"
    success_dir = out_dir / "success" if variant is None else out_dir / "success" / variant
    seed = eval_cfg.seed
    save_config((out_dir if variant is None else success_dir) / "config.yaml", {
        "planner": plan["planner"], "objective": plan["objective"], "seed": seed,
        "workers": cfg.workers, "future_kicks": cfg.future_kicks, "commit": commit,
        "world": {s: stage_world(env_cfg, s) for s in range(len(goal_file))},
    })
    for s in stages:
        pairs = goal_file[s]["eval"][: cfg.n_goals]
        world = stage_world(env_cfg, s)
        goals = [
            {"world": world, "seed": seed * n + 1,  # PlanWorkspace.eval_seed
             "init_state": np.asarray(p["start"], dtype=np.float32),
             "goal_state": np.asarray(p["goal"], dtype=np.float32)}
            for n, p in enumerate(pairs)
        ]
        envs = []
        for g in goals:  # each goal's env at its start state in the stage's world, as the eval's
            env = make()
            env.update_env(world)
            env.prepare(g["seed"], g["init_state"])
            envs.append(env)
        mpc = OracleMPC(plan["planner"], plan["objective"], model_cfg.frameskip, preprocessor,
                        env_cfg_tuple, cfg.workers, cfg.future_kicks)
        t0 = time.perf_counter()
        reached, pred_gap, kicks = mpc.run(goals, envs, seed)
        t_eval = time.perf_counter() - t0
        success = [r is not None for r in reached]
        out = save_success(success_dir / f"stage{s}.npz", success, ckpt_stage=s)
        gap = float(pred_gap.max())
        if cfg.future_kicks == "known" and gap > 0:  # the copy drifted
            log.warning(f"oracle {cfg.env_name} stage {s}: the simulator's copy ended a chunk "
                        f"{gap:.3g} px from the env; sim_step no longer matches PushTEnv.step")
        log.info(f"oracle {cfg.env_name} stage {s} (future kicks {cfg.future_kicks}): "
                 f"{sum(success)}/{len(goals)}, max prediction gap {gap:.3g} px, "
                 f"{int(kicks.sum())} kicked env steps, {t_eval:.1f}s, {cfg.workers} workers "
                 f"-> {out}")


if __name__ == "__main__":
    main()
