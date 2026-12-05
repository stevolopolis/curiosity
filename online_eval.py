"""Success of one checkpoint step of an online run: frozen MPC on its environment's eval goals.

The goals are the eval pairs of the run's environment (its config's environment block,
online/environment.py, which checks it first) for the stage current at the step; the checkpoint
at a change's step is scored on the new stage, before any training in its world. MPC from each
pair's start state to its goal state, the goal frame rendered from the goal state. CEM's draws
restart from `seed`, so every step plans with the same draws. The result goes to
<run_dir>/success/step<step>.json; a step whose file exists is skipped, so one SLURM array task per
step can be requeued. A new result is also logged into the training's wandb run, while it trains
or after: the success rate on the stage's goals (success/stage<k>), at its step, as one more
writer in wandb's shared mode. Not when WANDB_MODE is disabled or offline, or the run did not log
online. Each row also keeps every goal's final env state and log margin (< 0 iff success; the
env's eval_state). Then it prints the run's table: per step, successes, the mean margin and the
paired sign test against step 0. With step=null it prints the table alone. With step=watch it
scores each checkpoint as it appears, polling the run dir, until <run_dir>/done marks the run's
end and every checkpoint is scored. With record_trajectory, a new result also writes its
trajectory, a row per goal and replan that ran (online/trajectory.py), to
<run_dir>/success/step<step>.trajectory.npz, before the row.

usage (worktree root, ts env, GPU):
  python online_eval.py run_dir=<run dir> step=<step | watch>
"""

import json
import logging
import os
import time
from pathlib import Path

import gym
import hydra
import numpy as np
import torch
import wandb
from omegaconf import OmegaConf

from env.venv import SubprocVectorEnv
from online.environment import load, stage, stage_world, validate
from online.success import compare_to_step0, make_workspace, read_successes, success_eval
from plan import load_model, segments_dset

log = logging.getLogger(__name__)
POLL_S = 30  # watch: seconds between looks at the run dir


def _evaluate(cfg, run_dir, run_cfg, step):
    out = run_dir / "success" / f"step{step}.json"
    if out.exists():
        log.info(f"{out} exists, skipped")
        return False
    ckpt = run_dir / "checkpoints" / f"model_step{step}.pth"
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    model_cfg = OmegaConf.load(run_dir / "hydra.yaml")  # the released model's, as saved
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wm = load_model(ckpt, model_cfg, model_cfg.num_action_repeat, device=device)
    wm.eval()
    dset = segments_dset(model_cfg)
    plan_cfg = OmegaConf.load(Path(__file__).resolve().parent / "conf" / cfg.plan_cfg)
    plan_dict = OmegaConf.to_container(OmegaConf.merge(plan_cfg, {"planner": cfg.planner}))
    for key in ("defaults", "hydra"):
        plan_dict.pop(key)
    env_cfg = run_cfg.environment
    s = stage(env_cfg.curriculum, step, run_cfg.steps)
    pairs = load(env_cfg, "goals")["stages"][s]["eval"]
    envs = SubprocVectorEnv(
        [
            lambda: gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs)
            for _ in pairs
        ]
    )
    try:
        world = stage_world(env_cfg, s)
        ws = make_workspace(plan_dict, wm, dset, envs, model_cfg, pairs, world, cfg.seed)
        t0 = time.perf_counter()
        result, trajectory = success_eval(ws, cfg.seed, cfg.record_trajectory)
        t_eval = time.perf_counter() - t0
    finally:
        envs.close()  # stop the workers, else the exit hangs
    row = {
        "step": step,
        "stage": s,
        **result,  # per goal: successes, final_states, margin
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "t_eval_s": t_eval,
    }
    out.parent.mkdir(exist_ok=True)
    if trajectory is not None:  # before the row, which marks the step done
        trajectory["stage"] = np.full(len(trajectory["step"]), s)  # its rows' stage
        path = out.with_name(f"step{step}.trajectory.npz")
        tmp = out.with_name(f"step{step}.trajectory.tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **trajectory)
        os.replace(tmp, path)
        log.info(f"Wrote {path} ({len(trajectory['step'])} rows)")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(row) + "\n")
    os.replace(tmp, out)  # a killed job leaves no partial file to skip
    log.info(f"Wrote {out} ({t_eval:.1f}s, {row['gpu']})")
    return True


def _attach(run_dir, run_cfg, run_id, step, finish):
    """Join the training's wandb run as a shared-mode secondary; with `finish`, its exit marks the
    run finished."""
    eval_dir = run_dir / "wandb" / f"eval-step{step}"  # keep latest-run the training's
    eval_dir.mkdir(parents=True, exist_ok=True)
    wandb.init(
        entity=run_cfg.wandb.entity,
        project=run_cfg.wandb.project,
        id=run_id,
        dir=str(eval_dir),
        settings=wandb.Settings(
            mode="shared", x_primary=False, x_label=f"eval-step{step}", x_update_finish_state=finish
        ),
    )


def _summary(latest, done, row):
    """The run summary an eval leaves: each shared-mode writer's finish sets the run's summary to
    its own, so an eval carries the training's, once training's finish has written it. That comes
    just after the done mark, in place, so once training is done an eval waits for it to parse."""
    path = latest / "files" / "wandb-summary.json"  # find the training's summary, written at finish
    for _ in range(300 if done.exists() else 1):  # wait up to 5 min once training is done
        try:
            trained = json.loads(path.read_text())
            break
        except (FileNotFoundError, json.JSONDecodeError):  # not written yet, or mid-write
            time.sleep(1)
    else:
        trained = {}
    return {
        **{k: v for k, v in trained.items() if not k.startswith("_")},  # skip wandb's own keys
        **{k: v for k, v in row.items() if k != "step"},
    }


def _log_success(run_dir, run_cfg, step, result):
    """Log the step's success rate into the training's wandb run, beside its other writers. Any
    writer's attach shows the run as running, and one that exits without finishing it leaves it
    so, then crashed. So an eval finishes the run once training is done: by online_train.py's done
    mark, or for a run from before the mark, by its state."""
    latest = run_dir / "wandb" / "latest-run"  # find the training's dir, run-<time>-<run id>
    if os.environ.get("WANDB_MODE") in ("disabled", "offline") or not latest.exists():
        return
    name = latest.resolve().name
    if name.startswith("offline-run-"):  # skip a run that logged offline
        return
    run_id = name.split("-")[2]
    done = run_dir / "done"  # find online_train.py's end mark, set just before its finish
    api = wandb.Api()
    entity = run_cfg.wandb.entity or api.default_entity  # null: the default, as wandb.init's
    state = api.run(f"{entity}/{run_cfg.wandb.project}/{run_id}").state
    finished = done.exists() or state == "finished"
    _attach(run_dir, run_cfg, run_id, step, finished)
    wandb.define_metric("step", summary="none")  # leave the run's summary step to training
    wandb.define_metric("*", step_metric="step")  # plot on the logged step; shared drops step=
    succ = result["successes"]
    row = {"step": step, f"success/stage{result['stage']}": sum(succ) / len(succ)}
    wandb.log(row)
    wandb.summary.update(_summary(latest, done, row))
    wandb.finish()
    if not finished and done.exists():  # training ended while attached: finish the run again
        _attach(run_dir, run_cfg, run_id, step, True)
        wandb.summary.update(_summary(latest, done, row))
        wandb.finish()


def _score(cfg, run_dir, run_cfg, step):
    """Evaluate the step, unless its file exists, and log a new result into the training's run."""
    if _evaluate(cfg, run_dir, run_cfg, step):
        _log_success(run_dir, run_cfg, step, read_successes(run_dir)[step])


def _watch(cfg, run_dir, run_cfg):
    """Score each saved checkpoint, in step order, until the run is done and all are scored."""
    while True:
        done = (run_dir / "done").exists()  # before the listing: done follows the last save
        saved = sorted(int(p.stem[10:]) for p in (run_dir / "checkpoints").glob("model_step*.pth"))
        todo = [s for s in saved if not (run_dir / "success" / f"step{s}.json").exists()]
        for step in todo:
            _score(cfg, run_dir, run_cfg, step)
        if done and not todo:
            return
        if not todo:
            time.sleep(POLL_S)


@hydra.main(config_path="conf/online", config_name="eval")
def main(cfg: OmegaConf):
    run_dir = Path(cfg.run_dir)
    run_cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    validate(run_cfg.environment, run_cfg.steps, run_cfg.chunks_per_target)
    if cfg.step == "watch":
        _watch(cfg, run_dir, run_cfg)
    elif cfg.step is not None:
        _score(cfg, run_dir, run_cfg, cfg.step)
    for row in compare_to_step0(read_successes(run_dir)):
        line = f"step={row['step']} stage{row['stage']}={row['successes']}/{row['n']}"
        if row["margin"] is not None:
            line += f" margin={row['margin']:.3f}"
        if row["p"] is not None:
            line += f" (lost {row['lost']}, gained {row['gained']}, p={row['p']:.2g})"
        log.info(line)


if __name__ == "__main__":
    main()
