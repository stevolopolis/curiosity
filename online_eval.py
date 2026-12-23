"""Success of one checkpoint step of an online run: frozen MPC on its environment's eval goals.

The goals are the eval pairs of the run's environment (its config's environment block,
online/environment.py, which checks it first) for the stage current at the step; the checkpoint
at a change's step is scored on the new stage, before any training in its world. MPC from each
pair's start state to its goal state, the goal frame rendered from the goal state. CEM's draws
restart from `seed`, so every step plans with the same draws. The result goes to
<run_dir>/success/step<step>.npz (online/trajectory.py's format): per goal its success and log
margin (< 0 iff success; the env's eval_state), and a row per goal and replan that ran, each
goal's up to its success; with record_trajectory the rows also hold CEM's candidates. A step whose
file exists is skipped, so one SLURM array task per step can be requeued. An eval variant
(`variant`: a name for settings other than the defaults, e.g. a CEM budget) writes under
<run_dir>/success/<variant>/, beside its config.yaml, the settings it ran (seed, plan_cfg,
planner, objective, record_trajectory, and goal_set unless contact, so a variant's config.yaml
from before goal_set still matches); a variant whose config.yaml holds other settings fails (an
objective that an older dir's config.yaml lacks reads as the default).
Without a variant, seed, plan_cfg, planner, objective and goal_set must be conf/online/eval.yaml's
(record_trajectory alone may change: it adds cem_* and changes no result). goal_set picks the
eval pairs: contact (the default), the environment's goals file's; oracle_short and oracle_long,
its oracle_short_goals and oracle_long_goals files' (online/collect_oracle_goals.py), under the
variants oracle-short-goals and oracle-long-goals. A launch scores a checkpoint on the contact
and the short oracle goals with two calls, step=<k>, then step=<k> goal_set=oracle_short
variant=oracle-short-goals. A run saved before a goal set (its saved environment lacks the
set's key) is scored on the file the checkout's yaml of its environment names; that key alone
is read from the checkout. A new result of
the default settings is also logged into the training's wandb run, while it trains or after: the
success rate on the stage's goals (success/stage<k>), at its step, as one more writer in wandb's
shared mode. Not when WANDB_MODE is disabled or offline, or the run did not log online. Then it
prints the run's table: per step, successes, the mean margin and the paired sign test against
step 0. With step=null it prints the table alone. With step=watch it scores each checkpoint as
it appears, polling the run dir, until <run_dir>/done marks the run's end and every checkpoint
is scored. The rows hold each state's goal_latent_dist, and the latents of each state and of
the goal (z_*; online/trajectory.py). With step=backfill it adds goal_latent_dist alone to each
of the run's eval files with rows written without it (success/ and every variant's dir): a
replay of the file's rows in the eval's envs, encoded with its checkpoint, under the file's
settings; the other fields stay as they were.

usage (worktree root, ts env, GPU):
  python online_eval.py run_dir=<run dir> step=<step | watch | backfill>
"""

import json
import logging
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

import gym
import hydra
import torch
import wandb
from omegaconf import OmegaConf

from env.venv import SubprocVectorEnv
from online.environment import ENV_DIR, load, stage, stage_world, validate
from online.success_eval import (
    compare_to_step0, make_workspace, replay_goal_latent_dist, success_eval
)
from online.trajectory import add_columns, load_steps, save_config, save_success, success_path
from online.trajectory import load as load_log
from plan import load_model, segments_dset

log = logging.getLogger(__name__)
POLL_S = 30  # watch: seconds between looks at the run dir
VARIANT_KEYS = ("seed", "plan_cfg", "planner", "objective", "record_trajectory")  # config.yaml
GOAL_SETS = {"contact": "goals", "oracle_long": "oracle_long_goals",  # goal_set: the env's part
             "oracle_short": "oracle_short_goals"}


def _plan_dict(settings):
    """settings' plan_cfg (under conf/) with their planner and objective merged into its own, as
    the plain dict make_workspace takes."""
    plan_cfg = OmegaConf.load(Path(__file__).resolve().parent / "conf" / settings.plan_cfg)
    plan_dict = OmegaConf.to_container(
        OmegaConf.merge(plan_cfg, {"planner": settings.planner, "objective": settings.objective})
    )
    for key in ("defaults", "hydra"):
        plan_dict.pop(key)
    return plan_dict


def _goals_file(env_cfg, part):
    """The name of the environment's goals file of a part: the run's saved environment's, or,
    when it lacks the part (a run saved before the oracle goals, PR #106), the one the
    checkout's yaml of that environment names. That one key alone is read from the checkout:
    the world and every other part stay the run's own."""
    if env_cfg.get(part) is not None:
        return env_cfg[part]
    path = ENV_DIR / f"{env_cfg.name}.yaml"
    name = OmegaConf.load(path).get(part) if path.exists() else None
    if name is None:
        raise ValueError(f"{env_cfg.name} has no {part}: neither the run's saved environment "
                         f"nor {path} names one")
    return name


@contextmanager
def _workspace(settings, run_dir, run_cfg, step):
    """The eval's workspace (online/success_eval.py's make_workspace) for checkpoint step of the
    run, with settings' seed, plan_cfg, planner and objective (_plan_dict), on the stage's eval
    pairs of settings' goal_set (contact when a variant's config.yaml names none); and the stage.
    Its env workers stop at exit."""
    ckpt = run_dir / "checkpoints" / f"model_step{step}.pth"
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    model_cfg = OmegaConf.load(run_dir / "hydra.yaml")  # the released model's, as saved
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wm = load_model(ckpt, model_cfg, model_cfg.num_action_repeat, device=device)
    wm.eval()
    dset = segments_dset(model_cfg)
    plan_dict = _plan_dict(settings)
    env_cfg = run_cfg.environment
    s = stage(env_cfg.curriculum, step, run_cfg.steps)
    part = GOAL_SETS[settings.get("goal_set", "contact")]
    pairs = load({part: _goals_file(env_cfg, part)}, part)["stages"][s]["eval"]
    envs = SubprocVectorEnv(
        [
            lambda: gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs)
            for _ in pairs
        ]
    )
    try:
        world = stage_world(env_cfg, s)
        yield make_workspace(plan_dict, wm, dset, envs, model_cfg, pairs, world, settings.seed), s
    finally:
        envs.close()  # stop the workers, else the exit hangs


def _evaluate(cfg, run_dir, run_cfg, step):
    out = success_path(run_dir, step, cfg.variant)
    if out.exists():
        log.info(f"{out} exists, skipped")
        return None
    with _workspace(cfg, run_dir, run_cfg, step) as (ws, s):
        t0 = time.perf_counter()
        result, rows = success_eval(ws, cfg.seed, cfg.record_trajectory)
        t_eval = time.perf_counter() - t0
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    rows = [{**row, "stage": s} for row in rows]
    save_success(out, result["success"], rows, margin=result["margin"], gpu=gpu,
                 t_eval_s=t_eval, ckpt_step=step, ckpt_stage=s)  # in one go: no partial file
    log.info(f"Wrote {out} ({len(rows)} rows, {t_eval:.1f}s, {gpu})")
    return result["success"], s


def _backfill(run_dir, run_cfg):
    """Add goal_latent_dist to each of the run's eval files with rows that lacks it (success/ and
    each variant's dir), from a replay of its rows (online/success_eval.py's
    replay_goal_latent_dist) with the file's settings (conf/online/eval.yaml's, under its
    variant's config.yaml) and its checkpoint. A file without rows (converted from an old
    eval) is listed and skipped."""
    defaults = OmegaConf.load(Path(__file__).resolve().parent / "conf" / "online" / "eval.yaml")
    success = run_dir / "success"
    dirs = [success, *sorted(d for d in success.iterdir() if d.is_dir())] if success.is_dir() \
        else []
    for d in dirs:
        settings = defaults if d == success else OmegaConf.merge(  # fill objective in old dirs
            defaults, OmegaConf.load(d / "config.yaml"))
        found = (re.fullmatch(r"step(\d+)\.npz", f.name) for f in d.iterdir())
        for k in sorted(int(m[1]) for m in found if m):  # load_steps' files, one at a time
            path = d / f"step{k}.npz"
            table = load_log(path)
            if "states" not in table:
                log.info(f"{path}: no rows, skipped")
                continue
            if "goal_latent_dist" in table:
                log.info(f"{path}: has goal_latent_dist, skipped")
                continue
            t0 = time.perf_counter()
            with _workspace(settings, run_dir, run_cfg, int(table["ckpt_step"])) as (ws, s):
                if s != table["ckpt_stage"]:
                    raise ValueError(f"{path}: stage {table['ckpt_stage']}, the run's is {s}")
                dist = replay_goal_latent_dist(ws, table)
            add_columns(path, goal_latent_dist=dist)
            log.info(f"Wrote goal_latent_dist into {path} ({len(dist)} rows, "
                     f"{time.perf_counter() - t0:.1f}s)")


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


def _log_success(run_dir, run_cfg, step, success, stage):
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
    row = {"step": step, f"success/stage{stage}": sum(success) / len(success)}
    wandb.log(row)
    wandb.summary.update(_summary(latest, done, row))
    wandb.finish()
    if not finished and done.exists():  # training ended while attached: finish the run again
        _attach(run_dir, run_cfg, run_id, step, True)
        wandb.summary.update(_summary(latest, done, row))
        wandb.finish()


def _score(cfg, run_dir, run_cfg, step):
    """Evaluate the step, unless its file exists, and log a new result of the default settings
    into the training's run."""
    scored = _evaluate(cfg, run_dir, run_cfg, step)  # None if skipped
    if scored is not None and cfg.variant is None:
        _log_success(run_dir, run_cfg, step, *scored)


def _watch(cfg, run_dir, run_cfg):
    """Score each saved checkpoint, in step order, until the run is done and all are scored."""
    while True:
        done = (run_dir / "done").exists()  # before the listing: done follows the last save
        saved = sorted(int(p.stem[10:]) for p in (run_dir / "checkpoints").glob("model_step*.pth"))
        todo = [s for s in saved if not success_path(run_dir, s, cfg.variant).exists()]
        for step in todo:
            _score(cfg, run_dir, run_cfg, step)
        if done and not todo:
            return
        if not todo:
            time.sleep(POLL_S)


def _changed(cfg):
    """The settings that change the result (seed, plan_cfg, planner, objective, goal_set) set
    apart from conf/online/eval.yaml's."""
    defaults = OmegaConf.load(Path(__file__).resolve().parent / "conf" / "online" / "eval.yaml")
    keys = ("seed", "plan_cfg", "planner", "objective", "goal_set")
    return [k for k in keys if cfg[k] != defaults[k]]


def _save_variant(cfg, out):
    """Write the variant's settings to out's config.yaml, or check them against the one there:
    VARIANT_KEYS, and goal_set unless contact, which leaves a contact variant's config as before
    goal_set. An objective that file lacks (its dir is older than the setting) reads as
    conf/online/eval.yaml's; no other setting is filled in."""
    defaults = OmegaConf.load(Path(__file__).resolve().parent / "conf" / "online" / "eval.yaml")
    settings = {k: cfg[k] for k in VARIANT_KEYS}
    if cfg.goal_set != "contact":
        settings["goal_set"] = cfg.goal_set
    save_config(out / "config.yaml", settings, {"objective": defaults.objective})


@hydra.main(config_path="conf/online", config_name="eval")
def main(cfg: OmegaConf):
    run_dir = Path(cfg.run_dir)
    run_cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    validate(run_cfg.environment, run_cfg.steps, run_cfg.chunks_per_target)
    if cfg.step == "backfill":
        _backfill(run_dir, run_cfg)
        return
    changed = _changed(cfg)
    if cfg.variant is None and changed:
        raise ValueError(f"{', '.join(changed)} differ from conf/online/eval.yaml's: name a "
                         "variant=<name> for them")
    out = success_path(run_dir, 0, cfg.variant).parent
    if cfg.variant is not None:  # its settings, or a check against those its dir holds
        _save_variant(cfg, out)
    if cfg.step == "watch":
        _watch(cfg, run_dir, run_cfg)
    elif cfg.step is not None:
        _score(cfg, run_dir, run_cfg, cfg.step)
    for row in compare_to_step0(load_steps(out)):
        line = f"step={row['step']} stage{row['stage']}={row['successes']}/{row['n']}"
        line += f" margin={row['margin']:.3f}"
        if row["p"] is not None:
            line += f" (lost {row['lost']}, gained {row['gained']}, p={row['p']:.2g})"
        log.info(line)


if __name__ == "__main__":
    main()
