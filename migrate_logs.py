"""Convert old online run logs to the npz run-log format (online/trajectory.py, its writers),
keeping every old file under a legacy/ subdirectory of its folder, at its old relative path.

Each command writes the new files first, then checks them against the old ones, then moves the
old files into legacy/, unless --keep (a reader still uses them). A source whose new files exist
is not written again, so a command reruns: on files kept by an earlier run, it checks and moves.
A failed check moves nothing. Each command prints a JSON line per source: what it wrote, the
check and what it moved.

- trajectory <run dir> ...: stream.jsonl (a task per line) to trajectory/steps<a>-<b>.npz, a row
  per loop step: the env replayed from the first task's start through the executed actions, with
  put_back and the curriculum's changes as the never-reset loop made them (online_train.py's
  _change), every state checked bit for bit; contacts, kicks and put_backs from the replay;
  policy/prederror/log_z_loss from updates.jsonl's policy/pred_error_head, which the loop logged
  a step late, moved onto its row. A #63-recorded run's planned and cem_* carry over from its
  trajectory/ (its states checked equal), the new files staged in .migrate/ until the old ones
  move. Check: the stream's episode, step, stage, pair, goal, start, states and actions; kicks
  and put_backs against its kicks and interventions; per env step, an agent-object contact
  where agent_contacts > 0 and an object-object one where block_contacts > 0; contacts
  symmetric, the diagonal NaN; the head estimates; the #63 run's planned and cem_*. For a
  growing object, the report counts the contact steps whose part (nearest to the contact's
  location, in the body frame) is not among the stream's touched parts. Moves stream.jsonl,
  updates.jsonl, video/ and a #63 trajectory/.
- heldout <run dir> ... [--tol]: each checkpoints/model_step<k>.pth re-scored (GPU) with
  online_train.py's held-out code to heldout/step<k>.npz. Check against heldout.jsonl's row:
  per stage, the term means (each the mean over the segments of the segment's mean), each
  segment's z_loss and the latents' statistics; the report gives the largest absolute and
  relative deviation, the re-score's GPU and the training's. Moves heldout.jsonl when every
  checkpoint has its row and the relative deviation is within --tol.
- success <run dir> ...: each success/step<k>.json to success/step<k>.npz: per goal success and
  margin, gpu, t_eval_s, the checkpoint's step and stage; each goal's final state, or the rows of
  a #63-recorded eval (step<k>.trajectory.npz) with their CEM objective. Check: every field
  equals the JSON's (and the #63 rows), per goal. Moves the JSON (and the rows).
- oracle <in dir> <out dir>: oracle_eval_hanqi.py's old <env>/stage<k>.json, through the
  writers it now uses, to <out dir>/<env>/success/stage<k>.npz (per goal success, ckpt_stage) and
  <env>/config.yaml (planner, objective, seed, workers, future_kicks, commit; the world of every
  stage of the env); a stage<k>-kicks_unknown.json to success/kicks-unknown/ with its own
  config.yaml. Check: success per goal, and the JSON's world is the env's. The JSONs are copied
  to <env>/legacy/, never moved: the in dir stays as it is.
- variants <copies dir> --eval-config <eval.yaml> [--variant <name>] [--into <group>]: an eval
  variant's copies of runs (each dir of the copies dir with a success/), to
  <group>/<run>/success/<variant>/{config.yaml, step<k>.npz}: the MPC budget grid's
  budgets/<job>/budget-s<N>-i<M>-r<R>[-adajepa][-base]/<run> (the variant: the run's parent's
  name), the released model's base/<job>/<run> (base), the recorded H200 evals'
  contact-10k-recorded/<run> (recorded, into the 10k sweep's group). config.yaml is online_eval.py's
  (VARIANT_KEYS): --eval-config (conf/online/eval.yaml at the old eval's commit) with the
  variant's overrides; the released model's variants add checkpoint: model_step0.pth. A variant
  in several jobs must score the same per goal at their common steps; the copy with the most
  steps is kept. Then the copies dir moves to its parent's legacy/.
- restarts <set dir> ... --out <dir>: #58's restarts (explore-cem-heatmap[-cap]/runs[-from<F>]/
  <arm>/log: play.json, cem_log.npz) to <dir>/<arm>-square[-cap50]_from<F>/{config.yaml,
  trajectory/}: the source run's stream replayed to step F, then the restart's actions; episode,
  goal and pair from the source run's targets; planned and cem_* from cem_log.npz. Check: the
  states and actions against play.json, cem_* against cem_log.npz (in the format's dtypes), the
  agent's contacts against #58's grid58 contacts.npz, and the unlogged controls nolog-a/-b
  against the logged play. Moves the arm's dir to <dir>/.../legacy/, a link left in its place.

usage (repo root, ts env; heldout on a GPU): python migrate_logs.py <command> <args> [--keep]
"""

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import gym
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from online.environment import ENV_DIR, block_polygons, stage_world
from online.environment import load as load_env
from online.evals import heldout_losses
from online.policies import put_back
from online.stream import probe_segments, stream_targets
from online.success import _objective
from online.trajectory import CEM, COLUMNS, LOG_Z_LOSS, TRAJECTORY_STEPS_PER_FILE, load
from online.trajectory import save_config, save_heldout, save_success, save_trajectory
from online.trajectory import success_path
from online_eval import VARIANT_KEYS
from online_train import _change
from plan import load_model, segments_dset
from preprocessor import Preprocessor

ORACLE_CONFIG = ("planner", "objective", "commit", "seed", "workers", "future_kicks")
BUDGET = re.compile(r"budget-s(\d+)-i(\d+)-r(\d+)(-adajepa)?(-base)?$")
ADAJEPA = {"_target_": "planning.adajepa_mpc.AdaJEPAMPCPlanner",
           "replay_env": True}  # the budget grid's adajepa.sbatch
LATENTS = ("latent_std", "latent_erank")  # the held-out file's, per stage
RELEASED = "model_step0.pth"  # the run's step-0 checkpoint: the released model
ROOT = Path(__file__).resolve().parent
PLAN_CFG = OmegaConf.load(ROOT / "conf" / "online" / "eval.yaml").plan_cfg  # the evals' MPC
STAGING = ".migrate"  # a #63-recorded run's new trajectory/, until the old one moves to legacy/


def _to_legacy(root, paths):
    """Move each path under root to root/legacy/<its path relative to root>; returns them."""
    moved = []
    for path in paths:
        dst = root / "legacy" / path.relative_to(root)
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        path.rename(dst)
        moved.append(str(path.relative_to(root)))
    return moved


def _split(table):
    """A stacked table (online/trajectory.py's) as its rows, each with its cem_* fields if it
    planned (cem_*[j] is the j-th planned row's)."""
    planned = np.flatnonzero(table["planned"])
    rows = []
    for k in range(len(table["step"])):
        row = {key: v[k] for key, v in table.items() if not key.startswith("cem_")}
        if row["planned"]:
            j = int(np.searchsorted(planned, k))
            row.update({key: v[j] for key, v in table.items() if key.startswith("cem_")})
        rows.append(row)
    return rows


def _eval_rows(path, plan_cfg):
    """A #63-recorded eval's rows (step<k>.trajectory.npz), by goal, then replan, with the
    objective CEM planned each on: plan_cfg's (conf/), staged by the rollout's frames, the plan's
    model steps + 1, as online/success.py's _objective picks it."""
    table = load(path)
    mode = OmegaConf.load(ROOT / "conf" / plan_cfg).objective.mode
    objective = _objective(mode, table["cem_plan"].shape[1] + 1)
    rows = _split(table)
    for row in rows:
        if row["planned"]:
            row["cem_objective"] = objective(int(row["step"]))
    return rows


def _check_success(npz, row, recorded):
    """The npz's fields against the success JSON's row, per goal, and its rows against the
    #63-recorded eval's (recorded, its path; None if unrecorded): the mismatched fields (empty:
    equal)."""
    got = load(npz)
    same = {
        "success": got["success"].dtype == bool and got["success"].tolist() == row["successes"],
        "margin": np.array_equal(got["margin"], np.float32(row["margin"])),
        "gpu": str(got["gpu"]) == row["gpu"],
        "t_eval_s": got["t_eval_s"] == np.float32(row["t_eval_s"]),
        "ckpt_step": int(got["ckpt_step"]) == row["step"],
        "ckpt_stage": int(got["ckpt_stage"]) == row["stage"],
    }
    if recorded is None:  # no rows: each goal's final state
        final = np.float32(row["final_states"])
        same["final_state"] = np.array_equal(got.get("final_state"), final)
        same["no rows"] = "step" not in got
    else:  # each goal's last row ends at its final state
        old = load(recorded)
        for key, value in old.items():
            same[key] = np.array_equal(got.get(key), value.astype(COLUMNS["success"][key]))
        last = np.flatnonzero(np.diff(got["episode"], append=-1))  # each goal's last row
        same["final_state"] = (got["episode"][last].tolist() == list(range(len(row["successes"])))
                               and np.array_equal(got["states"][last, -1],
                                                  np.float32(row["final_states"])))
        same["cem_objective"] = len(got["cem_objective"]) == int(got["planned"].sum())
    return [k for k, ok in same.items() if not ok]


def _convert_success(json_path, run, variant, keep, root, plan_cfg=PLAN_CFG):
    """Write the success JSON's npz into the run (under success/<variant>/ if a variant) with
    online/trajectory.py's writer, its rows from a #63-recorded eval's step<k>.trajectory.npz
    beside the JSON, else each goal's final state; check it; move the JSON (and the rows) to
    root's legacy/ (unless keep): the source's report."""
    row = json.loads(json_path.read_text())
    recorded = json_path.with_name(f"{json_path.stem}.trajectory.npz")
    recorded = recorded if recorded.exists() else None
    npz = success_path(run, row["step"], variant)
    wrote = not npz.exists()
    if wrote:
        rows = [] if recorded is None else [{**r, "stage": row["stage"]}
                                            for r in _eval_rows(recorded, plan_cfg)]
        final = {} if recorded is not None else {"final_state": row["final_states"]}
        save_success(npz, row["successes"], rows, margin=row["margin"], gpu=row["gpu"],
                     t_eval_s=row["t_eval_s"], ckpt_step=row["step"], ckpt_stage=row["stage"],
                     **final)
    bad = _check_success(npz, row, recorded)
    old = [json_path] + ([recorded] if recorded is not None else [])
    moved = [] if keep or bad else _to_legacy(root, old)
    return {"source": str(json_path), "new": str(npz), "rows": recorded is not None,
            "wrote": wrote, "check": "ok" if not bad else f"mismatch {bad}", "moved": moved}


def success(run_dirs, keep):
    """The success command: each run's success/step<k>.json."""
    for run in map(Path, run_dirs):
        for path in sorted((run / "success").glob("step*.json"), key=lambda p: int(p.stem[4:])):
            yield _convert_success(path, run, None, keep, run)


def oracle(in_dir, out_dir):
    """The oracle command: each <env>/stage<k>[-kicks_unknown].json, through the writers
    oracle_eval_hanqi.py uses, then copied to legacy/."""
    for env_dir in sorted(p for p in Path(in_dir).iterdir() if p.is_dir()):
        out = Path(out_dir) / env_dir.name
        env_cfg = OmegaConf.load(ENV_DIR / f"{env_dir.name}.yaml")
        stages = range(len(load_env(env_cfg, "goals")["stages"]))
        worlds = {s: stage_world(env_cfg, s) for s in stages}  # every stage's, as the oracle's
        for path in sorted(env_dir.glob("stage*.json")):
            row = json.loads(path.read_text())
            variant = None if row["future_kicks"] == "known" else f"kicks-{row['future_kicks']}"
            success_dir = out / "success" if variant is None else out / "success" / variant
            config = {**{k: row[k] for k in ORACLE_CONFIG}, "world": worlds}
            save_config((out if variant is None else success_dir) / "config.yaml", config)
            npz = success_dir / f"stage{row['stage']}.npz"
            wrote = not npz.exists()
            if wrote:
                save_success(npz, row["successes"], ckpt_stage=row["stage"])
            got = load(npz)
            same = {
                "environment": row["environment"] == env_dir.name,
                "world": row["world"] == json.loads(json.dumps(worlds[row["stage"]])),
                "success": got["success"].tolist() == row["successes"],
                "ckpt_stage": int(got["ckpt_stage"]) == row["stage"],
            }
            bad = [k for k, ok in same.items() if not ok]
            legacy = out / "legacy" / path.name
            if not bad and not legacy.exists():
                legacy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, legacy)
            yield {"source": str(path), "new": str(npz), "wrote": wrote,
                   "check": "ok" if not bad else f"mismatch {bad}",
                   "copied": str(legacy) if not bad else None}


def _variant_config(eval_config, variant):
    """A variant's config.yaml as online_eval.py writes it (its VARIANT_KEYS): the old eval's
    settings (eval_config: conf/online/eval.yaml at the eval's commit; record_trajectory false if
    it had none) with the variant's overrides, as its launch gave them; the released model's
    variants also name the checkpoint they scored."""
    cfg = OmegaConf.merge({"record_trajectory": False}, OmegaConf.load(eval_config))
    budget = BUDGET.match(variant)
    if variant == "recorded":
        cfg.record_trajectory = True
    elif budget is not None:  # +planner.sub_planner.num_samples, .opt_steps, +planner.max_iter
        n, m, r, adajepa, _ = budget.groups()
        cfg.planner = OmegaConf.merge(cfg.planner, ADAJEPA if adajepa else {}, {
            "sub_planner": {"num_samples": int(n), "opt_steps": int(m)}, "max_iter": int(r)})
    elif variant != "base":
        raise ValueError(f"unknown variant {variant}")
    config = {k: cfg[k] for k in VARIANT_KEYS}
    if variant == "base" or (budget is not None and budget.group(5)):
        config["checkpoint"] = RELEASED
    return config


def _scored(copy):
    """A copy's success rows by step."""
    rows = (json.loads(p.read_text()) for p in (copy / "success").glob("step*.json"))
    return {r["step"]: r for r in rows}


def variants(copies, eval_config, variant, into, keep):
    """The variants command: a copies dir's runs (each dir with a success/; the variant, or each
    run's parent dir's name: a budget), the kept copy of each converted into <into>/<run>/success/
    <variant>/ beside its config.yaml, then the copies dir to its parent's legacy/ once every
    check passed."""
    copies = Path(copies)
    into = Path(into) if into is not None else copies.parent
    found = defaultdict(list)  # (run, variant) -> its copies
    for run in sorted({p.parent for p in copies.glob("**/success")}):
        found[(run.name, variant or run.parent.name)].append(run)
    ok = True
    for (run, name), runs in sorted(found.items()):
        scored = [_scored(r) for r in runs]
        kept = max(range(len(runs)), key=lambda i: len(scored[i]))
        same = all(  # the per-goal fields at the common steps
            a[s][k] == b[s][k] for a in scored for b in scored for s in set(a) & set(b)
            for k in ("successes", "margin", "final_states", "stage"))
        out = into / run / "success" / name
        save_config(out / "config.yaml", _variant_config(eval_config, name))
        for step in sorted(scored[kept]):
            report = _convert_success(runs[kept] / "success" / f"step{step}.json", into / run,
                                      name, True, copies.parent)
            ok &= report["check"] == "ok" and same
            yield {**report, "variant": name, "copies": [str(r) for r in runs],
                   "copies_equal": same}
    moved = [] if keep or not ok else _to_legacy(copies.parent, [copies])
    yield {"source": str(copies), "check": "ok" if ok else "failed", "moved": moved}


def _old(run, name):
    """An old file of the run: where it was, or under legacy/ once moved."""
    path = run / name
    return path if path.exists() else run / "legacy" / name


def _run_env(run):
    """The run's config, the released model's (hydra.yaml) and a fresh env of the run's."""
    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    model_cfg = OmegaConf.load(run / "hydra.yaml")
    env = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs).unwrapped
    return cfg, model_cfg, env


def _worlds(cfg):
    return [stage_world(cfg.environment, s) for s in range(len(cfg.environment.curriculum) + 1)]


def _step(env, action):
    """One env step as online_train.py's loop takes it in a never-reset world: env.step, then
    put_back. Returns the state after both, the step's contacts and kicks, and each object's
    put_back shift."""
    _, _, _, info = env.step(action)
    put_backs = np.zeros((len(env.blocks), 2), np.float32)
    for i, shift in put_back(env):
        put_backs[i] += shift
    return env._get_obs(), info["contacts"], np.asarray(info["kicks"], np.float32), put_backs


def _same(state, want, where, e):
    if not np.array_equal(state, want):
        raise ValueError(f"{where}: the replay leaves the log at env step {e}: {state} vs {want}")


def _head(run, steps):
    """prederror's head estimate per row (index: the loop step) from updates.jsonl's
    policy/pred_error_head, which the loop logged on the next step's row; NaN where none."""
    head = np.full(steps + 1, np.nan, np.float32)
    with open(_old(run, "updates.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            if "policy/pred_error_head" in row:
                head[row["step"] - 1] = row["policy/pred_error_head"]
    return head


def _replay_stream(run, env, until=None):
    """The training rows of the run's stream.jsonl, a loop step each, to step `until` (all if
    None): env replayed from the first task's start through the executed actions, with
    put_back and the curriculum's changes as the never-reset loop made them, every state checked
    against the stream's; contacts, kicks and put_backs from the replay."""
    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    fs = OmegaConf.load(run / "hydra.yaml").frameskip
    if cfg.reset != "never":  # every old run's; a per-task world's tasks replay apart
        raise ValueError(f"{run}: reset={cfg.reset}, not never")
    worlds = _worlds(cfg)
    head = _head(run, cfg.steps) if cfg.policy.name == "prederror" else None
    with open(_old(run, "stream.jsonl")) as f:
        for episode, line in enumerate(f):
            task = json.loads(line)
            s, (first, last) = task["stage"], task["steps"]
            if until is not None and first > until:
                return
            states = np.asarray(task["states"], np.float32)
            actions = np.asarray(task["actions"], np.float32)
            start = np.asarray(task["start_state"], np.float32)
            goal = np.asarray(task["goal_state"], np.float32)
            if episode == 0:
                env.update_env(worlds[s])
                env.prepare(cfg.seed, start)
            elif "change" in task:
                change = cfg.environment.curriculum[s - 1]
                shift, agent = _change(env, change, worlds[s]["objects"][change.object])
                record = task["change"]
                assert (record["shift"] == (None if shift is None else shift.tolist())
                        and record["agent"] == (None if agent is None else agent.tolist())), run
            where = f"{run} task {episode}"
            _same(env._get_obs(), states[0], where, 0)
            for c, step in enumerate(range(first, last + 1)):
                cols = []
                for e in range(c * fs, (c + 1) * fs):
                    cols.append(_step(env, actions[e]))
                    _same(cols[-1][0], states[e + 1], where, e + 1)
                row = {"episode": episode, "step": step, "stage": s, "goal": goal,
                       "start": start, "seed": cfg.seed, "pair": task["pair"],
                       "states": states[c * fs : (c + 1) * fs + 1],
                       "actions": actions[c * fs : (c + 1) * fs],
                       "reached": bool(env.eval_state(goal, cols[-1][0])["success"]),
                       **dict(zip(("contacts", "kicks", "put_backs"),
                                  (np.stack(x) for x in list(zip(*cols))[1:])))}
                if head is not None:
                    row[LOG_Z_LOSS] = head[step]
                yield row
                if step == until:
                    return


def _spans(root):
    """root/trajectory/'s files, by the loop steps they hold: [(first, last, path)] in order."""
    files = (root / "trajectory").glob("steps*.npz")
    return sorted((*map(int, f.stem[len("steps"):].split("-")), f) for f in files)


def _is_63(root):
    """Whether root/trajectory/ holds a #63-recorded run's rows: files without pair."""
    spans = _spans(root)
    if not spans:
        return False
    with np.load(spans[0][2]) as f:
        return "pair" not in f.files


def _complete(root, steps):
    """Whether root/trajectory/ holds new rows (with pair) of loop steps 1 to steps, no gap."""
    spans = _spans(root)
    ends = [1] + [b + 1 for _, b, _ in spans]
    return bool(spans) and [a for a, _, _ in spans] == ends[:-1] and ends[-1] == steps + 1 \
        and not _is_63(root)


def _old63(run):
    """The dir whose trajectory/ holds a #63-recorded run's old rows: the run's, or legacy/ once
    moved; None for an unrecorded run."""
    return next((d for d in (run, run / "legacy") if _is_63(d)), None)


def _recorded(old63):
    """A #63-recorded run's planned flags and cem_* fields by loop step, from old63/trajectory/:
    {step: (states, fields)}."""
    keep = ("planned", *CEM)
    return {int(row["step"]): (row["states"], {k: v for k, v in row.items() if k in keep})
            for row in _split(load(old63))}


def _write_trajectory(run, root, old63):
    """Rebuild the run's training rows (_replay_stream) and write them to root/trajectory/,
    TRAJECTORY_STEPS_PER_FILE loop steps a file; with old63 (a #63-recorded run's old rows), its
    planned and cem_* carried over, with cem_objective, after its states are checked equal."""
    cfg, _, env = _run_env(run)
    recorded = _recorded(old63) if old63 is not None else None
    rows = []
    for row in _replay_stream(run, env):
        if recorded is not None:
            states, fields = recorded[row["step"]]
            _same(states, row["states"], f"{run} #63 row {row['step']}", 0)
            row.update(fields)
            if row["planned"]:
                row["cem_objective"] = f"policy/{cfg.policy.name}"
        rows.append(row)
        if len(rows) == TRAJECTORY_STEPS_PER_FILE:
            save_trajectory(root, rows)
            rows = []
    if rows:
        save_trajectory(root, rows)


def _stream_columns(run, n_objects, fs):
    """The stream's per-row columns, as the new rows hold them: the dense kicks and put_backs
    (interventions summed per env step and object), and per env step whether the agent touched
    each object and whether two objects touched (agent_contacts, block_contacts > 0)."""
    cols = defaultdict(list)
    with open(_old(run, "stream.jsonl")) as f:
        for episode, line in enumerate(f):
            task = json.loads(line)
            n = len(task["actions"])
            before = (task["steps"][0] - 1) * fs  # the run's env steps before the task's
            kicks, put_backs = (np.zeros((n, n_objects, 2), np.float32) for _ in range(2))
            for k in task["kicks"]:
                kicks[k["env_step"] - 1 - before, k["object"]] = k["direction"], k["speed"]
            for i in task["interventions"]:
                put_backs[i["env_step"] - 1 - before, i["object"]] += np.asarray(i["shift"])
            states = np.asarray(task["states"], np.float32)
            start = task["start_state"]
            for c, step in enumerate(range(task["steps"][0], task["steps"][1] + 1)):
                e = slice(c * fs, (c + 1) * fs)
                for key, value in (
                        ("episode", episode), ("step", step), ("stage", task["stage"]),
                        ("pair", task["pair"]), ("goal", np.float32(task["goal_state"])),
                        ("start", np.float32(start)), ("states", states[c * fs:(c + 1) * fs + 1]),
                        ("actions", np.float32(task["actions"][e])), ("kicks", kicks[e]),
                        ("put_backs", put_backs[e]),
                        ("agent_touch", np.asarray(task["agent_contacts"][e]) > 0),
                        ("block_touch", np.asarray(task["block_contacts"][e]) > 0),
                        ("touched", task["touched"][e])):
                    cols[key].append(value)
    return cols


def _check_trajectory(run, root, old63):
    """The trajectory files under root against the run's stream.jsonl and updates.jsonl, and a
    #63-recorded run's planned and cem_* against its old rows (old63): the mismatched fields,
    each with its count of rows (empty: equal); what the rows hold (counts); and for a growing
    object, _parts."""
    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    fs = OmegaConf.load(run / "hydra.yaml").frameskip
    new = load(root)
    n_objects = new["kicks"].shape[2]
    old = _stream_columns(run, n_objects, fs)
    contacts = new["contacts"]  # (rows, fs, N + 2, N + 2, 2)
    got = {"agent_touch": ~np.isnan(contacts[:, :, 0, 1 : n_objects + 1, 0]),
           "block_touch": (~np.isnan(contacts[:, :, 1, 2, 0]) if n_objects == 2
                           else np.zeros(contacts.shape[:2], bool))}
    bad = {}
    for key in ("episode", "step", "stage", "pair", "goal", "start", "states", "actions",
                "kicks", "put_backs", "agent_touch", "block_touch"):
        want = np.stack(old[key])
        value = got.get(key, new.get(key))
        same = np.array_equal(value, want) if value is not None else False
        if not same:
            bad[key] = int((value.reshape(len(want), -1) != want.reshape(len(want), -1))
                           .any(1).sum()) if value is not None and value.shape == want.shape \
                else "missing or misshapen"
    swapped = np.swapaxes(contacts, 2, 3)
    if not np.array_equal(contacts, swapped, equal_nan=True):
        bad["contacts symmetric"] = "no"
    if not np.isnan(np.diagonal(contacts, axis1=2, axis2=3)).all():
        bad["contacts diagonal NaN"] = "no"
    if cfg.policy.name == "prederror":
        want = _head(run, cfg.steps)[new["step"]]
        if not np.array_equal(new.get(LOG_Z_LOSS), want, equal_nan=True):
            bad[LOG_Z_LOSS] = "differs"
    if old63 is not None:
        recorded = load(old63)
        for key in [k for k in recorded if k == "planned" or k.startswith("cem_")]:
            if not np.array_equal(new.get(key), recorded[key]):
                bad[key] = "differs from the #63 rows"
    counts = {"rows": len(new["step"]), "kicks": int((new["kicks"][..., 1] > 0).sum()),
              "put_backs": int(new["put_backs"].any(-1).sum()),
              "agent_contact_steps": int(got["agent_touch"].any(-1).sum()),
              "block_contact_steps": int(got["block_touch"].sum()),
              "planned": int(new["planned"].sum()) if "planned" in new else None}
    parts = _parts(cfg, new, old["touched"]) if cfg.environment.curriculum and any(
        c.change == "grow" for c in cfg.environment.curriculum) else None
    return bad, counts, parts


def _parts(cfg, new, touched):
    """For a run whose objects grow: per env step in which the agent touched object 0, the part
    its contact location lies on (nearest, in the body frame at the step's end, its put_back
    shift undone) against the stream's touched parts. Returns the contact steps, those whose
    part is not among the touched, and those with several parts touched."""
    worlds = _worlds(cfg)
    loc = new["contacts"][:, :, 0, 1]  # the agent's contact with object 0, (rows, fs, 2)
    end = new["states"][:, 1:, 2:5] - np.pad(new["put_backs"][:, :, 0], ((0, 0), (0, 0), (0, 1)))
    steps = disagree = several = 0
    polygons = {}
    for k in range(len(loc)):
        s = int(new["stage"][k])
        if s not in polygons:
            obj = worlds[s]["objects"][0]
            built = block_polygons({"shape": obj["shape"]})  # part 0, then each growth
            polygons[s] = ([unary_union([Polygon(p) for p in built])]
                           + [Polygon(t) for t in obj["grown"]])
        for e in range(loc.shape[1]):
            if np.isnan(loc[k, e, 0]):
                continue
            x, y, angle = end[k, e]
            c, s_ = np.cos(-angle), np.sin(-angle)
            px, py = loc[k, e] - (x, y)
            body = Point(c * px - s_ * py, s_ * px + c * py)
            part = int(np.argmin([p.distance(body) for p in polygons[s]]))
            steps += 1
            disagree += part not in touched[k][e]
            several += len(touched[k][e]) > 1
    return {"contact_steps": steps, "part_not_touched": disagree, "several_parts": several,
            "share_disagree": disagree / steps if steps else None}


def trajectory(run_dirs, keep):
    """The trajectory command: each run's stream.jsonl to trajectory/ by replay (staged in
    .migrate/ beside a #63-recorded run's trajectory/); then stream.jsonl, updates.jsonl, video/
    and the #63 trajectory/ to legacy/."""
    for run in map(Path, run_dirs):
        cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
        staged = (run / STAGING).exists() or _is_63(run)
        root = run / STAGING if staged else run
        old63 = _old63(run)
        wrote = not _complete(root, cfg.steps)
        if wrote:
            _write_trajectory(run, root, old63)
        bad, counts, parts = _check_trajectory(run, root, old63)
        moved = []
        if not keep and not bad:
            names = ("stream.jsonl", "updates.jsonl", "video") + (("trajectory",) if staged else ())
            moved = _to_legacy(run, [run / n for n in names if (run / n).exists()])
            if staged:  # the new rows in the old one's place
                (root / "trajectory").rename(run / "trajectory")
                root.rmdir()
        yield {"source": str(run / "stream.jsonl"), "new": str(root / "trajectory"),
               "wrote": wrote, "check": "ok" if not bad else f"mismatch {bad}", "counts": counts,
               "parts": parts, "moved": moved}


def _check_heldout(run, step, row):
    """Checkpoint step's held-out file against its heldout.jsonl row: per stage, the largest
    absolute and relative deviation of the term means (over the stage's segments, each the mean
    of its rows with a window), of each segment's z_loss and of the latents' statistics."""
    table = load(run / "heldout" / f"step{step}.npz")
    pairs = []  # (the new file's value, the old row's)
    stages = sorted(set(table["stage"].tolist()))
    assert [f"stage{s}" for s in stages] == sorted(row["loss"]), (run, step)
    for k, s in enumerate(stages):
        rows = table["stage"] == s
        segments = [rows & (table["episode"] == i) for i in np.unique(table["episode"][rows])]
        pairs += [(np.mean([np.nanmean(table[t][m]) for m in segments]), want)
                  for t, want in row["loss"][f"stage{s}"].items()]
        assert len(segments) == len(row["segment_z_loss"][f"stage{s}"]), (run, step, s)
        pairs += [(np.nanmean(table["z_loss"][m]), want)
                  for m, want in zip(segments, row["segment_z_loss"][f"stage{s}"])]
        pairs += [(table[key][k], want) for key, want in row["latent"][f"stage{s}"].items()]
    got, want = np.array(pairs, np.float64).T
    dev = np.abs(got - want)  # NaN stays NaN: max() then fails any check
    return {"abs": float(np.max(dev)), "rel": float(np.max(dev / np.maximum(np.abs(want), 1e-12)))}


def _train_gpu(run):
    """The GPU the run trained on, from its wandb config; None if it logged none."""
    for path in sorted(run.glob("wandb/run-*/files/config.yaml")):
        gpu = OmegaConf.load(path).get("gpu")
        if gpu is not None:
            return gpu.value
    return None


def heldout(run_dirs, keep, tol):
    """The heldout command: each run's checkpoints re-scored to heldout/step<k>.npz; then its
    heldout.jsonl to legacy/ if every step's relative deviation is within tol."""
    for run in map(Path, run_dirs):
        old = {r["step"]: r for r in map(json.loads, open(_old(run, "heldout.jsonl")))}
        steps = sorted(int(p.stem[len("model_step"):])
                       for p in (run / "checkpoints").glob("model_step*.pth"))
        todo = [k for k in steps if not (run / "heldout" / f"step{k}.npz").exists()]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if todo:
            cfg, model_cfg, env = _run_env(run)
            dset = segments_dset(model_cfg)
            preprocessor = Preprocessor(
                action_mean=dset.action_mean, action_std=dset.action_std,
                state_mean=dset.state_mean, state_std=dset.state_std,
                proprio_mean=dset.proprio_mean, proprio_std=dset.proprio_std,
                transform=dset.transform)
            probes = probe_segments(env, preprocessor, model_cfg.frameskip,
                                    load_env(cfg.environment, "heldout"), _worlds(cfg))
        for k in todo:
            wm = load_model(run / "checkpoints" / f"model_step{k}.pth", model_cfg,
                            model_cfg.num_action_repeat, device=device)
            wm.eval()  # as online_train.py runs it
            wm.requires_grad_(False)
            trainer = hydra.utils.instantiate(cfg.updater, wm=wm)
            rows, latents = heldout_losses(trainer, probes)
            stages = sorted(latents)
            std, erank = ([latents[s][key] for s in stages] for key in LATENTS)
            save_heldout(run / "heldout" / f"step{k}.npz", rows, std, erank)
        devs = [_check_heldout(run, k, old[k]) for k in steps if k in old]
        rel = float(np.max([d["rel"] for d in devs]))  # NaN if any is
        ok = steps == sorted(old) and rel <= tol
        moved = [] if keep or not ok else _to_legacy(run, [run / "heldout.jsonl"])
        gpu = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
        yield {"source": str(run / "heldout.jsonl"), "new": str(run / "heldout"), "wrote": todo,
               "gpu": gpu if todo else None, "train_gpu": _train_gpu(run),
               "steps_equal": steps == sorted(old),
               "max_abs": float(np.max([d["abs"] for d in devs])), "max_rel": rel,
               "check": "ok" if ok else f"deviation {rel:.3g} > {tol}", "moved": moved}


GRID58 = {  # #58's contact gates (grid.py's contacts.npz), per restart set: (cap, from) -> dir
    ("", 500): "grid58", ("", 2500): "grid58/from2500", ("", 5000): "grid58/from5000",
    ("-cap50", 500): "grid58/capped", ("-cap50", 2500): "grid58/capped-from2500",
    ("-cap50", 5000): "grid58/capped-from5000"}
RESTART_CONFIG = ("run", "ckpt", "from", "steps", "cem")


def _restart_rows(log_dir):
    """A #58 restart's rows, loop steps F+1 to F+N, and its config: its source run's stream
    replayed to step F, then the restart's executed actions (play.json), with put_back, every
    state checked (the stream's, then play.json's); the episode, goal and pair from the source
    run's target schedule; planned and cem_* from cem_log.npz (less target, plan_target and
    agent). Also the play's agent contacts, (env steps, objects) bool."""
    play = json.loads((log_dir / "play.json").read_text())
    run, first = Path(play["run"]), play["from"]
    cfg, model_cfg, env = _run_env(run)
    fs = model_cfg.frameskip
    if cfg.environment.curriculum:  # #58 played the square world alone
        raise ValueError(f"{log_dir}: the source run's world changes")
    for _ in _replay_stream(run, env, until=first):  # leaves env at step F
        pass
    targets = stream_targets(load_env(cfg.environment, "goals"), cfg.environment.curriculum,
                             cfg.steps, cfg.chunks_per_target, cfg.seed)
    starts = np.cumsum([0] + [t[3] for t in targets])
    assert first in starts, f"{log_dir}: step {first} starts no target"
    states = np.asarray(play["states"], np.float32)
    actions = np.asarray(play["executed"], np.float32)
    _same(env._get_obs(), states[0], log_dir, 0)
    with np.load(log_dir / "cem_log.npz") as f:
        cem = {k: f[k] for k in ("step", "pos", "score", "plan", "plan_path")}
    planned = {int(s): j for j, s in enumerate(cem["step"])}
    rows = []
    for k, step in enumerate(range(first + 1, first + play["steps"] + 1)):
        t = int(np.searchsorted(starts, step) - 1)  # the target the step plays in
        stage_, pair_idx, pair, _ = targets[t]
        goal = np.asarray(pair["goal"], np.float32)
        cols = []
        for e in range(k * fs, (k + 1) * fs):
            cols.append(_step(env, actions[e]))
            _same(cols[-1][0], states[e + 1], log_dir, e + 1)
        row = {"episode": t, "step": step, "stage": stage_, "goal": goal,
               "start": states[(starts[t] - first) * fs], "seed": cfg.seed, "pair": pair_idx,
               "states": states[k * fs : (k + 1) * fs + 1],
               "actions": actions[k * fs : (k + 1) * fs],
               "reached": bool(env.eval_state(goal, cols[-1][0])["success"]),
               "planned": step in planned,
               **dict(zip(("contacts", "kicks", "put_backs"),
                          (np.stack(x) for x in list(zip(*cols))[1:])))}
        if cfg.policy.name == "prederror":
            row[LOG_Z_LOSS] = np.float32(np.nan)  # the restart logged no head estimate
        if step in planned:
            j = planned[step]
            row.update(cem_objective=f"policy/{cfg.policy.name}", cem_pos=cem["pos"][j],
                       cem_score=cem["score"][j], cem_plan=cem["plan"][j],
                       cem_plan_path=cem["plan_path"][j])
        rows.append(row)
    return rows, {k: play[k] for k in RESTART_CONFIG}


def _check_restart(out, log_dir, gate):
    """The restart's trajectory file against play.json (states, actions) and cem_log.npz (the
    cem_* fields of the planned rows), and its agent contacts against #58's gate (grid58's
    contacts.npz, the play's env steps): the mismatched fields. nolog-a and nolog-b, the
    unlogged controls beside log/, must play the logged run's first states."""
    new = load(out)
    play = json.loads((log_dir / "play.json").read_text())
    with np.load(log_dir / "cem_log.npz") as f:
        cem = dict(f)
    bad = []
    fs = new["actions"].shape[1]
    if not np.array_equal(np.concatenate([new["states"][:1, 0], new["states"][:, 1:].reshape(
            -1, new["states"].shape[-1])]), np.float32(play["states"])):
        bad.append("states")
    if not np.array_equal(new["actions"].reshape(-1, 2), np.float32(play["executed"])):
        bad.append("actions")
    if new["step"][new["planned"]].tolist() != cem["step"].tolist():
        bad.append("planned")
    for key in ("pos", "score", "plan", "plan_path"):  # in the format's dtypes (CEM)
        if not np.array_equal(new[f"cem_{key}"], cem[key].astype(CEM[f"cem_{key}"])):
            bad.append(f"cem_{key}")
    touch = ~np.isnan(new["contacts"][:, :, 0, 1:-1, 0]).reshape(len(new["step"]) * fs, -1)
    with np.load(gate / "contacts.npz") as f:
        want = f[f"{play['policy']}_contacts"][-len(touch):] > 0
    if not np.array_equal(touch, want):
        bad.append(f"agent contacts vs {gate}/contacts.npz")
    for control in ("nolog-a", "nolog-b"):
        if (log_dir.parent / control).exists():
            states = json.loads((log_dir.parent / control / "play.json").read_text())["states"]
            if states != play["states"][: len(states)]:
                bad.append(control)
    return bad


def restarts(sets, out_dir, keep):
    """The restarts command: each #58 restart set dir (runs, runs-from2500, ... of
    explore-cem-heatmap[-cap]), per arm, to <out dir>/<arm>-square[-cap50]_from<F>/
    {config.yaml, trajectory/}; then the arm's dir moves to its legacy/, a link left behind."""
    for runs in map(Path, sets):
        cap = "-cap50" if runs.parent.name.endswith("-cap") else ""
        first = 500 if runs.name == "runs" else int(runs.name[len("runs-from"):])
        gate = runs.parent.parent / "explore-cem-heatmap" / GRID58[(cap, first)]
        for arm in sorted(p for p in runs.iterdir() if p.is_dir() and not p.is_symlink()):
            out = Path(out_dir) / f"{arm.name}-square{cap}_from{first}"
            wrote = not (out / "trajectory").exists()
            if wrote:
                rows, config = _restart_rows(arm / "log")
                save_trajectory(out, rows)
                save_config(out / "config.yaml", config)
            bad = _check_restart(out, arm / "log", gate)
            moved = []
            if not keep and not bad:
                arm.rename(out / "legacy")
                arm.symlink_to(out / "legacy")
                moved = [str(arm)]
            yield {"source": str(arm), "new": str(out), "wrote": wrote,
                   "check": "ok" if not bad else f"mismatch {bad}", "moved": moved}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("success", "trajectory", "heldout", "restarts", "variants"):
        p = sub.add_parser(name)
        p.add_argument("dirs", nargs="+" if name != "variants" else 1)
        p.add_argument("--keep", action="store_true", help="leave the old files where they are")
    sub.choices["heldout"].add_argument("--tol", type=float, default=1e-3,
                                        help="the largest relative deviation that moves")
    sub.choices["restarts"].add_argument("--out", required=True, help="the restarts' group dir")
    p = sub.choices["variants"]
    p.add_argument("--eval-config", required=True, help="eval.yaml at the old eval's commit")
    p.add_argument("--variant", help="the variant's name; default: each run's parent dir's")
    p.add_argument("--into", help="the group the runs belong to; default: the copies' parent")
    p = sub.add_parser("oracle")
    p.add_argument("in_dir")
    p.add_argument("out_dir")
    args = parser.parse_args()
    if args.command == "oracle":
        reports = oracle(args.in_dir, args.out_dir)
    elif args.command == "variants":
        reports = variants(args.dirs[0], args.eval_config, args.variant, args.into, args.keep)
    elif args.command == "heldout":
        reports = heldout(args.dirs, args.keep, args.tol)
    elif args.command == "restarts":
        reports = restarts(args.dirs, args.out, args.keep)
    else:
        reports = globals()[args.command](args.dirs, args.keep)
    failed = 0
    for report in reports:
        print(json.dumps(report), flush=True)
        failed += report["check"] != "ok"
    raise SystemExit(failed > 0)


if __name__ == "__main__":
    main()
