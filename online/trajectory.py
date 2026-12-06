"""A run's logs: npz files of rows, a row per model step (the frameskip env steps one CEM call
plans), with the run's config enough to replay the env bit for bit from an episode's start.

A run dir holds, beside its yaml files, online_train.log, done, wandb/ and checkpoints/:
- trajectory/steps<first>-<last>.npz: the training's rows, TRAJECTORY_STEPS_PER_FILE loop steps
  a file (online_train.py);
- heldout/step<k>.npz: the held-out losses of checkpoint k, a row per segment model step
  (online_train.py);
- success/step<k>.npz: the eval of checkpoint k (online_eval.py); success/<variant>/step<k>.npz
  under an eval variant, whose settings are success/<variant>/config.yaml.
The oracle's dir (oracle_eval_hanqi.py), per environment, holds config.yaml, its settings, and
success/stage<k>.npz, the oracle's success on stage k's eval goals; under a variant (e.g.
kicks-unknown), success/<variant>/config.yaml and success/<variant>/stage<k>.npz.

Per row (D: the state's width, 2 + 3 per object + 2: 7 for one object, 10 for two; N: the
objects; the shapes are a row's):
- episode () int32: the task in training; the goal in the eval; the segment (its index in the
  stage's) in the held-out file;
- step () int32: the loop step in training; the replan in the eval; the model step in the
  segment in the held-out file;
- stage () int32: the curriculum stage;
- states (frameskip + 1, D) float32: the state before the step's first action, then after each
  of its actions (and put_back);
- actions (frameskip, 2) float32: the env actions env.step took, after the arena clip;
- goal (D,) float32: the episode's goal state. Training and eval;
- start (D,) float32 and seed () int64: the state and seed prepare(seed, start) took at the
  episode's start. With reset=never only the first task is prepared: a later task's start is the
  last one's end, its states[0]. Training and eval;
- pair () int32: the task's index in its stage's train pairs. Training;
- reached () bool: the goal is met at the row's end, by the env's own check (eval_state).
  Training and eval;
- planned () bool: CEM planned the row (not contact play, a warm-up or a random draw). Training
  and eval;
- goal_latent_dist (frameskip + 1,) float32: per state, the planner's last objective (plan_cfg's
  alpha) between the checkpoint's encoding of the state's frame and of the goal's: the mean
  squared error over the visual latents + alpha x that over the proprio latents. The eval
  (online/success.py's goal_latent_dist; replay_goal_latent_dist back-fills an older eval's rows);
- contacts (frameskip, N + 2, N + 2, 2) float32 px: per env step and pair of entities (the
  agent, the objects in env order, the walls), the mean location of the contact points pymunk
  reported for the pair in the step's physics substeps (PushTEnv's info); NaN where the pair did
  not touch; symmetric, its diagonal NaN. Training;
- kicks (frameskip, N, 2) float32: per env step, each object's kick, its direction (rad) and
  speed (px/s); (0, 0) for none. Training;
- put_backs (frameskip, N, 2) float32 px: per env step, the shift put_back gave each object;
  (0, 0) for none. Training;
- policy/prederror/log_z_loss () float32: prederror's head estimate of the log one-step
  prediction error of the row's transition; NaN where it made none. Training, prederror only;
- policy/prederror/calibration/estimated_log_z_loss, realized_log_z_loss,
  realized_log_z_visual_loss, realized_log_z_proprio_loss () float32: the row's own transition
  scored in observe, as PR66 scored it: under the model before the update that follows the row
  and the head as it trained at the row's start, the head's estimate, and the realized log
  one-step prediction error (the head's target) and the log of its visual and its proprio
  dims' mean squared error; history_frames () int32: the frames of its window before the end
  frame. NaN and 0 where the window crosses a put-back. Training, prederror only;
- policy/prederror/head_steps () int32: the Adam steps prederror's head took at the row's start
  (0 where it did not train, or head_contact_only gated it). Training, prederror only;
- policy/prederror/contact_play () bool: the policy played contact in the row (a warm-up or a
  prederror_contact contact phase). Training, prederror only;
- z_loss, z_visual_loss, z_proprio_loss, curvature_loss_used_for_training, loss () float32: the
  world model's loss terms (online/evals.py's wm_losses, in eval mode) on the window of
  num_hist + num_pred frames that ends at the row's end frame; NaN for the segment's first rows,
  which have none. The held-out file;
- cem_objective () str: the objective CEM planned on, policy/<policy> in training, eval/last or
  eval/all in the eval (the staged objective: last while the replan < the rollout's frames - 1);
- cem_pos (iters, samples, T, 2) float16 px: each candidate's agent position at the end of each
  model step (_agent_path, from the agent in states[0]). T is the call's longest horizon (the
  recorder's horizon, if set); an iteration that scored fewer model steps is NaN past them;
- cem_horizon (iters,) int32: the model steps each iteration scored; only where one scored fewer
  than T (absent: T in every iteration);
- cem_score (iters, samples) float32: minus the loss of the planner's objective, the one CEM
  ranked, or, under a search that ranks on another score, the objective it keeps for the plan;
- cem_elite (iters, samples) bool: the candidates each iteration kept to make the next
  distribution; only where the planner passes them;
- cem_dns (iters, samples) float32: the score a diversity search ranked on (NaN where it made
  none); cem_carried (iters, samples) bool: a candidate carried into the iteration from an
  earlier one; only where the planner passes them;
- cem_source (iters, samples) uint8: where a heuristic population seeded the call, each
  candidate's source in the first iteration (0 search, 1 radial push, 2 contact rule; slot 0 is
  the mean), 0 in every later iteration: not ancestry. Only where the planner passes it; stack
  gives 0 to the planned rows of calls without it;
- cem_plan (T, frameskip * 2) float32: the plan returned, normalized; NaN past its length;
- cem_plan_path (T * frameskip, 2) float32 px: its agent position after each env step; NaN past
  the plan's end.
The cem_* fields hold the planned rows alone, in order: cem_*[j] is row flatnonzero(planned)[j]'s.
Training records them unless record_trajectory is off; the eval only with record_trajectory.
A file without a planned row (contact) has none.

File fields:
- held-out: latent_std and latent_erank (stages,) float32, per stage (online/evals.py's
  latent_stats). A file converted from an old run's heldout.jsonl has no rows, and instead
  stage_<term> (stages,) float32, each loss term's mean per stage (heldout_means' reduction), and
  segment_z_loss (stages, segments) float32, z_loss per segment;
- success: success (goals,) bool and margin (goals,) float32, per goal (eval_state); gpu () str;
  t_eval_s () float32; ckpt_step and ckpt_stage () int32: the checkpoint's step and the stage
  whose goals it scored. A file converted from an old eval has no rows, and final_state
  (goals, D) float32 instead; a new eval's is each goal's last row's states[-1]. The oracle's
  holds success and ckpt_stage alone.

A replay starts only where prepare ran, at an episode's start: the state lacks the blocks'
velocities, the kick RNG's position and pymunk's contact state.
Recording copies tensors off CEM's path and runs the env's success check: it draws from no RNG,
steps no env and runs no model.
"""

import os
import re
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf

from online.policies import _agent_path

TRAJECTORY_STEPS_PER_FILE = 500  # loop steps per trajectory file, ~24 MB with CEM
LOG_Z_LOSS = "policy/prederror/log_z_loss"  # the head's estimate of the row's transition's
TRANSITION_STATS = (LOG_Z_LOSS,)  # a policy's, of the last row's transition
HEAD_STEPS = "policy/prederror/head_steps"
CONTACT_PLAY = "policy/prederror/contact_play"
CALIBRATION = {k: f"policy/prederror/calibration/{name}" for k, name in (  # PR66's, pre-update
    ("estimate", "estimated_log_z_loss"), ("z_loss", "realized_log_z_loss"),
    ("z_visual_loss", "realized_log_z_visual_loss"),
    ("z_proprio_loss", "realized_log_z_proprio_loss"), ("frames", "history_frames"))}
CHUNK_STATS = (HEAD_STEPS, CONTACT_PLAY, *CALIBRATION.values())  # a policy's, of the row's chunk
HELDOUT_TERMS = ("z_loss", "z_visual_loss", "z_proprio_loss",
                 "curvature_loss_used_for_training", "loss")
CEM = {"cem_objective": str, "cem_pos": np.float16, "cem_horizon": np.int32,
       "cem_score": np.float32, "cem_elite": np.bool_, "cem_dns": np.float32,
       "cem_carried": np.bool_, "cem_source": np.uint8,
       "cem_plan": np.float32, "cem_plan_path": np.float32}
MASKS = {"elite": "cem_elite", "dns": "cem_dns", "carried": "cem_carried",
         "source": "cem_source"}  # record()'s extras
ROW = {"episode": np.int32, "step": np.int32, "stage": np.int32, "states": np.float32,
       "actions": np.float32}  # the columns of every file
EPISODE = {"goal": np.float32, "start": np.float32, "seed": np.int64, "reached": np.bool_,
           "planned": np.bool_}  # the columns of training and the eval
COLUMNS = {  # each file's columns, by kind, and their dtypes
    "trajectory": {**ROW, **EPISODE, "pair": np.int32, "contacts": np.float32,
                   "kicks": np.float32, "put_backs": np.float32,
                   LOG_Z_LOSS: np.float32, HEAD_STEPS: np.int32, CONTACT_PLAY: np.bool_,
                   **{k: np.float32 for k in CALIBRATION.values()},
                   CALIBRATION["frames"]: np.int32, **CEM},
    "heldout": {**ROW, **{t: np.float32 for t in HELDOUT_TERMS}},
    "success": {**ROW, **EPISODE, "goal_latent_dist": np.float32, **CEM},
}
HELDOUT = {"latent_std": np.float32, "latent_erank": np.float32, "segment_z_loss": np.float32,
           **{f"stage_{t}": np.float32 for t in HELDOUT_TERMS}}  # file fields
SUCCESS = {"success": np.bool_, "margin": np.float32, "final_state": np.float32, "gpu": str,
           "t_eval_s": np.float32, "ckpt_step": np.int32, "ckpt_stage": np.int32}  # file fields


class CEMRecorder:
    """Records a CEMPlanner's calls (cem.recorder). env gives the PD constants _agent_path reads;
    where() gives the call's step and every goal's proprio as the env runs from it, (goals, 4):
    the agent's position and velocity, as in its row's states[0]; clip: whether the env's actions
    are clipped into the arena (_agent_path); fields: whether to keep the cem_* fields, or only
    which goals each call planned; horizon: the model steps every call's fields are padded to
    (None: each call's longest), so a run whose calls differ still stacks."""

    def __init__(self, env, preprocessor, frameskip, where, clip, fields=True, horizon=None):
        self.env, self.frameskip, self.where, self.clip = env, frameskip, where, clip
        self.fields, self.horizon = fields, horizon
        self.mean = torch.as_tensor(preprocessor.action_mean, dtype=torch.float64)
        self.std = torch.as_tensor(preprocessor.action_std, dtype=torch.float64)
        self._calls = []
        self._scored = []

    def record(self, goals, action, loss, **extras):
        """Keep a scored batch: goals (g,), their candidates (g, samples, T, action dim), T the
        model steps this iteration scored, and losses (g, samples); extras, each (g, samples),
        of MASKS' (elite, dns, carried, source), as the planner has them. Source labels the
        initial proposals only: 0 ordinary search, 1 radial, 2 contact rule; not ancestry."""
        unknown = set(extras) - set(MASKS)
        if unknown:
            raise KeyError(f"not CEM record extras: {sorted(unknown)}")
        if self.fields:
            kept = {k: v.detach().clone() for k, v in extras.items() if v is not None}
            self._scored.append((goals, action.detach().clone(), loss.detach().clone(), kept))

    def planned(self, plan, goals):
        """Close the call: a call per goal planned (goals), from the batches kept since the last,
        which cover the goals in order once per iteration, and plan (all goals')."""
        step, proprio = self.where()
        if not self.fields:
            self._calls += [{"step": step, "goal": int(g)} for g in goals.cpu().numpy()]
            return
        scored, self._scored = self._scored, []
        g = torch.cat([s[0] for s in scored])
        iters = len(g) // len(goals)
        assert torch.equal(g, goals.repeat(iters)), "the batches do not cover the goals in order"
        width = self.horizon or max([s[1].shape[2] for s in scored] + [plan.shape[1]])
        action = torch.cat([_pad(s[1], width) for s in scored])
        loss = torch.cat([s[2] for s in scored])
        steps = torch.cat([torch.full((len(s[0]),), s[1].shape[2]) for s in scored])
        names = set(scored[0][3])
        if any(set(s[3]) != names for s in scored):
            raise ValueError("a call's batches pass different extras")

        def per_goal(x):  # (iters * goals, ...) -> (goals, iters, ...)
            return x.unflatten(0, (iters, len(goals))).transpose(0, 1)

        action, loss, steps = per_goal(action), per_goal(loss), per_goal(steps)
        idx = goals.cpu().numpy()
        agent = torch.as_tensor(np.asarray(proprio)[idx], dtype=torch.float64, device=plan.device)
        if agent.shape[-1] != 4:
            raise ValueError("recording CEM needs the agent's velocity in the proprio")
        start = agent[:, :2], agent[:, 2:]
        path = self._path(action, [x[:, None, None] for x in start])
        ends = slice(self.frameskip - 1, None, self.frameskip)  # each model step's last env step
        plan_ = _pad(plan[goals].detach(), width)
        arrays = {
            "cem_pos": path[..., ends, :].cpu().numpy().astype(np.float16),
            "cem_score": (-loss).cpu().numpy().astype(np.float32),
            "cem_plan": plan_.cpu().numpy().astype(np.float32),
            "cem_plan_path": self._path(plan_, start).cpu().numpy().astype(np.float32),
        }
        if (steps < width).any():  # an iteration scored fewer model steps than the width
            arrays["cem_horizon"] = steps.numpy().astype(np.int32)
        for k in names:
            arrays[MASKS[k]] = per_goal(torch.cat([s[3][k] for s in scored])).cpu().numpy()
        for j, goal in enumerate(idx):
            self._calls.append({"step": step, "goal": int(goal),
                                **{k: v[j] for k, v in arrays.items()}})

    def pop(self):
        """The calls since the last pop, one per goal planned (step, goal and, with fields, the
        cem_* fields but cem_objective, which the caller knows), and forget them."""
        calls, self._calls = self._calls, []
        return calls

    def _path(self, action, start):
        """The agent's position after each env step, (..., T * frameskip, 2) px float64, under
        normalized actions (..., T, frameskip * 2), from start's (position, velocity); NaN from
        the first NaN action on."""
        a = rearrange(action, "... t (f d) -> ... (t f) d", f=self.frameskip).double()
        env_a = a * self.std.to(a.device) + self.mean.to(a.device)
        return _agent_path(self.env, env_a, start=start, clip=self.clip)[1]


def _pad(action, width):
    """action (..., T, d) padded with NaN to (..., width, d) along T."""
    short = width - action.shape[-2]
    if short < 0:
        raise ValueError(f"a horizon of {action.shape[-2]} model steps past the width {width}")
    pad = action.new_full((*action.shape[:-2], short, action.shape[-1]), float("nan"))
    return torch.cat([action, pad], -2)


def stack(rows):
    """The rows as one table: each field stacked over the rows that hold it (cem_*: the planned
    rows). Where some recorded rows hold cem_horizon and others not (a call without a shorter
    iteration), those others get their full width, so cem_horizon[j] stays planned row j's."""
    if any("cem_source" in row for row in rows):
        rows = [{**row, "cem_source": np.zeros(row["cem_score"].shape, np.uint8)}
                if "cem_pos" in row and "cem_source" not in row else row for row in rows]
    if any("cem_horizon" in row for row in rows):
        full = lambda pos: np.full(pos.shape[0], pos.shape[2], np.int32)  # noqa: E731
        rows = [{**row, "cem_horizon": full(row["cem_pos"])}
                if "cem_pos" in row and "cem_horizon" not in row else row for row in rows]
    keys = dict.fromkeys(k for row in rows for k in row)
    return {k: np.stack([row[k] for row in rows if k in row]) for k in keys}


def save_trajectory(run_dir, rows):
    """Write training rows (dicts, a loop step each, in step order) to
    trajectory/steps<first>-<last>.npz. Returns the path."""
    path = Path(run_dir) / "trajectory" / f"steps{rows[0]['step']}-{rows[-1]['step']}.npz"
    _save(path, _table(rows, "trajectory"))
    return path


def save_heldout(path, rows=(), **fields):
    """Write a checkpoint's held-out rows (dicts, by stage, segment, then model step) and the file
    fields given, of HELDOUT's (latent_std, latent_erank; stage_<term> and segment_z_loss in a
    file converted from an old heldout.jsonl alone), to path (a run's heldout/step<k>.npz).
    Returns the path."""
    path = Path(path)
    unknown = set(fields) - set(HELDOUT)
    if unknown:
        raise KeyError(f"not held-out file fields: {sorted(unknown)}")
    _save(path, {**_table(rows, "heldout"),
                 **{k: np.asarray(v, HELDOUT[k]) for k, v in fields.items()}})
    return path


def heldout_means(table):
    """A held-out file's loss terms per stage, {term: {stage: mean}}, reduced as the old
    heldout.jsonl's loss/stage<s>: per segment, the mean over its rows with a window, then the
    mean over the stage's segments. A file converted without rows: its stage_<term> fields."""
    if "stage" not in table:
        return {t: dict(enumerate(table[f"stage_{t}"].tolist())) for t in HELDOUT_TERMS
                if f"stage_{t}" in table}
    means = {}
    for t in (t for t in HELDOUT_TERMS if t in table):
        means[t] = {}
        for s in np.unique(table["stage"]):
            ep, v = table["episode"][table["stage"] == s], table[t][table["stage"] == s]
            segments = [np.nanmean(v[ep == e], dtype=np.float64) for e in np.unique(ep)]
            means[t][int(s)] = float(np.mean(segments))
    return means


def save_success(path, success, rows=(), **fields):
    """Write an eval to path (success_path's, or the oracle's success/[<variant>/]stage<k>.npz):
    per goal success, the rows (dicts, by goal, then replan) and the file fields given, of
    SUCCESS's (an eval's: margin, gpu, t_eval_s, ckpt_step, ckpt_stage; final_state in a file
    converted from an old eval alone; the oracle's: ckpt_stage). Returns the path."""
    path, fields = Path(path), {"success": success, **fields}
    unknown = set(fields) - set(SUCCESS)
    if unknown:
        raise KeyError(f"not success file fields: {sorted(unknown)}")
    _save(path, {**_table(rows, "success"),
                 **{k: np.asarray(v, SUCCESS[k]) for k, v in fields.items()}})
    return path


def add_columns(path, **columns):
    """Rewrite an eval's success file with the columns given added (of the success columns', a
    value per row, absent from the file), every other field as it was, in one go. Returns the
    path."""
    path, table = Path(path), load(path)
    rows = len(table["episode"])
    for k, v in columns.items():
        if k not in COLUMNS["success"] or k in table or len(v) != rows:
            raise KeyError(f"{k}: not a success column, already in {path}, or not {rows} rows")
    _save(path, {**table, **{k: np.asarray(v, COLUMNS["success"][k]) for k, v in columns.items()}})
    return path


def save_config(path, config):
    """Write an eval's settings (a dict) to path as yaml, or check them against the file there:
    other settings raise ValueError, so one dir's results share one config."""
    path, config = Path(path), OmegaConf.create(config)
    if path.exists():
        if OmegaConf.load(path) != config:
            raise ValueError(f"{path} holds other settings than these")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, path)


def success_path(run_dir, step, variant=None):
    """success/step<step>.npz, or success/<variant>/step<step>.npz under an eval variant."""
    out = Path(run_dir) / "success"
    return (out if variant is None else out / variant) / f"step{step}.npz"


def load(path):
    """One table of rows, field -> stacked array: of an npz file, or of a training run dir's
    trajectory/ files, in step order."""
    path = Path(path)
    if path.is_file():
        with np.load(path) as f:
            return dict(f)
    files = sorted((path / "trajectory").glob("steps*.npz"),
                   key=lambda f: int(f.stem[len("steps"):].split("-")[0]))
    if not files:
        raise FileNotFoundError(f"{path}: no trajectory/steps*.npz")
    tables = [load(f) for f in files]
    keys = dict.fromkeys(k for t in tables for k in t)
    return {k: np.concatenate([t[k] for t in tables if k in t]) for k in keys}


def load_steps(path, name="step"):
    """The <name><k>.npz files of a dir (a run's heldout/, success/ or success/<variant>/; the
    oracle's success/ with name stage), in k order: {k: its table}. Other files, e.g. an old
    eval's step<k>.trajectory.npz, are left out."""
    pattern = re.compile(rf"{re.escape(name)}(\d+)\.npz")
    found = (pattern.fullmatch(f.name) for f in Path(path).iterdir()) if Path(path).is_dir() else ()
    steps = sorted(int(m[1]) for m in found if m)
    return {k: load(Path(path) / f"{name}{k}.npz") for k in steps}


def _table(rows, kind):
    """The rows stacked, each column of the kind's in its dtype; another column raises."""
    table = stack(rows)
    unknown = set(table) - set(COLUMNS[kind])
    if unknown:
        raise KeyError(f"not {kind} columns: {sorted(unknown)}")
    return {k: np.asarray(v, COLUMNS[kind][k]) for k, v in table.items()}


def _save(path, arrays):
    """Save the arrays to path in one go, without pickles: readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)
