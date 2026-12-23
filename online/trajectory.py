"""A run's logs: npz files of rows, a row per model step (the frameskip env steps one CEM call
plans), with the run's config enough to replay the env bit for bit from an episode's start.

A run dir holds, beside its yaml files (cem.yaml: the settings an exploration CEM ran with,
online_train.py's), online_train.log, done, wandb/ and checkpoints/:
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
- planned () bool: CEM planned at the row's start (not contact play, a warm-up, a random draw or,
  with policy.execute_steps above 1, a later model step of the plan). Training and eval;
- mapped () bool: the row is a probe row, one of the last probe.rows loop steps of every
  probe.every (online_train.py's probe; by default 901-1000, 1901-2000, ...), where a CEM policy
  logs cem_score_map and an exploration CEM also cem_score_map_true and the cem_*_long fields.
  Training, every policy;
- goal_latent_dist (frameskip + 1,) float32: per state, the planner's last objective (plan_cfg's
  alpha) between the checkpoint's encoding of the state's frame and of the goal's: the mean
  squared error over the visual latents + alpha x that over the proprio latents, of the float32
  encodings z_* round. The eval (online/success_eval.py's _latents; replay_goal_latent_dist
  back-fills an older eval's rows);
- z_visual (frameskip + 1, E) and z_proprio (frameskip + 1, P) float16 (E: the visual token's
  width, P: the proprio embedding's; the release's 384 and 10): per state, the world model's
  encoding of its frame (encode_obs, latent_columns), each frame alone, as CEM encodes its start
  and goal frames: transform_obs, eval mode, no grad. Training: by the model the row ran under
  (CEM planned it with), before the step's update (online_train.py); the eval: by the
  checkpoint, the encodings goal_latent_dist scores. Training and eval; older files lack them;
- z_goal_visual (E,) and z_goal_proprio (P,) float16: the checkpoint's encoding of the goal's
  frame, as goal_latent_dist encodes it. The eval; older files lack them;
- contacts (frameskip, N + 2, N + 2, 2) float32 px: per env step and pair of entities (the
  agent, the objects in env order, the walls), the mean location of the contact points pymunk
  reported for the pair in the step's physics substeps (PushTEnv's info); NaN where the pair did
  not touch; symmetric, its diagonal NaN. Training;
- kicks (frameskip, N, 2) float32: per env step, each object's kick, its direction (rad) and
  speed (px/s); (0, 0) for none. Training;
- put_backs (frameskip, N, 2) float32 px: per env step, the shift put_back gave each object;
  (0, 0) for none. Training;
- policy/prederror/log_z_loss () float32: prederror's head estimate of the log one-step
  prediction error of the row's transition; NaN where it made none. Training, prederror and
  novelty_prederror only;
- z_loss, z_visual_loss, z_proprio_loss, curvature_loss_used_for_training, loss () float32: the
  world model's loss terms (online/prediction_eval.py's wm_losses, in eval mode) on the window of
  num_hist + num_pred frames that ends at the row's end frame; NaN for the segment's first rows,
  which have none. The held-out file;
- cem_objective () str: the objective CEM planned on, policy/<policy> in training, eval/last or
  eval/all in the eval (the staged objective: last while the replan < the rollout's frames - 1);
- cem_pos (iters, samples, T, 2) float16 px: each candidate's agent position at the end of each
  model step (_agent_path, from the agent in states[0]);
- cem_score (iters, samples) float32: minus the loss CEM ranked;
- cem_plan (T, frameskip * 2) float32: the plan returned, normalized;
- cem_plan_path (T * frameskip, 2) float32 px: its agent position after each env step;
- cem_score_map (SCORE_MAP_CELLS, SCORE_MAP_CELLS) float16: on a probe row, per cell of a grid
  over the env's frame (window_size px; cell [i, j]: row i in y, column j in x, as cem_pos),
  minus the loss the policy's CEM gives one fixed plan from the row's start, with its objective
  there (CEMPlanner.record_score_map): the env action held for all T * frameskip env steps (T:
  the CEM's horizon) that ends the agent's unclipped path (_agent_path, from the agent in
  states[0]) at the cell's centre, projected as CEM's candidates there are (the cap, the arena
  clip); NaN where the projected plan's path ends outside the cell. Training;
- cem_score_map_true (SCORE_MAP_CELLS, SCORE_MAP_CELLS) float16: on a probe row of an
  exploration CEM (online/explorers/), per cell, the same plan as cem_score_map's run in a copy of
  the env from the row's start (online/env_copies.py: the agent and blocks' poses and
  velocities, not pymunk's contact cache), the frame rendered at each model step's end and
  encoded by the current world model as the policy's own frames are; then the policy's real
  score of those tokens (_ScorePolicy._real) summed over the T steps, as cem_score_map sums the
  imagined ones: prederror's, the actual log one-step error on the visual dims from the real
  window, as its head's target; disagree_ensemble's, the members' variance on the real windows;
  novelty_urlb's, the bonus of the real latents against the chunk's batch; the NGU arms', that
  bonus times NGU's factor of the actual error (novelty_prederror: the actual one-step error;
  novelty_disagree: the variance on the real window). NaN where cem_score_map is. Training;
- cem_score_first () float32: the executed first model step's term of the plan's predicted
  score, from a rollout of the returned plan, as CEM scores a sample. Training, exploration CEM;
- cem_score_first_true () float32: that step's real score, as cem_score_map_true's, on the
  frame after the chunk, under the models that scored the plan (before the chunk's update); NaN
  where the loop put an object back in the chunk. Training, exploration CEM but empowerment;
- cem_pos_long (iters, samples, LONG_HORIZON, 2) float16 px and cem_step_score_long (iters,
  samples, LONG_HORIZON) float16: on a probe row, each candidate extended to LONG_HORIZON model
  steps (_ScoreCEM._extend: the steps past T drawn from the CEM's own generator, projected as
  the candidates are; a candidate of LONG_HORIZON steps or more: its first LONG_HORIZON), its
  agent position at the end of each model step, as cem_pos's, and each step's score term. CEM
  ranks, refits and reports cem_score on the candidates' own T steps, so
  cem_step_score_long[..., :T].sum(-1) is cem_score up to the rollout's batch shape, and the plan
  is a plain CEM's. Training, exploration CEM but empowerment.
The other cem_* fields hold the planned rows alone, in order: cem_*[j] is row
flatnonzero(planned)[j]'s. cem_score_map holds the probe rows the policy acts on with CEM (an
explorer's after its contact warm-up), whether or not CEM planned there: the last probe rows, so
cem_score_map[j] is row m[len(m) - len(cem_score_map) + j]'s, m = flatnonzero(mapped): the probe
rows among the planned rows, and with policy.execute_steps above 1 those among the rows of each
plan's later model steps too. cem_score_map_true holds the same rows (a policy with a real
score: not empowerment's or goal's). The cem_*_long fields hold the probe rows CEM planned, in
order: cem_*_long[j] is row flatnonzero(mapped & planned)[j]'s. cem_score_first and
cem_score_first_true are the planned rows' alone: a row that executes a plan's later model step
carries none. A run recorded before #105 maps every row the policy acts on with CEM: the
table's last rows, so its cem_score_map[j] is row len(step) - len(cem_score_map) + j's (its
maps outnumber its probe rows when its CEM rows do, as in every sweep's run; counts alone cannot
tell a shorter run's format). Training records them unless record_trajectory is off; the eval
only with record_trajectory, and never cem_score_map, cem_score_first or the probe rows'
fields. A contact run's files have none.

File fields:
- held-out: latent_std and latent_erank (stages,) float32, per stage (online/prediction_eval.py's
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
Recording copies tensors off CEM's path, runs the env's success check and scores the score map's
plans as CEM scores its candidates: it draws from no RNG, steps no env and trains no model. A
probe row's true map steps copies of the env alone; its extended candidates draw from the CEM's
own generator.
"""

import os
import re
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf

from online.explorers.base import _agent_path

TRAJECTORY_STEPS_PER_FILE = 500  # loop steps per trajectory file, ~26 MB with CEM
SCORE_MAP_CELLS = 40  # cem_score_map's cells per side of the frame
LONG_HORIZON = 20  # model steps of a probe row's extended candidates (cem_*_long)
LOG_Z_LOSS = "policy/prederror/log_z_loss"
HELDOUT_TERMS = ("z_loss", "z_visual_loss", "z_proprio_loss",
                 "curvature_loss_used_for_training", "loss")
CEM = {"cem_objective": str, "cem_pos": np.float16, "cem_score": np.float32,
       "cem_plan": np.float32, "cem_plan_path": np.float32}
ROW = {"episode": np.int32, "step": np.int32, "stage": np.int32, "states": np.float32,
       "actions": np.float32}  # the columns of every file
EPISODE = {"goal": np.float32, "start": np.float32, "seed": np.int64, "reached": np.bool_,
           "planned": np.bool_, "z_visual": np.float16,
           "z_proprio": np.float16}  # the columns of training and the eval
COLUMNS = {  # each file's columns, by kind, and their dtypes
    "trajectory": {**ROW, **EPISODE, "pair": np.int32, "contacts": np.float32,
                   "kicks": np.float32, "put_backs": np.float32, LOG_Z_LOSS: np.float32, **CEM,
                   "cem_score_map": np.float16, "mapped": np.bool_,
                   "cem_score_map_true": np.float16, "cem_score_first": np.float32,
                   "cem_score_first_true": np.float32, "cem_pos_long": np.float16,
                   "cem_step_score_long": np.float16},
    "heldout": {**ROW, **{t: np.float32 for t in HELDOUT_TERMS}},
    "success": {**ROW, **EPISODE, "goal_latent_dist": np.float32, "z_goal_visual": np.float16,
                "z_goal_proprio": np.float16, **CEM},
}
HELDOUT = {"latent_std": np.float32, "latent_erank": np.float32, "segment_z_loss": np.float32,
           **{f"stage_{t}": np.float32 for t in HELDOUT_TERMS}}  # file fields
SUCCESS = {"success": np.bool_, "margin": np.float32, "final_state": np.float32, "gpu": str,
           "t_eval_s": np.float32, "ckpt_step": np.int32, "ckpt_stage": np.int32}  # file fields


class CEMRecorder:
    """Records a CEMPlanner's calls (cem.recorder) and score maps (cem.record_score_map). env
    gives the PD constants _agent_path reads and the frame's side (window_size); where() gives
    the call's step and every goal's proprio as the env runs from it, (goals, 4): the agent's
    position and velocity, as in its row's states[0]; clip: whether the env's actions are
    clipped into the arena (_agent_path); fields: whether to keep the cem_* fields, or only
    which goals each call planned; probe(step): whether the step is a probe row (None: none);
    copies: the env copies (online/env_copies.py) a probe row's true map runs its plans in, from
    env as it stands (the stream's)."""

    def __init__(self, env, preprocessor, frameskip, where, clip, fields=True, probe=None,
                 copies=None):
        self.env, self.frameskip, self.where, self.clip = env, frameskip, where, clip
        self.fields, self.probe, self.copies = fields, probe, copies
        self.preprocessor = preprocessor
        self.mean = torch.as_tensor(preprocessor.action_mean, dtype=torch.float64)
        self.std = torch.as_tensor(preprocessor.action_std, dtype=torch.float64)
        self._calls = {}  # (step, goal) -> its record
        self._scored, self._long = [], []

    def probing(self):
        """Whether where()'s step is a probe row whose fields are kept."""
        return self.fields and self.probe is not None and self.probe(self.where()[0])

    def record(self, goals, action, loss):
        """Keep a scored batch: goals (g,), their candidates (g, samples, T, action dim) and
        losses (g, samples)."""
        if self.fields:
            self._scored.append((goals, action.detach().clone(), loss.detach().clone()))

    def record_long(self, goals, action, scores):
        """Keep a scored batch's extension on a probe row: goals (g,), their candidates extended
        (g, samples, LONG_HORIZON, action dim) and each step's score (g, samples, LONG_HORIZON)."""
        self._long.append((goals, action.detach().clone(), scores.detach().clone()))

    def record_first(self, goals, first):
        """Keep each goal's (goals) cem_score_first, first (goals,), at where()'s step."""
        step, _ = self.where()
        for goal, value in zip(goals.cpu().numpy(), first.cpu().numpy()):
            self._record(step, goal, cem_score_first=np.float32(value))

    def planned(self, plan, goals):
        """Close the call: a call per goal planned (goals), from the batches kept since the last,
        which cover the goals in order once per iteration, and their extensions on a probe row,
        and plan (all goals')."""
        step, proprio = self.where()
        if not self.fields:
            for goal in goals.cpu().numpy():
                self._record(step, goal, planned=True)
            return
        g = torch.cat([s[0] for s in self._scored])
        iters = len(g) // len(goals)
        assert torch.equal(g, goals.repeat(iters)), "the batches do not cover the goals in order"
        action, loss = self._per_goal(self._scored, iters, len(goals))
        self._scored = []
        idx = goals.cpu().numpy()
        start = self._start(proprio, idx, plan.device)
        path = self._path(action, [x[:, None, None] for x in start])
        ends = slice(self.frameskip - 1, None, self.frameskip)  # each model step's last env step
        arrays = {
            "cem_pos": path[..., ends, :].cpu().numpy().astype(np.float16),
            "cem_score": (-loss).cpu().numpy().astype(np.float32),
            "cem_plan": plan[goals].detach().cpu().numpy().astype(np.float32),
            "cem_plan_path": self._path(plan[goals], start).cpu().numpy().astype(np.float32),
        }
        if self._long:  # a probe row's extended candidates
            action, scores = self._per_goal(self._long, iters, len(goals))
            self._long = []
            path = self._path(action, [x[:, None, None] for x in start])
            arrays["cem_pos_long"] = path[..., ends, :].cpu().numpy().astype(np.float16)
            arrays["cem_step_score_long"] = scores.cpu().numpy().astype(np.float16)
        for j, goal in enumerate(idx):
            self._record(step, goal, planned=True, **{k: v[j] for k, v in arrays.items()})

    def record_map(self, goals, horizon, project, score, real=None):
        """On a probe row (probing), keep each goal's (goals) cem_score_map at where()'s step: of
        plans of horizon model steps, mapped by project to the ones the env executes (None: as
        they are), scored by score (CEMPlanner._score); with real (the policy's
        _ScorePolicy._real), also cem_score_map_true. Elsewhere it scores nothing."""
        if not self.probing():  # the maps of probe rows alone
            return
        step, proprio = self.where()
        idx = goals.cpu().numpy()
        start = self._start(proprio, idx, goals.device)
        maps = {"cem_score_map": self._score_map(start, horizon, project, score)}
        if real is not None:
            maps["cem_score_map_true"] = self._score_map(start, horizon, project, real=real)
        maps = {k: v.cpu().numpy().astype(np.float16) for k, v in maps.items()}
        for j, goal in enumerate(idx):
            self._record(step, goal, **{k: v[j] for k, v in maps.items()})

    def pop(self):
        """The records since the last pop, one per step and goal CEM planned or mapped: step,
        goal, planned (CEM planned it) and, with fields, the cem_* fields but cem_objective,
        which the caller knows; and forget them."""
        calls, self._calls = list(self._calls.values()), {}
        return calls

    def _record(self, step, goal, **fields):
        """Add fields to goal's record at step, new ones not planned."""
        key = step, int(goal)
        self._calls.setdefault(key, {"step": step, "goal": int(goal), "planned": False})
        self._calls[key].update(fields)

    def _start(self, proprio, idx, device):
        """Goals idx's agent (position, velocity), (goals, 2) px each, of where()'s proprio."""
        agent = torch.as_tensor(np.asarray(proprio)[idx], dtype=torch.float64, device=device)
        if agent.shape[-1] != 4:
            raise ValueError("recording CEM needs the agent's velocity in the proprio")
        return agent[:, :2], agent[:, 2:]

    def _score_map(self, start, horizon, project, score=None, real=None):
        """cem_score_map of each goal, from start's (position, velocity), (goals, 2) each, for
        plans of horizon model steps: (goals, cells, cells); with real instead of score,
        cem_score_map_true's (_true_scores). Unclipped, the path's end is affine in the held
        action a, end(a) = end(0) + a * (end(1) - end(0)) per axis, so two paths solve a for each
        cell's centre."""
        n, side = SCORE_MAP_CELLS, self.env.window_size / SCORE_MAP_CELLS
        p0 = start[0]
        held = p0.new_zeros(len(p0), 2, horizon * self.frameskip, 2)
        held[:, 1] = 1  # the env actions 0 and 1, held
        _, path = _agent_path(self.env, held, start=[x[:, None] for x in start], clip=False)
        end0, gain = path[:, 0, -1], path[:, 1, -1] - path[:, 0, -1]  # (goals, 2)
        idx = torch.arange(n, dtype=p0.dtype, device=p0.device)
        cell = torch.stack(torch.meshgrid(idx, idx, indexing="xy"), -1).flatten(0, 1)  # (x, y)
        a = ((cell + 0.5) * side - end0[:, None]) / gain[:, None]  # (goals, cells², 2)
        a = (a - self.mean.to(a.device)) / self.std.to(a.device)  # normalized
        plans = a.float()[..., None, :].repeat(1, 1, horizon, self.frameskip)  # (..., T, f * 2)
        if project is not None:
            plans = project(plans)
        end = self._path(plans, [x[:, None] for x in start])[..., -1, :]
        inside = (torch.div(end, side, rounding_mode="floor") == cell).all(-1)
        values = score(plans) if real is None else self._true_scores(plans, inside, real)
        return torch.where(inside, values.double(), torch.nan).view(-1, n, n)

    def _true_scores(self, plans, inside, real):
        """The real score (real) of each plan (goals, cells², T, frameskip * 2), normalized,
        summed over its steps, where inside: the plan denormalized as the policy hands its
        actions to the loop and run in env copies from the env as it stands, its frames at each
        model step's end; 0 elsewhere. The stream's env, so one goal: (1, cells²)."""
        if len(plans) != 1:
            raise ValueError("the true score map runs the stream's env: one goal")
        cells = inside[0].nonzero()[:, 0]
        a = rearrange(plans[0, cells].cpu(), "c t (f d) -> c (t f) d", f=self.frameskip)
        env_actions = self.preprocessor.denormalize_actions(a).numpy().astype(np.float32)
        out = torch.zeros(inside.shape, dtype=torch.float64, device=plans.device)
        runs = self.copies.run(self.env, env_actions, self.frameskip, self.clip)
        for batch, frames, proprio in runs:  # the workers render the next while this scores
            out[0, cells[batch]] = real(plans[0, cells[batch]], frames, proprio).sum(-1).double()
        return out

    @staticmethod
    def _per_goal(batches, iters, goals):
        """The kept batches' tensors (each (g, ...), the goals in order once per iteration)
        per goal: (goals, iters, ...) each, past the batches' goals."""
        return [torch.cat([b[i] for b in batches]).unflatten(0, (iters, goals)).transpose(0, 1)
                for i in (1, 2)]

    def _path(self, action, start):
        """The agent's position after each env step, (..., T * frameskip, 2) px float64, under
        normalized actions (..., T, frameskip * 2), from start's (position, velocity)."""
        a = rearrange(action, "... t (f d) -> ... (t f) d", f=self.frameskip).double()
        env_a = a * self.std.to(a.device) + self.mean.to(a.device)
        return _agent_path(self.env, env_a, start=start, clip=self.clip)[1]


def probe_row(step, every, rows):
    """Whether loop step `step` (from 1) is a probe row: one of the last `rows` of each `every`."""
    return (step - 1) % every >= every - rows


def latent_columns(z, prefix="z"):
    """The columns of frames encoded alone (encode_obs's z: visual (n, 1, patches, E), proprio (n, 1,
    P)): <prefix>_visual (n, E) and <prefix>_proprio (n, P), float16. Store the patch mean
    for DINO diagnostics only."""
    visual = z["visual"].mean(dim=2)
    return {f"{prefix}_visual": rearrange(visual, "n 1 e -> n e").half().cpu().numpy(),
            f"{prefix}_proprio": rearrange(z["proprio"], "n 1 p -> n p").half().cpu().numpy()}


def stack(rows):
    """The rows as one table: each field stacked over the rows that hold it (cem_*: the planned
    rows; cem_score_map: the probe rows the policy acts on with CEM)."""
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


def save_config(path, config, defaults=None):
    """Write an eval's settings (a dict) to path as yaml, or check them against the file there:
    other settings raise ValueError, so one dir's results share one config. A key the file lacks
    (a setting added after it was written) reads as its value in defaults."""
    path, config = Path(path), OmegaConf.create(config)
    if path.exists():
        if OmegaConf.create({**(defaults or {}), **OmegaConf.load(path)}) != config:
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
