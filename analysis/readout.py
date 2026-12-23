"""Readouts of runs and evals from their logs: online/trajectory.py's npz files, read through its
load and load_steps. Five groups, a subcommand each.

1. figure: the environment suite's figure, `<out>.png`: a column per environment, a curve per
   policy against the step, in six rows:
   1. MPC success: the successes of each checkpoint's stage's eval goals (success/step<k>.npz);
   2. held-out visual prediction error (`z_visual_loss`, log) on the current stage's held-out
      segments: heldout/step<k>.npz's mean of the stage (online/trajectory.py's heldout_means:
      the mean over the segments of each one's mean over its rows; a file converted from an old
      heldout.jsonl, its stage_z_visual_loss), from the held-out file the runs' config names
      (`environment.heldout`);
   3. and 4. the agent's movement per env step, in pixels: per window, the mean and the std
      (ddof=0) of ‖Δ(x, y)‖, the distance the agent moves in an env step, from the rows' states
      (state[:2]; a row holds the state before its first action, then one per env step), never
      the commanded actions, which the env's PD control covers only in part;
   5. and 6. the agent's contact ratio with object 1 and with object 2 (the objects as the
      environment lists them, named in the panels' titles): per window, the fraction of its env
      steps in which the agent touches the object. An env step touches object k when the row's
      contacts[e, 0, k] is not NaN: pymunk reported a contact point between the agent and
      object k in one of the step's physics substeps. One object leaves row 6 blank.

   Rows 1-2 have a point per checkpoint. Rows 3-6 have a point per window of WINDOW (100) loop
   steps that the run has saved, at the window's last step (100, 200, ...); a window is the env
   steps of its loop steps (500). Each checkpoint counts on the stage current at its step, so a
   curve breaks at each world change (dashed, vertical). A window counts on the stage its last
   loop step plays in: the window that ends at a change played the old stage, while the
   checkpoint at the change scores the new one. The suite's changes (e.g. 2500, 5000, 7500 of
   10,000 steps) fall on window ends, so no window plays two stages. Each curve's last value is
   labelled at its end, in row 1 with its seed count n, e.g. 54 (n=3).

   The figure's title, top left, is Exploration runs; with the success row alone (a caller's
   METRICS), MPC success, then the evals' goal set if they name one (success/config.yaml's
   goal_set): MPC success, oracle-short goals. A column's title is its environment, less a
   trailing goal count " (k of n)". A panel's title is its row's (TITLES), a contact
   row's by its object's shape (Square contact).

   Several dirs of one <policy>:<env> are seeds of one curve: the line is their mean, in a band
   from their min to their max (light, in the curve's colour; none for one seed), at each point
   of every row. The seeds must share their steps, so give only finished runs.

   A dotted line per stage marks the released model on that stage, from every run's step 0 (the
   held-out file scores every stage) and from `released:<env>=<dir>`: a run dir of the released
   model, its config, its success files each on its stage and, if there, its step-0 held-out
   file. A dashed line per stage marks the oracle's success from `oracle:<env>=<dir>`, an
   oracle_eval_hanqi.py dir: its success/stage<s>.npz per stage (future_kicks=known; its
   config.yaml's world must be the environment's). A legend above each panel of rows 1 and 2
   gives these levels, a value per stage. An environment may have released and oracle dirs
   alone, before any policy runs. `pending:<env>=<note>` draws an empty column saying the note.
   A policy keeps its colour in every figure (ORDER), a solid line; a refinement,
   <parent>_<variant> (e.g. novelty_kth), takes its parent's, dashed. Curves draw lines
   alone, save a stage's lone point, which a small marker keeps visible, hollow for a
   refinement. Columns and curves follow the arguments' order; one legend below the panels names
   them all, as lines. Each panel also names its policy families in a compact legend: an entry
   per family drawn in it, its policies' parents' first word (prederror for prederror_plan20_do5,
   disagree for disagree_plan20_do5), a line in the family's base colour: its word's first
   ORDER slot's, of which a caller's variants may draw shades (the long-plan's). A policy drawn in
   another hue (a hybrid, e.g. prior-work's novelty_prederror in pink beside novelty's
   yellow) keeps an entry of its own: its parent, in its colour. The legend takes the columns
   and the spot, over steps 0 to the last, that fit the panel and cover the fewest of its marks
   (its curves' points and lines, bands, levels and texts), the fewest rows on a tie.

   --split <policy>,<policy>,... (repeatable) splits rows 3-6 into groups of policies: for k
   splits, each of those rows draws as k panels, 1/k of its height each, a split's policies
   alone in each, on the y-range of all; rows 1-2 keep every policy. Each policy drawn sits in
   exactly one split; a split may name a policy an environment lacks. A row's y-label, and
   the one-object note, span its panels. A split's panel title adds its group: the first
   split's standard arms, the others' variants (Movement mean, variants).

2. video: one run's or one eval's video (a policy in an environment), a frame per env step,
   --scale times the full size. The input is a run dir (its trajectory/) or an eval's success
   npz. Each video's frames sit on a fixed axis, so videos rendered apart play in sync:
   - a run plays its loop steps --steps <first>-<last> (default: all it has): frame (L, j) shows
     row L's states[j], the env before the step's j-th action. Runs given the same --steps align.
   - an eval plays its episodes (the goals) back to back, each in a fixed slot of the eval's
     replan limit: states 0..S, S = max_iter * frameskip (the eval's planner.max_iter: its
     plan_cfg's under its planner, from its variant's config.yaml, else conf/online/eval.yaml;
     20: 101 states), frame s showing state s. Past the goal's last row (reached, or stopped) it
     holds that row's end. So goal g starts at frame g * slot in every eval of that limit.
   A state is drawn in the env of its row's stage: the bodies placed without a physics step, so
   without contact points, and the env's fixed target hidden. The frame, top down (with --chart
   contact, the left column; the chart and the legend fill a column as tall on its right, the
   frame 2 SIZE x (HEADER + TITLE + SIZE)):
   - the header: the env (an eval's checkpoint step beside it), then the loop step and env step,
     or the goal and env step; with --goal, a green square at its top right in every frame of a
     goal the eval's success field counts, from the goal's first frame;
   - the title: <policy>, by its name now (arm_names.py), seed <s>; with --goal, <policy>
     (<reached> / <episodes>) over the episodes so far, the seed on the right. <path>=<title>
     puts the title for the policy;
   - the env: with --cem, the row's CEM candidates (its cem_* fields) drawn in ascending score
     rank over the frame, coloured by their percentile in the call: their paths through the
     model steps' ends, with the plan's marks (the executed model step thick, the rest thin, a
     ring at its end). A row CEM did not plan shows the agent's path over the next
     frameskip ** 2 env steps instead, drawn as a plan, labelled in a run that planned
     elsewhere. A table without cem_* (record_trajectory off, or a run converted without
     planned) has no CEM to draw: every row shows its executed path, and nothing says whether
     CEM planned it. Without --cem, the env alone;
   - with --goal, the goal in the env (orange outlines and agent ring), and a green border
     from the end of the episode's first row that reached it to the episode's end;
   - a red border for KICK_STEPS env steps after each kick (a run's kicks);
   - the chart, with a cursor at the frame: --chart contact (runs), per object, the share of env
     steps the agent touches it over the trailing --window loop steps, x over the run's
     configured steps (its config's steps), drawn from the run's start up to the frame's state
     alone, so parts rendered apart join into one video; --chart distance (evals),
     the distance to the goal over the goal's slot: the agent's and each object's (x, y), px, on
     one plot, and each object's angle, degrees, on another: the shortest arc, folded by the
     object's rotational symmetry (SYMMETRY: a square looks the same every 90 deg, so its arc
     folds to 0-45; a square grown on keeps its arc), a circle's raw and dashed, as the env does
     not score it; y from 0 to 45 with folded squares alone, else to 180; where the eval holds
     goal_latent_dist, the latent distance to the goal per state on a third, log y over whole
     decades;
   - a legend, stacked to the chart's width.
   The output is an MP4 (H.264, CRF 28 or --crf, yuv420p), FPS frames a second. --part <k>/<n>
   writes the k-th of n near-equal frame ranges alone, for parallel jobs; ffmpeg's concat demuxer
   joins the parts' MP4s.

3. pathstats: how each policy moves the agent and the objects, `<out .png>` ("Path
   statistics"): the policies given, in one environment, a curve per policy against the loop
   step, a point per window of PATH_WINDOW (1,000) loop steps (5,000 env steps) at the window's
   last step, from the trajectory's rows (states, contacts, put_backs). A panel per metric, a
   row per kind:
   1. per object, the agent's contact: the % of the window's env steps in which it touches the
      object (contacts[e, 0, k] not NaN, as the suite figure's contact rows); in a world with a
      teleport, the teleports: the env steps in which an object moves more than JUMP (200) px
      (the teleport's marker to its `to` is 448 px); per pair of objects, their touches: the env
      steps in which their contact starts (contacts[e, i, j] not NaN, NaN the env step before;
      the run's first env step has none before it);
   2. per object and the agent, its path, px: the sum of its centre's moves over the window's
      env steps, each less the shift put_back gave it in that step (put_backs; the agent has
      none), a teleport's env steps left out (the agent's too: a teleport moves it by the
      block's vector);
   3. per object and the agent, its coverage, cumulative: the % of the CELLS x CELLS (40 x 40)
      cells over the arena (the walls' inner faces, WALLS) that its centre has been in, at any
      state from the run's first to the window's last. A centre stays its body's half-width
      from the walls, so no curve reaches 100.
   Several dirs of a policy are its seeds: the curve is their mean, in a band of ±1 std (ddof=1;
   none for one seed). A policy keeps the suite figure's colour (ORDER; a refinement dashed),
   each panel names its families as the suite figure's do, and the legend below names each
   policy with its seeds' count, n. <out>.json, beside the png, holds the values drawn: per
   metric its title and y label; per policy, x, n, the seeds and runs, and per metric the mean,
   the std and each seed's values. The runs share their environment, run length and saved
   windows; their world has no curriculum.
4. results: one checkpoint's eval results per environment, from the evals' rows
   (`<policy>:<env>=<success npz>`; several of one policy are its seeds, pooled), to
   <out>/<env>/: an episode's end state is its last row's last state, where the eval stopped (at
   its success, else after its last replan); the success check (eval_state, by its symmetric
   rule) passes it iff, per object, the 4-D norm of the agent's and the object's (x, y) to the
   goal is < 20 px and the object's angle error, folded by its symmetry, < 20 deg; a circle's
   angle is free. The fold is the video's (_fold, _period): a square's shortest arc to 0-45 deg;
   a grown square's (square_growing's past stage 0) stays the arc. An object goes by its shape.
   1. failure_causes.png, "Failure causes": per policy, the share of its failed episodes that
      fail each test: each object's position >= 20 px, each counted angle >= 20 deg (folded, as
      the check takes it) and the agent's position >= 20 px, alone; they overlap, not stacked.
      The caption gives the failures of a 4-D norm alone (none of the tests, an object's 4-D norm
      >= 20 px).
   2. end_distance.png, "End-state errors": per policy, a dot per episode at its end state in a
      column per test, jittered: each object's and the agent's position error, px, log from
      0.1 px to the errors' top whole decade, on the left axis (an error below 0.1 px, e.g. 0 px
      for an object whose goal is its start, on the axis' floor, counted in the caption); each
      counted angle's error, folded, deg, on the right (its column shaded); green if the eval
      counts the episode a success, gray if not; solid, each column's mean over all its
      episodes, succeeded and failed; dashed, the tolerances, 20 px and 20 deg.
   3. end_latent.png, "End-state latent distance": a strip per policy, a dot per episode,
      jittered: its goal_latent_dist at its end state, log (the planner's objective between the
      state's and the goal's latents: visual MSE + proprio MSE); green and gray as in 2; solid,
      the strip's mean over all its episodes. Evals without goal_latent_dist are left out, a
      policy without any named in the caption.
   `pending:<env>=<note>` adds a note to the env's captions, e.g. the seeds still to come. An
   eval whose end states the check above does not pass exactly as the eval did is refused, as
   is one of a world with no angle the check counts (a lone circle).
5. scoremap: how well an explorer's world model predicts what it tracks, `<out .png>`: every
   arm given in one environment ("Score-map accuracy"), two panels, each 5 times as wide as
   tall, one above the other against the loop step, from each probe row's cem_score_map (pred:
   the score the model predicts for the held-action plan ending in each cell) and
   cem_score_map_true (true: the same plans run in env copies, scored on the real frames),
   paired by row as online/trajectory.py indexes them, before #105 or after:
   1. top, log y ("Score-map gap"): the mean, over the cells where both maps are finite, of
      |pred - true| / T, T the run's exploration CEM horizon (cem.yaml), the model steps each
      map sums its score over: a score per model step, in each family's own units;
   2. below, linear y ("Best-cell distance"), px: between the centres of pred's and true's best
      cells (each map's np.nanargmax, as the score-map videos' white square), a cell 512 / 40 =
      12.8 px.
   Per run, the mean over each probe window's rows (the probe.rows of every probe.every loop
   steps), at the window's last loop step; per arm, its seeds' mean in a band of ±1 std (ddof=1;
   none for one seed), on the log axis clipped below at the axis' floor (the decade under the
   lowest mean). An arm keeps one style in every scoremap figure (ARM_STYLES): its family's hue,
   the suite figure's colour of the family's policy (FAMILY_HUES), the family's standard arm in
   it and each variant in a lighter or darker shade, with a line and marker of its own. The
   legend below gives a column per family. <out>.json, beside the png, holds the values drawn:
   per arm, x, n, the seeds and runs, and per metric the mean, the std and each seed's window
   means.

usage (repo root, ts env):
  python analysis/readout.py figure <out> [<policy>:<env>=<run dir> ...]
      [released:<env>=<dir> ...] [oracle:<env>=<dir> ...] [pending:<env>=<note> ...]
      [--split <policy>,<policy>,... ...]
  python analysis/readout.py video <out .mp4> <run dir | success .npz>[=<title>]
      [--goal] [--cem] [--chart contact|distance] [--steps <first>-<last>]
      [--window <loop steps>] [--scale <x>] [--crf <n>] [--part <k>/<n>]
  python analysis/readout.py pathstats <out .png> <policy>=<run dir> ...
  python analysis/readout.py results <out dir> <policy>:<env>=<success npz> ...
      [pending:<env>=<note> ...]
  python analysis/readout.py scoremap <out .png> <arm>:<env>=<run dir> ...
"""

import argparse
import json
import re
import sys
import textwrap
from itertools import combinations
from pathlib import Path

import cv2
import gym
import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors, ticker  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.legend import Legend  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo root, for env and online
import env  # noqa: E402,F401  registers the gym ids
from analysis.arm_names import arm_name  # noqa: E402
from env.pusht import pusht_env  # noqa: E402
from online.environment import (AGENT_RADIUS, ENV_DIR, WALLS, block_polygons, stage,  # noqa
                                stage_world)
from online.trajectory import SCORE_MAP_CELLS, heldout_means, load, load_steps  # noqa: E402

ORDER = ["contact", "prederror", "disagree", "novelty", "goal",
         "empowerment", "random"]  # a policy's colour: CATEGORICAL at its index, in every figure
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
               "#e34948"]  # the dataviz reference palette's slots, in order
SURFACE, INK_HEX, MUTED_HEX, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
METRICS = {"success": "MPC success\n(successes of {n} eval goals)",
           "heldout": "held-out visual prediction error\n(z_visual_loss, log)",
           "movement_mean": "agent movement per env step, mean\n(pixels, ‖Δ(x, y)‖)",
           "movement_std": "agent movement per env step, std\n(pixels, ‖Δ(x, y)‖)",
           "contact1": "contact ratio, object 1\n(env steps touching it, per window)",
           "contact2": "contact ratio, object 2\n(env steps touching it, per window)"}
TITLES = {"success": "MPC success", "heldout": "Held-out prediction error",
          "movement_mean": "Movement mean", "movement_std": "Movement std",
          "contact1": "{} contact", "contact2": "{} contact"}  # a panel's, by its row
FORMATS = {"success": "{:.0f}", "heldout": "{:.3g}", "movement_mean": "{:.1f}",
           "movement_std": "{:.1f}", "contact1": "{:.2f}", "contact2": "{:.2f}"}
LEVELS = {"released": ("released model (step 0)", dict(color=MUTED_HEX, lw=0.75, ls=(0, (1, 2)))),
          "oracle": ("oracle: the eval's MPC with the simulator as the model",
                     dict(color=INK_HEX, lw=0.6, ls=(0, (5, 3))))}  # a level's label, style
WINDOW = 100  # loop steps per point of the movement and contact rows
SPLIT = ("movement_mean", "movement_std", "contact1", "contact2")  # the rows --split divides
FAMILY = dict(fontsize=6.5, handlelength=1.2, handletextpad=0.4, labelspacing=0.2,
              columnspacing=0.9, borderpad=0.3, borderaxespad=0, frameon=False,
              labelcolor=INK_HEX)  # a panel's family legend
SPOT = 4  # pt between a family legend's candidate spots
HUE = 10 / 360  # the most a family's shades stray from its base's hue (long-plan's: < 4 deg)
PATH_WINDOW = 1000  # loop steps per point of pathstats' curves
JUMP = 200  # px: an object moving farther in one env step was teleported (marker to `to`: 448)
CELLS = 40  # pathstats' coverage grid: cells per side of the arena (WALLS)
FAMILY_HUES = {"prederror": "prederror", "disagree": "disagree",
               "novelty": "novelty"}  # scoremap's families: the ORDER policy giving each its hue
ARM_STYLES = {  # scoremap's arms: family, shade (< 0 darker, > 0 lighter), line, marker
    "prederror": ("prederror", 0, "-", "o"),
    "prederror_no_action": ("prederror", -0.3, "-", "s"),
    "prederror_recent_mix": ("prederror", 0.25, "--", "^"),
    "prederror_no_action_recent_mix": ("prederror", -0.6, "--", "v"),
    "prederror_plan20_do5": ("prederror", 0.45, ":", "D"),
    "prederror_plan20_do20": ("prederror", -0.45, ":", "X"),
    "disagree": ("disagree", 0, "-", "o"),
    "disagree_wm_lr": ("disagree", 0, "--", "s"),
    "disagree_plan20_do5": ("disagree", 0.45, ":", "D"),
    "disagree_plan20_do20": ("disagree", -0.45, ":", "X"),
    "novelty": ("novelty", 0, "-", "P"),
    "novelty_prederror": ("novelty", 0.35, "-.", "d"),
    "novelty_disagree": ("novelty", -0.45, "-.", "*")}
MAP_METRICS = {  # scoremap's panels: title, y label
    "gap": ("Score-map gap",
            "score-map gap\nper model step, log\n(mean over cells of\n|pred − true| / T)"),
    "distance": ("Best-cell distance", "best-cell\ndistance, px\n(pred's best cell\nto true's)")}

FPS, CRF = 25, 28  # frames a second; the MP4's default quality (--crf)
SIZE = 320  # px, a panel's side and a chart's width
ARENA_PX = 512  # px; the env draws at this size, then resizes to its render_size
HEADER, TITLE = 40, 24  # px, the strips' heights: the header's two lines, the title
LEFT, RIGHT, TOP, BOTTOM, GAP = 34, 14, 20, 22, 26  # px, a chart's margins; GAP between plots
PW = SIZE - LEFT - RIGHT  # px, a plot's width
PH_DIST, PH_ANGLE, PH_LATENT = 80, 44, 60  # px, the distance, angle and latent plots' heights
INK, MUTED, HALO, ORANGE = (11, 11, 11), (82, 81, 78), (255, 255, 255), (235, 104, 52)
GREEN, RED, BORDER = (0, 160, 60), (220, 30, 30), 4  # the reached goal's, a kick's border; px
BADGE = 4, 20  # px, the success badge's margin from the frame's top right, its side
LINES = {"agent": "#2a78d6", 0: "#e34948", 1: "#6250d6"}  # the distance lines, by object
SYMMETRY = {"square": 90}  # deg, a shape's rotational symmetry period; others 360: the raw arc
RAMP = np.array([[253, 226, 207], [248, 172, 128], [244, 114, 48], [196, 74, 14],
                 [122, 40, 4]], np.float64)  # the candidates' one-hue ramp, light to dark (RGB)
LINE_OPACITY = 0.25  # a candidate path's opacity, a 1-px AA line
DASH = 5, 9  # px, a dashed chart line's dash and gap, before its 2-px width's round caps
KICK_STEPS = 25  # env steps a kick's border shows
NO_CALL = "no CEM call yet: executed path"

TOL = 20  # px and deg: the success check's position and angle tolerances (eval_state)
FLOOR = 0.1  # px, end_distance's position axis floor; smaller errors drawn on it
SUCCEEDED, FAILED = "#00a03c", MUTED_HEX  # an episode's dot, by the eval's success
ANGLES = {0: "#eda100", 1: "#1baf7a"}  # an angle test's bar, by object; a position's: LINES


def curves(run_dir):
    """A run's points per stage, {metric: {stage: ([step], [value])}}, and the released model's
    level per stage, {metric: {stage: value}}: every stage's held-out loss at step 0, and step
    0's success on stage 0's goals."""
    run_dir = Path(run_dir)
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    held, succ = load_steps(run_dir / "heldout"), load_steps(run_dir / "success")
    points = {metric: {} for metric in METRICS}
    for step, t in succ.items():
        _add(points["success"], int(t["ckpt_stage"]), step, int(t["success"].sum()))
    for step, t in held.items():
        s = stage(cfg.environment.curriculum, step, cfg.steps)
        _add(points["heldout"], s, step, heldout_means(t)["z_visual_loss"][s])
    for step, touch, move in _windows(run_dir):
        s = stage(cfg.environment.curriculum, step - 1, cfg.steps)  # loop step k plays at k - 1
        window = {"movement_mean": move.mean(), "movement_std": move.std()}  # std: ddof=0
        window |= dict(zip(("contact1", "contact2"), touch.mean(0).tolist()))
        for metric, value in window.items():
            _add(points[metric], s, step, value)
    assert 0 in held, f"{run_dir}: no heldout/step0.npz"
    return points, _levels({0: succ[0]} if 0 in succ else {}, held[0])


def released(path):
    """A released model's dir: its level per stage, {metric: {stage: value}}, from its success
    files (each on its stage) and its step-0 held-out file, if it has one."""
    return _levels(load_steps(Path(path) / "success"), load_steps(Path(path) / "heldout").get(0))


def oracle(path, env_name):
    """oracle_eval_hanqi.py's results for environment env_name: per stage, its
    success/stage<s>.npz's success (a variant's, under success/<variant>/, left out)."""
    path = Path(path)
    worlds = OmegaConf.to_container(OmegaConf.load(path / "config.yaml").world)
    env_cfg = OmegaConf.load(ENV_DIR / f"{env_name}.yaml")
    assert all(w == stage_world(env_cfg, s) for s, w in worlds.items()), (
        f"{path}: not {env_name}'s oracle")
    return {int(t["ckpt_stage"]): t["success"].tolist()
            for t in load_steps(path / "success", "stage").values()}


def _add(points, s, step, value):
    steps, values = points.setdefault(s, ([], []))
    steps.append(step)
    values.append(value)


def _levels(success, held):
    """The levels per stage of success files ({step: table}) and a step-0 held-out file."""
    return {"success": {int(t["ckpt_stage"]): int(t["success"].sum()) for t in success.values()},
            "heldout": {} if held is None else heldout_means(held)["z_visual_loss"]}


def _windows(run_dir):
    """Per window of WINDOW loop steps that the run has saved, (step, touch, move) over its env
    steps, step its last loop step: whether the agent touches each object, (env steps,
    objects), and the distance it moves, px, (env steps,)."""
    try:
        t = load(run_dir)
    except FileNotFoundError:  # no trajectory file saved yet
        return []
    fs = t["actions"].shape[1]
    touch = ~np.isnan(t["contacts"][:, :, 0, 1:-1, 0]).reshape(len(t["step"]) * fs, -1)
    move = np.linalg.norm(np.diff(t["states"][..., :2], axis=1), axis=-1).ravel()
    last = int(t["step"][-1])
    assert t["step"].tolist() == list(range(1, last + 1)), run_dir
    ends = range(0, last + 1, WINDOW)  # the windows' bounds, loop steps
    return [(k, touch[prev * fs:k * fs], move[prev * fs:k * fs])
            for prev, k in zip(ends, ends[1:])]


def _style(ax, steps):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED_HEX, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_xlim(-steps / 40, steps * 6 / 5)  # room right of the last point for its label
    ax.xaxis.set_major_locator(ticker.MultipleLocator(steps / 4))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _panel(ax, metric, runs, levels, cfg, group=None):
    """One environment's panel of one row: its policies' curves, (policy, _seeds' curve, seeds),
    those in group alone if given (a --split), on the y-range of all, and the levels per stage
    ({"released"|"oracle": {stage: value}}), their values in a legend above it. Returns each
    drawn curve's end, (step, value, label, colour), and the families drawn, {(label, colour):
    None} (_family), in drawing order."""
    steps = cfg.steps
    changes = [(c.at * steps, c.change) for c in cfg.environment.curriculum]
    bounds = [0] + [at for at, _ in changes] + [steps]
    ends, families = [], {}
    for policy, points, n in runs:
        if group is not None and policy not in group:  # skip another split's policy
            continue
        color, child = CATEGORICAL[ORDER.index(_parent(policy))], policy not in ORDER
        segments = sorted(points[metric].items())
        for i, (s, (x, y, lo, hi)) in enumerate(segments):  # a line per stage
            ax.plot(x, y, color=color, lw=1, ls="--" if child else "-", ms=4, mew=1.2,
                    marker="o" if len(x) == 1 else "None",  # lines alone, a lone point marked
                    mfc=SURFACE if child else color, mec=color if child else SURFACE,
                    label=policy if i == 0 else None)
            if n > 1:  # shade the seeds' min to max
                ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0, zorder=1)
        if segments:
            families[_family(policy, color)] = None
            x, y = segments[-1][1][0][-1], segments[-1][1][1][-1]
            text = FORMATS[metric].format(y) + (f" (n={n})" if metric == "success" else "")
            ends.append((x, y, text, color))
    handles = []
    for kind, values in levels.items():
        label, style = LEVELS[kind]
        for s, y in sorted(values.items()):
            ax.hlines(y, bounds[s], bounds[s + 1], **style, zorder=1,
                      label=label if s == min(values) else None)
        if values:  # its value per stage, in stage order
            text = " · ".join(FORMATS[metric].format(values[s]) if s in values else "-"
                              for s in range(len(bounds) - 1))
            handles.append(plt.Line2D([], [], **style, label=f"{kind} {text}"))
    if handles:
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1), ncol=len(handles),
                  frameon=False, fontsize=7, labelcolor=INK_HEX, borderaxespad=0.2,
                  handlelength=2.4)
    for at, change in changes:
        ax.axvline(at, color=AXIS, lw=1, ls="--", zorder=0)
        ax.annotate(change, (at, 1), xycoords=("data", "axes fraction"), xytext=(3, -10),
                    textcoords="offset points", fontsize=7, color=MUTED_HEX)
    _style(ax, steps)
    if metric == "success" or metric.startswith("movement"):  # from 0, room for change labels
        ys = [v for _, points, _ in runs for *_, hi in points[metric].values() for v in hi]
        ax.set_ylim(0, 1.15 * max(ys + [v for d in levels.values() for v in d.values()] + [1]))
    elif metric == "heldout":
        ax.margins(y=0.15)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 1.5, 2, 3, 4, 5, 6, 8)))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.3g}"))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    else:  # a fraction of env steps
        ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_locator(ticker.MultipleLocator(0.25))
    return ends, families


def _parent(policy):
    """The policy's ORDER entry: itself, or a refinement's (<parent>_<variant>) parent, the name
    before its first "_"."""
    return policy if policy in ORDER else policy.split("_", 1)[0]


def _family(policy, color):
    """A policy's entry in its panel's family legend, (label, colour): its parent's first word in
    that word's base colour (its first ORDER slot's), or, drawn in color of another hue (HUE), its
    parent in color."""
    word = _parent(policy).split("_")[0]
    base = next(c for p, c in zip(ORDER, CATEGORICAL) if p.split("_")[0] == word)
    hue, base_hue = (colors.rgb_to_hsv(colors.to_rgb(c))[0] for c in (color, base))
    if abs((hue - base_hue + 0.5) % 1 - 0.5) <= HUE:  # a shade of the base
        return word, base
    return _parent(policy), color


def _seeds(seeds):
    """A policy's curve from its seeds' points (curves' first output), which share their steps:
    {metric: {stage: (steps, mean, min, max)}}."""
    band = {}
    for metric, stages in seeds[0].items():
        assert all(p[metric].keys() == stages.keys() for p in seeds), "seeds with other stages"
        band[metric] = {}
        for s, (x, _) in stages.items():
            assert all(p[metric][s][0] == x for p in seeds), f"seeds with other steps: {metric}"
            y = np.array([p[metric][s][1] for p in seeds])  # (seeds, steps)
            band[metric][s] = (x, y.mean(0), y.min(0), y.max(0))
    return band


def _label_ends(ax, ends):
    """Label each curve's end (step, value, text, colour) with its text: the labels 8 pt apart,
    nudged up from their points, and the stack moved down if its top label would leave the
    panel."""
    dpi = ax.figure.dpi
    ends = sorted((ax.transData.transform((x, y))[1], x, y, text, color)
                  for x, y, text, color in ends)
    at = []  # each label's height, px
    for py, *_ in ends:
        at.append(max(py, at[-1] + 8 * dpi / 72) if at else py)
    top = ax.transAxes.transform((0, 1))[1] - 4 * dpi / 72  # half a label below the panel's top
    drop = max(0, at[-1] - top) if at else 0
    for (py, x, y, text, color), label in zip(ends, at):
        ax.annotate(text, (x, y), xytext=(5, (label - drop - py) * 72 / dpi),
                    textcoords="offset points", va="center", fontsize=7, color=color,
                    in_layout=False)


def _family_legend(ax, families, steps):
    """A compact legend of the panel's families ({(label, colour): None}, _family): a line of
    each colour beside its label; in the columns and at the spot over steps 0 to steps that fit
    the panel and cover the fewest of its marks, the fewest rows on a tie (a legend that fits
    nowhere: the least covering). Lay the figure out first: it places the legend in pixels."""
    if not families:
        return
    handles = [plt.Line2D([], [], color=c, lw=1.5) for _, c in families]
    labels = [label for label, _ in families]
    renderer = ax.figure.canvas.get_renderer()
    lines = [a.get_transform().transform_path(a.get_path()) for a in ax.lines]
    shapes = [(c.get_transform().transform_path(p), isinstance(c, PolyCollection))
              for c in ax.collections for p in c.get_paths()]  # the bands (filled), the levels
    texts = [t.get_window_extent(renderer) for t in ax.texts]  # the end labels, the changes
    (x0, _), (x1, _) = ax.transData.transform([(0, 0), (steps, 0)])
    area = Bbox.from_extents(x0, ax.bbox.y0, x1, ax.bbox.y1).padded(-2 * ax.figure.dpi / 72)
    gap, best = SPOT * ax.figure.dpi / 72, None
    for ncol in range(1, len(labels) + 1):  # fewer columns first: balanced rows on a tie
        legend = Legend(ax, handles, labels, ncol=ncol, loc="upper left", **FAMILY)
        w, h = legend.get_window_extent(renderer).size
        if ncol > 1 and w > area.width:  # stop past the steps' width
            break
        fits = w <= area.width and h <= area.height
        ys = np.linspace(area.y1 - h, area.y0, int(max(area.height - h, 0) // gap) + 1)
        xs = np.linspace(area.x0, area.x1 - w, int(max(area.width - w, 0) // gap) + 1)
        for y in ys:  # top first, then left first
            for x in xs:
                box = Bbox.from_bounds(x, y, w, h)
                covered = (sum(box.count_contains(p.vertices) + p.intersects_bbox(box, False)
                               for p in lines)
                           + sum(p.intersects_bbox(box, filled) for p, filled in shapes)
                           + sum(box.overlaps(t) for t in texts))
                key = not fits, covered, -(-len(labels) // ncol)  # then the marks, the rows
                if best is None or key < best[0]:
                    best = key, legend, ax.transAxes.inverted().transform((x, y + h))
    _, legend, corner = best
    legend.set_bbox_to_anchor(corner, ax.transAxes)
    legend.set_in_layout(False)
    ax.add_artist(legend)


def _objects(cfg, k):
    """Object k's shapes over the stages, in order, e.g. "circle → triangle"."""
    n_stages = len(cfg.environment.curriculum) + 1
    shapes = [stage_world(cfg.environment, s)["objects"][k]["shape"] for s in range(n_stages)]
    return " → ".join(dict.fromkeys(shapes))


def _figure_args(argv):
    p = argparse.ArgumentParser(prog="readout.py figure <out>",
                                description="The environment suite's figure; see the docstring.")
    p.add_argument("args", nargs="*", metavar="<kind>:<env>=<value>",
                   help="a policy's run dir, or released, oracle or pending")
    p.add_argument("--split", action="append", type=lambda s: s.split(","),
                   metavar="<policy>,<policy>,...",
                   help="rows 3-6 draw a panel of these policies alone; one --split per group")
    return p.parse_intermixed_args(argv)


def figure(out, args):
    """The suite figure of the arguments (<kind>:<env>=<value> and --split, see the docstring)
    to <out>.png."""
    a = _figure_args(args)
    envs, ns, goals, splits = {}, set(), set(), a.split
    for arg in a.args:
        key, _, value = arg.partition("=")
        kind, _, name = key.partition(":")
        entry = envs.setdefault(name, {"runs": {}, "levels": {"success": {}, "heldout": {}},
                                       "oracle": {}, "cfg": None, "note": None})
        if kind == "pending":
            entry["note"] = value
            continue
        if kind == "oracle":
            successes = oracle(value, name)
            entry["oracle"] |= {s: sum(v) for s, v in successes.items()}
            ns |= {len(v) for v in successes.values()}
            continue
        assert kind == "released" or _parent(kind) in ORDER, f"{kind}: add it to ORDER"
        if kind == "released":
            levels = released(value)
        else:
            points, levels = curves(value)
            entry["runs"].setdefault(kind, []).append(points)  # group a policy's seeds
        for metric, level in levels.items():
            entry["levels"][metric] |= level
        cfg = OmegaConf.load(Path(value) / ".hydra" / "config.yaml")
        entry["cfg"] = entry["cfg"] or cfg
        assert cfg.environment.get("heldout") == entry["cfg"].environment.get("heldout"), (
            f"{value}: another held-out file than {name}'s first dir")
        ns |= {len(t["success"]) for t in load_steps(Path(value) / "success").values()}
        if (Path(value) / "success" / "config.yaml").is_file():  # read the evals' goal set
            goals.add(OmegaConf.load(Path(value) / "success" / "config.yaml").get("goal_set"))
    assert len(ns) == 1, f"the success files and oracles score different numbers of goals: {ns}"
    (n,) = ns
    for policy in {p for entry in envs.values() for p in entry["runs"]} if splits else ():
        k = sum(policy in group for group in splits)
        assert k == 1, f"{policy}: in {k} --split groups; each policy drawn goes in one"
    rows = [(m, group) for m in METRICS for group in (splits if splits and m in SPLIT else [None])]
    heights = [1 if m in SPLIT else len(splits) for m, _ in rows] if splits else None
    fig, axes = plt.subplots(len(rows), len(envs), figsize=(4.6 * len(envs), 3 * len(METRICS)),
                             squeeze=False, layout="constrained",
                             gridspec_kw={"height_ratios": heights})
    fig.set_facecolor(SURFACE)
    ylabels, ends, spans = {}, [], []  # a row's panels in its first column; curve ends; texts
    heading = "Exploration runs" if len(METRICS) > 1 else ", ".join(  # name a success row's goals
        [TITLES["success"]] + [f"{g.replace('_', '-')} goals" for g in sorted(goals - {None})])
    fig.suptitle(heading, x=0, ha="left", color=INK_HEX, fontsize=12)
    for col, (name, entry) in zip(axes.T, envs.items()):
        column = re.sub(r" \(\d+ of \d+\)$", "", name)  # drop a trailing goal count
        col[0].set_title(name if entry["note"] is None else column, color=INK_HEX, fontsize=10,
                         loc="left", pad=16)  # keep the full name while _panel wrappers read it
        if entry["note"] is not None:  # nothing to draw yet
            for ax in col:
                ax.set_axis_off()
            col[0].text(0.5, 0.5, entry["note"], transform=col[0].transAxes, ha="center",
                        va="center", fontsize=9, color=MUTED_HEX)
            continue
        cfg, bottom = entry["cfg"], None
        assert cfg is not None, f"{name}: no run or released dir to draw on"
        n_objects = len(cfg.environment.setup.objects)
        runs = [(p, _seeds(seeds), len(seeds)) for p, seeds in entry["runs"].items()]
        panels = {m: [a for a, r in zip(col, rows) if r[0] == m] for m in METRICS}  # group by row
        for ax, (metric, group) in zip(col, rows):
            first = ax is panels[metric][0]  # mark a row's first panel: its title, its note
            if metric == "contact2" and n_objects < 2:
                ax.set_axis_off()
                if first:
                    note = ax.text(0.5, 0.5, "one object: no object 2", transform=ax.transAxes,
                                   ha="center", va="center", fontsize=9, color=MUTED_HEX)
                    spans.append((note, panels[metric]))
                continue
            levels = {"released": entry["levels"][metric]} if metric in entry["levels"] else {}
            if metric == "success":
                levels["oracle"] = entry["oracle"]
            ends.append((ax, cfg.steps, *_panel(ax, metric, runs, levels, cfg, group)))
            text = TITLES[metric]
            if metric.startswith("contact"):  # name the object by its shape, capitalized
                shape = _objects(cfg, int(metric[-1]) - 1)
                text = text.format(shape[:1].upper() + shape[1:])
            if group is not None:  # add a split's group
                text += ", standard arms" if group == splits[0] else ", variants"
            head = ax.set_title(text, color=INK_HEX, fontsize=9, loc="left",
                                pad=16 if ax.get_legend() else 4)  # clear the levels' legend
            if ax is col[0]:  # put the column's title above its top panel's
                ax.annotate(column, (0, 1), xycoords=head, xytext=(0, 4),
                            textcoords="offset points", color=INK_HEX, fontsize=10)
            ylabels.setdefault(metric, panels[metric])
            bottom = ax
        bottom.set_xlabel("step", color=MUTED_HEX, fontsize=9)
    for metric, axs in ylabels.items():
        axs[0].set_ylabel(METRICS[metric].format(n=n), color=INK_HEX, fontsize=9)
        spans.append((axs[0].yaxis.label, axs))
    legend = {}  # one shared legend below the panels, each label once
    for ax in axes.flat:
        legend |= dict(zip(*ax.get_legend_handles_labels()[::-1]))
    shared = fig.legend(legend.values(), legend.keys(), loc="upper center",
                        bbox_to_anchor=(0.5, 0), ncol=len(legend), frameon=False, fontsize=8,
                        labelcolor=INK_HEX)
    for line in shared.get_lines():  # lines alone, a lone point's marker left out
        line.set_marker("None")
    fig.draw_without_rendering()  # lay the panels out, then place the end labels, legends
    if splits:  # keep this layout: the texts moved below would push the panels apart
        fig.set_constrained_layout(False)
    for ax, steps, curve_ends, families in ends:
        _label_ends(ax, curve_ends)
        _family_legend(ax, families, steps)
    for text, axs in spans:
        if len(axs) > 1:  # centre a split row's y-label and note on its panels
            top, low = axs[0].get_position(), axs[-1].get_position()
            text.set_y(((top.y1 + low.y0) / 2 - top.y0) / top.height)
    fig.savefig(f"{out}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.png")


def _path_stats(run_dir):
    """A run's path statistics (pathstats) per window of PATH_WINDOW loop steps it has saved in
    full: the windows' last loop steps (windows,), and {metric: (windows,)}, keyed as
    _path_panels keys them."""
    run_dir = Path(run_dir)
    setup = OmegaConf.load(run_dir / ".hydra" / "config.yaml").environment.setup
    t = load(run_dir)
    n, fs = len(setup.objects), t["actions"].shape[1]
    assert t["step"].tolist() == list(range(1, len(t["step"]) + 1)), run_dir
    w = len(t["step"]) // PATH_WINDOW  # the windows saved in full
    assert w, f"{run_dir}: no whole window of {PATH_WINDOW} loop steps saved"
    rows = w * PATH_WINDOW
    st = t["states"][:rows].astype(np.float64)  # (rows, fs + 1, D): agent xy, x, y, angle a block
    assert np.array_equal(st[:-1, -1], st[1:, 0]), f"{run_dir}: rows that do not join up"
    xy = np.stack([st[..., :2], *(st[..., 3 * k - 1 : 3 * k + 1] for k in range(1, n + 1))], 2)
    shift = np.concatenate([np.zeros((rows, fs, 1, 2)), t["put_backs"][:rows]], 2)  # agent: none
    move = np.linalg.norm(np.diff(xy, axis=1) - shift, axis=-1).reshape(rows * fs, n + 1)
    jumped = (move[:, 1:] > JUMP).any(1) & ("teleport" in setup)  # a teleport's env steps
    touch = ~np.isnan(t["contacts"][:rows, ..., 0]).reshape(rows * fs, n + 2, n + 2)
    onset = touch & ~np.concatenate([np.zeros_like(touch[:1]), touch[:-1]])  # a contact's start
    at = np.concatenate([xy[:1, 0], xy[:, 1:].reshape(rows * fs, n + 1, 2)])  # (states, n + 1, 2)
    cell = np.clip((at - WALLS[0]) // ((WALLS[1] - WALLS[0]) / CELLS), 0, CELLS - 1).astype(int)
    ends = fs * PATH_WINDOW * np.arange(1, w + 1)  # each window's last state
    stats = {f"contact{k}": 100 * touch[:, 0, k].reshape(w, -1).mean(1) for k in range(1, n + 1)}
    if "teleport" in setup:
        stats["teleports"] = jumped.reshape(w, -1).sum(1)
    for i, j in combinations(range(1, n + 1), 2):
        stats[f"touches{i}-{j}"] = onset[:, i, j].reshape(w, -1).sum(1)
    for e in range(n + 1):  # the agent, then each object
        stats[f"path{e}"] = np.where(jumped, 0, move[:, e]).reshape(w, -1).sum(1)
        first = np.unique(cell[:, e, 1] * CELLS + cell[:, e, 0], return_index=True)[1]
        stats[f"coverage{e}"] = 100 * (first[:, None] <= ends).sum(0) / CELLS**2  # cumulative
    return PATH_WINDOW * np.arange(1, w + 1), stats


def _path_panels(setup):
    """pathstats' panels of a world's setup, a row per kind, each [(metric, title, y label)]: the
    contacts, then the teleports and touches; the paths; the coverages (entity 0 the agent, k
    object k; each object, then the agent)."""
    names = ["agent", *(o.shape for o in setup.objects)]
    names = [name[:1].upper() + name[1:] for name in names]
    per, entities = f"per {PATH_WINDOW:,} steps", [*range(1, len(names)), 0]
    first = [(f"contact{k}", f"{names[k]} contact", "% of env steps") for k in entities[:-1]]
    if "teleport" in setup:
        first.append(("teleports", "Teleports", f"teleports {per}"))
    first += [(f"touches{i}-{j}", f"{names[i]}-{names[j].lower()} touches",
               f"contact starts {per}") for i, j in combinations(entities[:-1], 2)]
    return [first, [(f"path{e}", f"{names[e]} path", f"px {per}") for e in entities],
            [(f"coverage{e}", f"{names[e]} coverage", f"% of {CELLS} × {CELLS} cells, cumulative")
             for e in entities]]


def pathstats(out, args):
    """The path statistics figure of the arguments (<policy>=<run dir>, a policy's dirs its
    seeds; one environment) to out (.png), its values to out's .json."""
    runs, worlds = {}, {}
    for arg in args:
        policy, _, path = arg.partition("=")
        cfg = OmegaConf.load(Path(path) / ".hydra" / "config.yaml")
        assert _parent(policy) in ORDER, f"{policy}: add it to ORDER"
        assert int(cfg.seed) not in runs.get(policy, {}), f"{policy}: two runs of seed {cfg.seed}"
        runs.setdefault(policy, {})[int(cfg.seed)] = path
        env = cfg.environment
        worlds.setdefault((env.name, int(cfg.steps), OmegaConf.to_yaml(env.setup),
                           OmegaConf.to_yaml(env.curriculum)), cfg)  # key the run's world
    assert len(worlds) == 1, f"one world, one run length: {[w[:2] for w in worlds]}"
    (cfg,) = worlds.values()
    assert not cfg.environment.curriculum, "pathstats: a world without curriculum changes"
    panels = [p for row in _path_panels(cfg.environment.setup) for p in row]
    values = {"env": cfg.environment.name, "steps": int(cfg.steps), "window": PATH_WINDOW,
              "metrics": {m: {"title": title, "ylabel": label} for m, title, label in panels},
              "policies": {}}
    x = None  # the first run's windows, every run's
    for policy, seeds in runs.items():
        stats = [_path_stats(seeds[s]) for s in sorted(seeds)]
        x, n = stats[0][0] if x is None else x, len(seeds)
        assert all(np.array_equal(s[0], x) for s in stats), f"{policy}: runs with other windows"
        drawn = {"x": x.tolist(), "n": n, "seeds": sorted(seeds),
                 "runs": [str(seeds[s]) for s in sorted(seeds)]}
        for metric, _, _ in panels:
            y = np.array([s[1][metric] for s in stats], np.float64)  # (seeds, windows)
            drawn[metric] = {"mean": y.mean(0).tolist(),
                             "std": y.std(0, ddof=1).tolist() if n > 1 else None,
                             "per_seed": y.tolist()}
        values["policies"][policy] = drawn
    fig = _pathstats_figure(values, cfg)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    Path(out).with_suffix(".json").write_text(json.dumps(values, indent=1))
    print(f"wrote {out} and its .json")


def _pathstats_figure(values, cfg):
    """pathstats' figure of its values: a panel per metric in _path_panels' rows, a curve per
    policy in its colour (ORDER; a refinement dashed) in a band of ±1 std, each panel's family
    legend (_family_legend), and a legend below naming each policy with its n."""
    rows, steps = _path_panels(cfg.environment.setup), int(cfg.steps)
    cols = max(len(row) for row in rows)
    fig, axes = plt.subplots(len(rows), cols, figsize=(4.6 * cols, 3 * len(rows)), squeeze=False,
                             layout="constrained")
    fig.set_facecolor(SURFACE)
    fig.suptitle("Path statistics", x=0, ha="left", color=INK_HEX, fontsize=12)
    drawn = []  # each panel and the families drawn in it
    for row, axs in zip(rows, axes):
        for ax in axs[len(row):]:  # blank a row's spare panels
            ax.set_axis_off()
        for ax, (metric, title, label) in zip(axs, row):
            families, top = {}, 1.0
            for policy, v in values["policies"].items():
                colour, child = CATEGORICAL[ORDER.index(_parent(policy))], policy not in ORDER
                x, mean = v["x"], np.array(v[metric]["mean"])
                ax.plot(x, mean, color=colour, lw=1, ls="--" if child else "-", ms=4,
                        marker="o" if len(x) == 1 else "None", label=policy)  # a lone point
                hi = mean
                if v[metric]["std"] is not None:  # shade ±1 std of the seeds
                    hi = mean + v[metric]["std"]
                    ax.fill_between(x, mean - v[metric]["std"], hi, color=colour, alpha=0.15,
                                    lw=0, zorder=1)
                families[_family(policy, colour)] = None
                top = max(top, hi.max())
            _style(ax, steps)
            ax.set_xlim(-steps / 40, steps * 41 / 40)
            ax.set_ylim(0, 1.15 * top)
            ax.set_title(title, color=INK_HEX, fontsize=9, loc="left")
            ax.set_ylabel(label, color=INK_HEX, fontsize=9)
            drawn.append((ax, families))
    for ax in axes[-1]:
        ax.set_xlabel("loop step", color=MUTED_HEX, fontsize=9)
    handles, policies = axes[0, 0].get_legend_handles_labels()
    labels = [f"{p} (n={values['policies'][p]['n']})" for p in policies]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=cols,
               frameon=False, fontsize=8, labelcolor=INK_HEX)
    fig.draw_without_rendering()  # lay the panels out, then place the family legends
    for ax, families in drawn:
        _family_legend(ax, families, steps)
    return fig


def _rgb(hex_):
    return tuple(int(hex_[i : i + 2], 16) for i in (1, 3, 5))


def _text(img, s, y, size=0.5, colour=INK, x=6):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def _text_w(s, size):
    return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0][0]


def _box(img, y0, x0, h, w, colour, width=BORDER):
    """A border width px thick inside the box (y0, x0, h, w)."""
    img[y0 : y0 + width, x0 : x0 + w] = colour
    img[y0 + h - width : y0 + h, x0 : x0 + w] = colour
    img[y0 : y0 + h, x0 : x0 + width] = colour
    img[y0 : y0 + h, x0 + w - width : x0 + w] = colour


def _ramp(t):
    """RAMP's colour (..., 3) at t in [0, 1]."""
    pos = np.clip(t, 0, 1) * (len(RAMP) - 1)
    i = np.minimum(pos.astype(int), len(RAMP) - 2)
    f = (pos - i)[..., None]
    return RAMP[i] * (1 - f) + RAMP[i + 1] * f


def _layer(pos, score, agent):
    """A CEM call's candidates (pos (iters, samples, T, 2) px, score (iters, samples)) as a layer
    (SIZE, SIZE, 4) for the frame: colour, then transmittance. Each a polyline from the agent
    through its model steps' ends, in ascending score rank, ties by index, so the best lie on
    top; each coloured by its percentile in the call. A candidate not finite is skipped, and one
    leaving the panel is cut at its edge: the eval plans without the arena clip, so its
    candidates can land far outside."""
    r = (rankdata(score.ravel()) / score.size).ravel()
    order = np.argsort(r, kind="stable")
    colours = np.c_[_ramp(r[order]), np.zeros(len(order))]
    ends = pos.reshape(-1, *pos.shape[-2:]).astype(np.float64)[order]
    finite = np.isfinite(ends).all((1, 2))
    ends = np.concatenate([np.broadcast_to(agent, (len(ends), 1, 2)), ends], 1)
    with np.errstate(invalid="ignore"):
        pts = np.round(ends * (SIZE / ARENA_PX)).astype(np.int32)
    img = np.zeros((SIZE, SIZE, 4))
    img[..., 3] = 1
    for p, c, ok in zip(pts, colours, finite):
        x0, y0 = np.maximum(p.min(0) - 2, 0)
        x1, y1 = np.minimum(p.max(0) + 3, SIZE)
        if ok and y1 > y0 and x1 > x0:
            mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.polylines(mask, [(p - (x0, y0)).astype(np.int32)], False, 255, 1, cv2.LINE_AA)
            ys, xs = np.nonzero(mask)
            a = LINE_OPACITY * mask[ys, xs, None] / 255.0
            ys, xs = ys + y0, xs + x0
            img[ys, xs] = img[ys, xs] * (1 - a) + c * a
    return img


def _draw_plan(img, path, agent):
    """A plan's path (frameskip ** 2, 2) px from the agent: its first model step (the executed
    one) thick, the rest thin, a ring at its end; each over a white halo."""
    pts = np.concatenate([agent[None], path]).astype(np.float64)
    pts = np.round(pts * (SIZE / ARENA_PX)).astype(np.int32)
    for width, colour in ((5, HALO), (2, INK)):
        cv2.polylines(img, [pts[5:]], False, colour, max(1, width - 2), cv2.LINE_AA)
        cv2.polylines(img, [pts[:6]], False, colour, width + 1, cv2.LINE_AA)
    end = tuple(int(v) for v in pts[-1])
    cv2.circle(img, end, 7, HALO, 4, cv2.LINE_AA)
    cv2.circle(img, end, 7, INK, 2, cv2.LINE_AA)
    return img


def _goal_shapes(world, goal):
    """The goal at SIZE, 1/16 px: the objects' outlines at their goal poses and the agent's ring
    (centre, radius)."""
    polygons = []
    for i, obj in enumerate(world["objects"]):
        x, y, angle = goal[2 + 3 * i : 5 + 3 * i]
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, s], [-s, c]])  # row vectors: v @ rot = R(angle) v
        polygons += [p @ rot + (x, y) for p in block_polygons(obj)]
    px = SIZE / ARENA_PX * 16
    ring = tuple(int(v) for v in np.round(np.asarray(goal[:2]) * px))
    return [np.round(p * px).astype(np.int32) for p in polygons], (ring, round(AGENT_RADIUS * px))


def _draw_goal(img, shapes):
    """The goal in orange, 2 px, over a white halo (legible over the candidates)."""
    polygons, (centre, radius) = shapes
    for colour, width in ((HALO, 4), (ORANGE, 2)):
        cv2.polylines(img, polygons, True, colour, width, cv2.LINE_AA, 4)
        cv2.circle(img, centre, radius, colour, width, cv2.LINE_AA, 4)
    return img


def _draw(frame, layer, path, agent, goal):
    """The frame under the layer (none: as it is), the agent's pixels back on top (the only
    blue), the goal (none: not drawn), then a plan's marks."""
    img = frame.copy()
    if layer is not None:
        img = np.round(frame * layer[..., 3:] + layer[..., :3]).astype(np.uint8)
        f = frame.astype(int)
        blue = (f[..., 2] - f[..., 0] > 50) & (f[..., 2] - f[..., 1] > 30)
        img[blue] = frame[blue]
    if goal is not None:
        _draw_goal(img, goal)
    return img if path is None else _draw_plan(img, path, agent)


class _Plot:
    """One plot of a chart: its area at rows y0..y0 + ph, x from xs[0] to xs[1] over PW px, y
    from ys[0] to ys[1]."""

    def __init__(self, y0, ph, xs, ys):
        self.y0, self.ph, self.xs, self.ys = y0, ph, xs, ys

    def px(self, x):
        x = np.asarray(x, np.float64)
        return LEFT + (x - self.xs[0]) / (self.xs[1] - self.xs[0]) * (PW - 1)

    def col(self, x):
        return int(np.floor(self.px(x) + 0.5))

    def py(self, v):
        lo, hi = self.ys
        return self.y0 + (1 - (np.clip(v, lo, hi) - lo) / (hi - lo)) * (self.ph - 1)

    def axes(self, img, label, yticks, fmt="{:g}"):
        """The label above the plot, gridlines at the y ticks (the axis at the first), their
        labels, fmt's of each tick, or of 10 ** tick for "log"."""
        _text(img, label, self.y0 - 7, 0.38, MUTED)
        for v in yticks:
            y = int(np.floor(self.py(v) + 0.5))
            img[y, LEFT : LEFT + PW] = _rgb(AXIS if v == yticks[0] else GRID)
            s = f"{10.0 ** v:g}" if fmt == "log" else fmt.format(v)
            _text(img, s, y + 4, 0.34, MUTED, LEFT - 5 - _text_w(s, 0.34))

    def xticks(self, img, ticks):
        y = self.y0 + self.ph
        for t in ticks:
            x, s = self.col(t), str(t)
            img[y : y + 3, x] = _rgb(AXIS)
            _text(img, s, y + 15, 0.34, MUTED, min(round(x - _text_w(s, 0.34) / 2),
                                                   SIZE - _text_w(s, 0.34) - 2))

    def line(self, img, x, v, colour, dashed=False):
        ok = np.isfinite(v)
        pts = np.stack([self.px(np.asarray(x)[ok]), self.py(v[ok])], -1)
        lines = _dashes(pts) if dashed else [pts]
        cv2.polylines(img, [np.round(p * 16).astype(np.int32) for p in lines], False, colour, 2,
                      cv2.LINE_AA, 4)

    def cursor(self, img, x, x0):
        """A 1-px ink column at x across the plot area, the chart's 0 at img's column x0."""
        img[self.y0 : self.y0 + self.ph, x0 + self.col(x)] = INK


def _dashes(pts):
    """A polyline (n, 2) px cut by its arc length into dashes DASH[0] px long, DASH[1] px apart,
    whatever its points' density."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    out = []
    for a in np.arange(0, s[-1] if len(pts) > 1 else 0, sum(DASH)):
        b = min(a + DASH[0], s[-1])
        ends = [[np.interp(u, s, pts[:, k]) for k in (0, 1)] for u in (a, b)]
        out.append(np.vstack([ends[0], pts[(s > a) & (s < b)], ends[1]]))
    return out


def _run_dir(path):
    """The run dir of a run dir or of a file in it (a success file, under a variant or not)."""
    path = Path(path)
    return next(p for p in (path, *path.parents) if (p / ".hydra").is_dir())


class _Column:
    """An argument: its table of rows, its run's config and an env to draw its states."""

    def __init__(self, arg):
        path, _, title = arg.partition("=")
        path = Path(path)
        self.eval = path.is_file()  # an eval's success file, else a run dir
        run = _run_dir(path)
        self.t = load(path)
        self.fs = self.t["actions"].shape[1]
        cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
        self.env_cfg, self.policy, self.seed = cfg.environment, arm_name(cfg.policy), cfg.seed
        self.steps = cfg.steps  # the run's loop steps, configured
        self.resets = cfg.get("reset") == "per_task"  # each episode restarts the env
        self.title = title or self.policy
        self.checkpoint = int(self.t["ckpt_step"]) if self.eval else None
        n = len(self.t["step"])
        self.planned = self.t["planned"] if "planned" in self.t else np.zeros(n, bool)
        self.recorded = "cem_pos" in self.t  # CEM's record, to draw; else whether CEM planned
        self.cem = np.cumsum(self.planned) - 1  # row i's cem_* index, where planned
        ep, reached = self.t["episode"], self.t["reached"]
        self.episodes = np.unique(ep)
        won = np.array([reached[ep == e].any() for e in self.episodes])
        self.wins = np.concatenate([[0], np.cumsum(won)])  # episodes reached before each one
        self.before = np.zeros(n, bool)  # a row of its episode reached the goal before it
        for i in range(1, n):
            self.before[i] = ep[i] == ep[i - 1] and (self.before[i - 1] or reached[i - 1])
        kicks = self.t["kicks"] if "kicks" in self.t else np.zeros((n, self.fs, 1, 2))
        self.kicks = np.concatenate([[0], np.cumsum((kicks != 0).any((2, 3)).ravel())])
        self.goal = (None, None)  # the episode whose goal shapes are kept, and the shapes
        self.replans = _max_replans(path) if self.eval else None  # an eval's replan limit
        model_cfg = OmegaConf.load(run / "hydra.yaml")
        self.env = gym.make(model_cfg.env.name, *model_cfg.env.args,
                            **model_cfg.env.kwargs).unwrapped
        self.env.render_size = SIZE
        self.stage, self.world = None, None

    def render(self, i, state):
        """state drawn in row i's world: the env of its stage (built at the first row of it), the
        bodies placed, no physics step, so no contact points; the env's fixed target hidden."""
        stage_ = int(self.t["stage"][i])
        sim = self.env
        if stage_ != self.stage:
            self.stage, self.world = stage_, stage_world(self.env_cfg, stage_)
            sim.update_env({**self.world, "goal_color": "White"})  # hide the fixed target
            sim.prepare(int(self.t["seed"][i]), self.t["start"][i])
        sim.agent.position = tuple(state[:2].tolist())
        sim.space.reindex_shapes_for_body(sim.agent)
        for k, block in enumerate(sim.blocks):  # as _set_state orders it: the angle first
            block.angle = float(state[4 + 3 * k])
            block.position = tuple(state[2 + 3 * k : 4 + 3 * k].tolist())
            sim.space.reindex_shapes_for_body(block)
        init = pusht_env.DrawOptions.__init__

        def shapes_only(options, surface):  # draw no collision points: they are stale here
            init(options, surface)
            options.flags = options.DRAW_SHAPES | options.DRAW_CONSTRAINTS

        pusht_env.DrawOptions.__init__ = shapes_only
        try:
            return sim._render_frame("rgb_array")
        finally:
            pusht_env.DrawOptions.__init__ = init

    def kicked(self, i, j):
        """A kick in the KICK_STEPS env steps before frame (i, j)."""
        f = self.fs * i + j
        return self.kicks[f] > self.kicks[max(f - KICK_STEPS, 0)]

    def goal_shapes(self, i):
        """Row i's goal at SIZE (_goal_shapes), kept for its episode; after render(i)."""
        e = int(self.t["episode"][i])
        if self.goal[0] != e:
            self.goal = e, _goal_shapes(self.world, self.t["goal"][i])
        return self.goal[1]

    def executed(self, i):
        """The agent's path over the fs ** 2 env steps from row i's start, as the frames show
        them (a curriculum change's state at its row's start), the last held past the table's
        end, or past the episode's where each episode restarts the env."""
        st, ep = self.t["states"], self.t["episode"]
        last = min(i + self.fs + 1, len(st))  # past the rows the path crosses
        if self.resets:  # stop at the next episode's first row
            last = i + int(np.argmax(np.append(ep[i:last] != ep[i], True)))
        shown = np.concatenate([st[i:last, : self.fs].reshape(-1, st.shape[-1]),
                                st[last - 1 : last, self.fs]])
        path = shown[1 : self.fs**2 + 1, :2]
        return np.concatenate([path, np.repeat(path[-1:], self.fs**2 - len(path), 0)])


def _contact_curves(col, i0, i1, window):
    """Per object, at each state of rows i0..i1 and i1's end, the share of the trailing window's
    env steps in which the agent touches it (fewer at the table's start)."""
    contacts = col.t["contacts"][:, :, 0, 1:-1, 0]  # (rows, env steps, objects): the agent's
    touch = ~np.isnan(contacts).reshape(-1, contacts.shape[-1])
    c = np.concatenate([np.zeros((1, touch.shape[1])), np.cumsum(touch, 0)])
    e = np.arange(col.fs * i0, col.fs * (i1 + 1) + 1)
    lo = np.maximum(e - window, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((c[e] - c[lo]) / (e - lo)[:, None]).T  # NaN at the table's first state


def _angle_range(periods):
    """The angle plot's y range: 0 to the largest error the objects' curves can reach, half their
    largest symmetry period (_period): 45 deg for squares with nothing grown on them alone, else
    180."""
    return 0.0, max(periods) / 2


def _decades(logs):
    """The whole decades (log10) around the finite values of logs, at least one; (-1, 0) for
    none."""
    v = logs[np.isfinite(logs)]
    if not len(v):
        return -1.0, 0.0
    lo = float(np.floor(v.min()))
    return lo, max(float(np.ceil(v.max())), lo + 1)


def _distances(states, goal, periods):
    """Per series, the distance from each state to the goal: "agent" and each object's (x, y),
    px; ("angle", i) each object's angle, degrees: the shortest arc folded by its symmetry period
    (periods[i], _period's): a square's to 0-45, a circle's raw though the env does not score
    it."""
    st, goal = states.astype(np.float64), goal.astype(np.float64)  # goal: one, or one a state
    out = {"agent": np.linalg.norm(st[:, :2] - goal[..., :2], axis=1)}
    for i, period in enumerate(periods):
        xy = slice(2 + 3 * i, 4 + 3 * i)
        out[i] = np.linalg.norm(st[:, xy] - goal[..., xy], axis=1)
        out[("angle", i)] = _fold(_angle_error(st[:, 4 + 3 * i], goal[..., 4 + 3 * i]), period)
    return out


def _max_replans(path):
    """An eval's replan limit, its planner's max_iter: its plan_cfg's under its planner, from its
    variant's config.yaml, else conf/online/eval.yaml (a default eval stores no config)."""
    conf = Path(__file__).resolve().parents[1] / "conf"
    variant = Path(path).parent / "config.yaml"
    cfg = OmegaConf.load(variant if variant.is_file() else conf / "online" / "eval.yaml")
    plan = OmegaConf.merge(OmegaConf.load(conf / cfg.plan_cfg), {"planner": cfg.planner})
    return int(plan.planner.max_iter)


def _mark(img, mark, x, y):
    """A legend label's mark drawn at x on the line of baseline y; the x after it."""
    if mark == "scale":  # the candidates' colour scale, 0 to 100
        _text(img, "0", y, 0.36, MUTED, x)
        x += 10
        img[y - 9 : y - 1, x : x + 60] = np.round(_ramp(np.linspace(0, 1, 60))).astype(np.uint8)
        _text(img, "100", y, 0.36, MUTED, x + 64)
        return x + 70 + _text_w("100", 0.36)
    if mark in ("thick", "thin"):  # a plan's executed model step, its rest
        width = 4 if mark == "thick" else 1
        cv2.line(img, (x, y - 4), (x + 22, y - 4), HALO, width + 2, cv2.LINE_AA)
        cv2.line(img, (x, y - 4), (x + 22, y - 4), INK, width, cv2.LINE_AA)
        return x + 28
    if mark == "ring":  # a plan's end
        cv2.circle(img, (x + 6, y - 4), 6, INK, 2, cv2.LINE_AA)
        return x + 19
    if mark in ("green", "red"):  # a border's swatch
        _box(img, y - 10, x, 14, 22, GREEN if mark == "green" else RED, 3)
        return x + 28
    if isinstance(mark, tuple):  # an object's dashed angle line, ("dashed", object)
        for x0 in range(x, x + 18, 7):
            img[y - 5 : y - 3, x0 : x0 + 4] = _rgb(LINES[mark[1]])
        return x + 22
    if mark is not None:  # a distance series' line
        img[y - 5 : y - 3, x : x + 18] = _rgb(LINES[mark])
        return x + 22
    return x


class _Video:
    """One run's or one eval's video: its layout, its fixed strips and its frames."""

    def __init__(self, col, args):
        self.col, self.a, self.fs = col, args, col.fs
        world = stage_world(col.env_cfg, int(col.t["stage"][0]))["objects"]  # the first row's
        self.objects = [o["shape"] for o in world]  # the shapes the charts name
        self.periods = [_period(o) for o in world]  # deg, each object's angle's fold
        self.y_panels = HEADER + TITLE
        self.rows = self._legend_rows()
        legend = 6 + 16 * len(self.rows) if self.rows else 0
        if args.chart == "contact":  # the chart, then the legend, in a column right of the env
            self.x_chart, self.y_chart = SIZE, 0
            self.y_legend = self.y_panels + SIZE - legend
            n = len(self.objects)
            self.ph = (self.y_legend - TOP - BOTTOM - (n - 1) * GAP) // n  # a plot's height
            width, height = 2 * SIZE, self.y_panels + SIZE
        else:  # the chart, then the legend, under the env
            chart = 0
            if args.chart == "distance":
                chart = TOP + PH_DIST + GAP + PH_ANGLE + BOTTOM
                chart += GAP + PH_LATENT if "goal_latent_dist" in col.t else 0
            self.x_chart, self.y_chart = 0, self.y_panels + SIZE
            self.y_legend = self.y_chart + chart
            width, height = SIZE, self.y_legend + legend
        self.base = np.full((height + height % 2, width, 3), 255, np.uint8)  # even, for yuv420p
        self._legend(self.base[self.y_legend :, self.x_chart : self.x_chart + SIZE])
        if col.eval:
            if col.t["step"].max() >= col.replans:
                raise ValueError(f"a goal replans past the eval's max_iter, {col.replans}")
            self.S = self.fs * col.replans  # a goal's slot: states 0..S
            self.slot = self.S + 1  # its frames
            self.n = len(col.episodes) * self.slot
        else:
            L0, L1 = args.steps
            self.n = self.fs * (L1 - L0 + 1)

    def _legend_rows(self):
        """The legend's rows, by what the frames draw: each a list of (mark, label)."""
        a, col, rows = self.a, self.col, []
        if a.cem:
            rows += [[("scale", "path: score percentile in call")],
                     [("thick", "executed step"), ("thin", "rest of plan")],
                     [("ring", "plan end"), (None, "path: its model-step ends")]]
            if not col.recorded:
                rows.append([(None, f"path: the next {self.fs ** 2} env steps' executed path")])
            elif not col.planned.all():
                rows.append([(None, f"no CEM call: the next {self.fs ** 2} env steps' path")])
        if a.chart == "contact":
            rows += [[(None, "contact ratio: share of env steps touching it")],
                     [(None, f"over the trailing {a.window} loop steps")]]
        elif a.chart == "distance":
            rows += [[("agent", "agent"), *enumerate(self.objects)],
                     [(None, "distance to goal (angle: own plot)")]]
            rows += [[(("dashed", i), f"{o}'s angle: not scored")]
                     for i, o in enumerate(self.objects) if o == "circle"]
        if a.goal:
            rows.append([(None, "orange: the goal"), ("green", "goal reached")])
        if col.kicks[-1]:
            rows.append([("red", f"a kick, {KICK_STEPS} env steps")])
        return rows

    def _legend(self, img):
        for k, row in enumerate(self.rows):
            y, x = 15 + 16 * k, 8
            for mark, label in row:
                x = _mark(img, mark, x, y)
                _text(img, label, y, 0.4, MUTED, x)
                x += _text_w(label, 0.4) + 14

    def _title(self, i, border):
        col, img = self.col, np.full((TITLE, SIZE, 3), 255, np.uint8)
        if not self.a.goal:
            _text(img, f"{col.title}, seed {col.seed}", 17, 0.5)
            return img
        e = int(np.searchsorted(col.episodes, col.t["episode"][i]))
        _text(img, f"{col.title} ({col.wins[e] + border} / {e + 1})", 17, 0.5)
        s = f"seed {col.seed}"
        _text(img, s, 17, 0.4, MUTED, SIZE - 8 - _text_w(s, 0.4))
        return img

    def _contact_chart(self, plots):
        """The run's contact chart, its axes alone: x over the run's configured loop steps, each
        object named by its shapes over the run's stages."""
        col = self.col
        img = np.full((self.y_legend - self.y_chart, SIZE, 3), 255, np.uint8)
        worlds = [stage_world(col.env_cfg, s) for s in range(len(col.env_cfg.curriculum) + 1)]
        for k, plot in enumerate(plots):
            shapes = dict.fromkeys(w["objects"][k]["shape"] for w in worlds)
            label = "contact ratio" + (f", {', then '.join(shapes)}" if len(plots) > 1 else "")
            plot.axes(img, label, (0, 0.5, 1))
        steps = (s for e in range(2, 10) for s in (10**e, 25 * 10**e // 10, 5 * 10**e))
        step = next(s for s in steps if col.steps / s <= 5)  # 100, 250, 500, 1000, ... loop steps
        plots[-1].xticks(img, list(range(0, col.steps + 1, step)))
        return img

    def _distance_chart(self, dist, latent, plots):
        """A goal's distance chart over its slot, no cursor; latent (none: no plot), the goal
        latent distance per state."""
        img = np.full((self.y_legend - self.y_chart, SIZE, 3), 255, np.uint8)
        pd, pa, *pl = plots
        pd.axes(img, "distance to goal, px", (0, pd.ys[1] / 2, pd.ys[1]))
        folds = [f"{o}: folded to 0-{p // 2}"
                 for o, p in dict.fromkeys(zip(self.objects, self.periods)) if p < 360]
        label = f" ({'; '.join(folds)})" if folds else ""
        pa.axes(img, "angle to goal, deg" + label, (pa.ys[0], sum(pa.ys) / 2, pa.ys[1]))
        x = np.arange(self.S + 1)
        for i in reversed(range(len(self.objects))):
            pd.line(img, x, dist[i], _rgb(LINES[i]))
        pd.line(img, x, dist["agent"], _rgb(LINES["agent"]))
        for i in reversed(range(len(self.objects))):  # a circle's dashed: the env ignores it
            pa.line(img, x, dist[("angle", i)], _rgb(LINES[i]), self.objects[i] == "circle")
        for p in pl:
            p.axes(img, "latent distance to goal", np.arange(p.ys[0], p.ys[1] + 1), "log")
            p.line(img, x, latent, INK)
        plots[-1].xticks(img, list(range(0, self.S + 1, 25)))
        return img

    def _panel(self, i, img, cache):
        """The env at row i's frame img: with --cem, the candidates' paths (the row's layer
        drawn once, kept in cache) or the executed path; else the env alone."""
        col = self.col
        goal = col.goal_shapes(i) if self.a.goal else None
        if not self.a.cem:
            return _draw(img, None, None, None, goal)
        if i not in cache:
            agent = col.t["states"][i, 0, :2]
            if col.recorded and col.planned[i]:
                k = col.cem[i]
                layer = _layer(col.t["cem_pos"][k], col.t["cem_score"][k], agent)
                cache[i] = layer, col.t["cem_plan_path"][k], agent
            else:
                cache[i] = None, col.executed(i), agent
        layer, path, agent = cache[i]
        panel = _draw(img, layer, path, agent, goal)
        if layer is None and col.recorded and col.planned.any():
            _text(panel, NO_CALL, 18, 0.4, MUTED, 8)
        return panel

    def _frame(self, base, header, i, j, x, plots, cache):
        """The frame of row i's state j (j = frameskip: the row's end), the cursor at x."""
        col, frame = self.col, base.copy()
        _text(frame, header[0], 16, 0.45)
        _text(frame, header[1], 33, 0.4, MUTED)
        img = col.render(i, col.t["states"][i, j])
        frame[self.y_panels : self.y_panels + SIZE, :SIZE] = self._panel(i, img, cache)
        border = bool(col.before[i] or (j == self.fs and col.t["reached"][i]))
        frame[HEADER : self.y_panels, :SIZE] = self._title(i, border)
        if self.a.goal and border:
            _box(frame, self.y_panels, 0, SIZE, SIZE, GREEN)
        if j < self.fs and col.kicked(i, j):
            _box(frame, self.y_panels, 0, SIZE, SIZE, RED)
        if col.eval and self.a.goal and col.t["success"][col.t["episode"][i]]:  # the badge
            m, side = BADGE
            frame[m : m + side, SIZE - m - side : SIZE - m] = GREEN
        for p in plots:
            p.cursor(frame[self.y_chart : self.y_legend], x, self.x_chart)
        return frame

    def frames(self, lo, hi):
        """Frames lo..hi - 1 of the video."""
        return self._eval_frames(lo, hi) if self.col.eval else self._run_frames(lo, hi)

    def _run_frames(self, lo, hi):
        col, fs = self.col, self.fs
        L0, L1 = self.a.steps
        i0 = int(np.searchsorted(col.t["step"], L0))  # the row of L0
        if not np.array_equal(col.t["step"][i0 : i0 + L1 - L0 + 1], np.arange(L0, L1 + 1)):
            raise ValueError(f"the run lacks a loop step of {L0}-{L1}")
        base, plots, drawn = self.base.copy(), [], 0  # drawn: the states the chart's curve is to
        if self.a.chart == "contact":
            ph = self.ph
            plots = [_Plot(TOP + k * (ph + GAP), ph, (0, col.steps), (0, 1))
                     for k in range(len(self.objects))]
            chart = self._contact_chart(plots)
            curves_ = _contact_curves(col, 0, len(col.t["step"]) - 1, fs * self.a.window)
            x = np.append((col.t["step"][:, None] - 1 + np.arange(fs) / fs).ravel(),
                          col.t["step"][-1])  # each state's loop steps done
            colour = _rgb(CATEGORICAL[ORDER.index(col.policy)]) if col.policy in ORDER else INK
            base[self.y_chart : self.y_legend, self.x_chart :] = chart
        cache = {}  # the row's layers
        for f in range(lo, hi):
            L, j = divmod(f, fs)
            i = i0 + L
            if plots and drawn < fs * i + j:  # the curve on to the frame's state, a segment a call
                for e in range(drawn, fs * i + j):
                    for p, c in zip(plots, curves_):
                        p.line(chart, x[e : e + 2], c[e : e + 2], colour)
                drawn = fs * i + j
                base[self.y_chart : self.y_legend, self.x_chart :] = chart
            if i not in cache:
                cache = {}
            header = col.env_cfg.name, f"loop step {L0 + L}, env step {j + 1}/{fs}"
            yield self._frame(base, header, i, j, x[fs * i + j] if plots else 0, plots, cache)

    def _eval_frames(self, lo, hi):
        col, fs, S = self.col, self.fs, self.S
        header0 = f"{col.env_cfg.name}, checkpoint step {col.checkpoint}"
        shown = None  # the goal whose rows, picks and chart are at hand
        for f in range(lo, hi):
            g, s = divmod(f, self.slot)
            if g != shown:
                shown, cache = g, {}
                r = np.flatnonzero(col.t["episode"] == col.episodes[g])
                last = [min(u // fs, len(r) - 1) for u in range(S + 1)]
                picks = [(r[k], min(u - fs * k, fs)) for u, k in enumerate(last)]  # (row, state)
                base, plots = self.base.copy(), []
                if self.a.chart == "distance":
                    dist = _distances(np.stack([col.t["states"][i, j] for i, j in picks]),
                                      col.t["goal"][r[0]], self.periods)
                    top = max(d.max() for k, d in dist.items() if not isinstance(k, tuple))
                    plots = [_Plot(TOP, PH_DIST, (0, S), (0, max(50.0, 50 * np.ceil(top / 50)))),
                             _Plot(TOP + PH_DIST + GAP, PH_ANGLE, (0, S),
                                   _angle_range(self.periods))]
                    latent = None
                    if "goal_latent_dist" in col.t:
                        with np.errstate(divide="ignore"):  # a 0 distance: -inf, not drawn
                            latent = np.log10([col.t["goal_latent_dist"][i, j] for i, j in picks])
                        y0 = TOP + PH_DIST + GAP + PH_ANGLE + GAP
                        plots.append(_Plot(y0, PH_LATENT, (0, S), _decades(latent)))
                    base[self.y_chart : self.y_legend] = self._distance_chart(dist, latent, plots)
            header = header0, f"goal {g + 1}/{len(col.episodes)}, env step {s}/{S}"
            yield self._frame(base, header, *picks[s], s, plots, cache)


def _video_args(argv):
    p = argparse.ArgumentParser(prog="readout.py video",
                                description="A video of a run or an eval from its rows.")
    p.add_argument("out", help="the video: .mp4")
    p.add_argument("input", help="<run dir | success .npz>[=<title>]")
    p.add_argument("--goal", action="store_true", help="the goal, its border, the reach count")
    p.add_argument("--cem", action="store_true", help="the CEM candidates and the plan")
    p.add_argument("--chart", choices=("contact", "distance"),
                   help="the chart: a run's contact ratios, or an eval's distance and angle to "
                        "its goal (a square's angle folded to 0-45 deg, a circle's dashed)")
    p.add_argument("--steps", help="a run: the loop steps <first>-<last>")
    p.add_argument("--window", type=int, default=100, help="the contact chart's loop steps")
    p.add_argument("--scale", type=float, default=1.0, help="the output's size, of the full")
    p.add_argument("--crf", type=int, default=CRF, help="the MP4's quality: lower is sharper")
    p.add_argument("--part", default="0/1", help="<k>/<n>: the k-th of n frame ranges alone")
    return p.parse_args(argv)


def video(argv):
    """The video the arguments name (video's, past `video`), and the arguments."""
    a = _video_args(argv)
    col = _Column(a.input)
    if a.steps:
        a.steps = tuple(int(s) for s in a.steps.split("-"))
    elif not col.eval:  # the run's loop steps
        a.steps = int(col.t["step"][0]), int(col.t["step"][-1])
    return _Video(col, a), a


def _scaled(frames, scale):
    """The frames resized by scale (area-averaged), each side rounded to even px for yuv420p."""
    for f in frames:
        h, w = f.shape[:2]
        size = 2 * round(w * scale / 2), 2 * round(h * scale / 2)
        yield f if size == (w, h) else cv2.resize(f, size, interpolation=cv2.INTER_AREA)


def _write(out, frames, crf=CRF):
    """Write the frames to out as an MP4."""
    with imageio.get_writer(out, fps=FPS, codec="libx264", quality=None, pixelformat="yuv420p",
                            macro_block_size=2,
                            ffmpeg_params=["-crf", str(crf), "-movflags", "+faststart"]) as w:
        for frame in frames:
            w.append_data(frame)


def _video_main(argv):
    v, a = video(argv)
    k, n = (int(x) for x in a.part.split("/"))
    if not 0 <= k < n:
        sys.exit(f"--part {a.part}: k/n with 0 <= k < n")
    lo, hi = np.linspace(0, v.n, n + 1).round().astype(int)[k : k + 2]
    if hi <= lo:
        sys.exit(f"--part {a.part}: no frames, the video has {v.n}")
    _write(a.out, _scaled(v.frames(lo, hi), a.scale), a.crf)
    print(f"{a.out}: frames {lo}-{hi - 1} of {v.n}")


def _scored(obj):
    """Whether the success check (eval_state) counts the object's angle: a circle's is free."""
    return obj["shape"] != "circle"


def _tests(objs):
    """The success check's tests in a world of objects objs (stage_world's), as _end_errors keys:
    each object's position, k, and each angle the check counts, ("angle", k); the agent's
    position, "agent", is every world's."""
    return list(range(len(objs))), [("angle", k) for k, o in enumerate(objs) if _scored(o)]


def _last_rows(t):
    """An eval's last row of each episode, in episode order."""
    last = np.flatnonzero(np.append(t["episode"][1:] != t["episode"][:-1], True))
    assert len(last) == len(t["success"]), "an episode without rows"
    return last


def _end_errors(col, objs):
    """An eval's errors at each episode's end state, its last row's last state, by episode, in
    its world of objects objs (stage_world's), keyed as _tests: k and "agent", px, object k's and
    the agent's (x, y) to the goal; ("angle", k), deg, object k's shortest arc folded by its
    symmetry (_fold), for each angle the check counts; "success", the eval's. Raises if the check
    by its symmetric rule on the end states is not the eval's success: per object, the 4-D norm
    of the agent's and its (x, y) < TOL px and, if counted, its folded angle < TOL deg."""
    t = col.t
    last = _last_rows(t)
    end, goal = t["states"][last, -1].astype(np.float64), t["goal"][last].astype(np.float64)
    d = _distances(end, goal, [_period(o) for o in objs])
    objects, angles = _tests(objs)
    e = {k: d[k] for k in [*objects, "agent", *angles]}
    joint = [np.hypot(d[k], d["agent"]) for k in objects]  # each object's position test
    passed = np.all([v < TOL for v in [*joint, *(e[k] for k in angles)]], axis=0)
    e["success"] = t["success"][t["episode"][last]]
    if not np.array_equal(passed, e["success"]):
        raise ValueError("the success check on the end states is not the eval's success")
    return e


def _causes(e, objs):
    """Per failed episode of _end_errors e in a world of objects objs, the success check's tests
    it fails, each alone, in failure_causes' order: each object's position (k), each counted
    angle (("angle", k)), the folded arc as the check takes it, and the agent's position
    ("agent"), >= TOL px or deg; "jointly", none of them, so an object's 4-D norm with the agent
    alone (>= TOL px, as _end_errors checks the eval failed it)."""
    fail = ~e["success"]
    objects, angles = _tests(objs)
    out = {k: e[k][fail] >= TOL for k in [*objects, *angles, "agent"]}
    out["jointly"] = ~np.any(list(out.values()), axis=0)
    return out


def _end_latent_dist(col):
    """An eval's goal_latent_dist at each episode's end state (_end_errors'), by episode."""
    return col.t["goal_latent_dist"][_last_rows(col.t), -1]


def _angle_text(obj):
    """How the results figures show the object's angle error."""
    period = _period(obj)
    if period < 360:
        return f"folded by its {period}-deg symmetry, 0-{period // 2}"
    return "shortest arc" + (", unfolded: a grown square has no symmetry" if obj["grown"] else "")


def _angles_text(objs):
    """How the results figures take each object's angle error: _angle_text's, or not counted."""
    return "; ".join(f"the {o['shape']}'s " + (_angle_text(o) if _scored(o) else
                                               "not counted (a circle's angle is free)")
                     for o in objs)


def _caption(fig, lines):
    """The lines under the figure, each wrapped to its width."""
    text = "\n".join(textwrap.fill(line, int(14 * fig.get_figwidth())) for line in lines)
    fig.text(0.01, -0.01, text, ha="left", va="top", fontsize=7.5, color=MUTED_HEX)


def _dots(ax, x, v, success):
    """An episode's dot per value, green if the eval counts it a success, gray if not."""
    for won, colour in ((False, FAILED), (True, SUCCEEDED)):  # successes on top
        ax.scatter(x[success == won], v[success == won], s=5, color=colour, alpha=0.6, lw=0,
                   clip_on=False)  # whole dots on the floor


def _failure_causes(errors, labels, objs, notes):
    """Figure 1, the failed episodes' tests (see the docstring); errors: {policy: _end_errors},
    objs: the world's objects (stage_world's)."""
    fig, ax = plt.subplots(figsize=(max(6.0, 1.6 + 1.3 * len(errors)), 3.6),
                           layout="constrained")
    fig.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    objects, angles = _tests(objs)
    tests = [*objects, *angles, "agent"]  # as _causes orders them
    width, joint, ticks = 0.81 / len(tests), [], []
    for k, ((policy, e), label) in enumerate(zip(errors.items(), labels)):
        c, n = _causes(e, objs), int((~e["success"]).sum())
        for j, test in enumerate(tests):
            if test == "agent":
                text, colour = "agent position ≥ 20 px", LINES["agent"]
            elif test in angles:
                text, colour = f"{objs[test[1]]['shape']} angle ≥ 20°", ANGLES[test[1]]
            else:
                text, colour = f"{objs[test]['shape']} position ≥ 20 px", LINES[test]
            ax.bar(k + (j - (len(tests) - 1) / 2) * width, c[test].mean() if n else 0.0,
                   0.92 * width, color=colour, label=text if k == 0 else None)
        joint.append(f"{policy} {int(c['jointly'].sum())} of {n}")
        ticks.append(f"{label}\n{n} failed")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1))
    ax.set_xticks(range(len(errors)), ticks)
    ax.tick_params(labelsize=8, colors=MUTED_HEX, length=0)
    ax.tick_params(axis="x", labelcolor=INK_HEX)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylabel("share of the failed episodes", color=INK_HEX, fontsize=9)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=len(tests), frameon=False,
              fontsize=7.5, labelcolor=INK_HEX)
    ax.set_title("Failure causes", loc="left", fontsize=10, color=INK_HEX, pad=20)
    _caption(fig, ["Each bar: the share of the policy's failed episodes that fail that test, "
                   f"alone; they overlap, not stacked. The angle, as the check takes it: "
                   f"{_angles_text(objs)}.",
                   "Failed on a 4-D norm alone (the agent and each object < 20 px, each counted "
                   "angle < 20°, an object's 4-D norm with the agent ≥ 20 px): "
                   + ", ".join(joint) + "."] + notes)
    return fig


def _end_distance(errors, labels, objs, notes):
    """Figure 2, the end states' errors (see the docstring); errors: {policy: _end_errors},
    objs: the world's objects (stage_world's)."""
    objects, angles = _tests(objs)
    cols, a0 = [*objects, "agent", *angles], len(objects) + 1  # px, then deg from column a0
    w = len(cols) + 1  # a policy's stride: its columns and a gap
    fig, ax = plt.subplots(figsize=(max(6.0, 1.6 + 1.3 * len(errors) * w / 4), 4.4),
                           layout="constrained")
    fig.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    right = ax.twinx()
    rng = np.random.default_rng(0)  # the jitter
    px = np.concatenate([e[k] for e in errors.values() for k in cols[:a0]])
    with np.errstate(divide="ignore"):  # a 0 px error: -inf, left out of the decades
        lo, hi = FLOOR, 10.0 ** _decades(np.log10(px))[1]
    ax.set_ylim(lo, hi)
    ax.set_yscale("log")
    right.set_ylim(*_angle_range([_period(objs[k]) for _, k in angles]))
    for k, e in enumerate(errors.values()):
        x0 = w * k  # the policy's columns at x0, x0 + 1, ...
        right.axvspan(x0 + a0 - 0.45, x0 + len(cols) - 0.55, color=GRID, alpha=0.6, lw=0,
                      zorder=0)
        for c, key in enumerate(cols):
            axis = ax if c < a0 else right
            x = x0 + c + rng.uniform(-0.3, 0.3, len(e[key]))
            v = e[key] if axis is right else np.maximum(e[key], lo)  # 0 px on the axis' floor
            _dots(axis, x, v, e["success"])
            mean = e[key].mean()  # over all its episodes, succeeded and failed
            axis.hlines(mean if axis is right else max(mean, lo), x0 + c - 0.45, x0 + c + 0.45,
                        colors=INK_HEX, lw=1.2, zorder=3)
        ax.hlines(TOL, x0 - 0.45, x0 + a0 - 0.55, colors=INK_HEX, linestyles="--", lw=0.8)
        right.hlines(TOL, x0 + a0 - 0.45, x0 + len(cols) - 0.55, colors=INK_HEX,
                     linestyles="--", lw=0.8)
    ax.set_xlim(-0.7, w * len(errors) - 1.3)
    ax.set_xticks([w * k + (len(cols) - 1) / 2 for k in range(len(errors))], labels)
    names = [*(objs[k]["shape"] for k in objects), "agent",
             *("angle" if len(angles) == 1 else f"{objs[k]['shape']} angle" for _, k in angles)]
    ax.set_xticks([w * k + c for k in range(len(errors)) for c in range(len(cols))],
                  names * len(errors), minor=True)
    ax.xaxis.remove_overlapping_locs = False  # keep a column's label under the policy's
    ax.tick_params(axis="x", which="minor", labelsize=7, labelcolor=MUTED_HEX, length=0)
    ax.tick_params(axis="x", which="major", labelsize=8, labelcolor=INK_HEX, length=0, pad=13)
    for a in (ax, right):
        a.tick_params(axis="y", labelsize=8, colors=MUTED_HEX)
        for side in a.spines.values():
            side.set_color(AXIS)
    ax.set_ylabel("position error, px (log)", color=INK_HEX, fontsize=9)
    texts = "; ".join(f"{objs[k]['shape']}: {_angle_text(objs[k])}" for _, k in angles)
    right.set_ylabel(f"angle error, deg\n({texts})", color=INK_HEX, fontsize=9)
    handles = [plt.Line2D([], [], ls="None", marker="o", ms=4, color=SUCCEEDED,
                          label="succeeded"),
               plt.Line2D([], [], ls="None", marker="o", ms=4, color=FAILED, label="failed"),
               plt.Line2D([], [], lw=1.2, color=INK_HEX, label="mean (all episodes)"),
               plt.Line2D([], [], ls="--", lw=0.8, color=INK_HEX,
                          label="tolerance: 20 px (left), 20 deg (right)")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1), ncol=4, frameon=False,
              fontsize=7.5, labelcolor=INK_HEX)
    ax.set_title("End-state errors", loc="left", fontsize=10, color=INK_HEX, pad=20)
    below, zeros = int((px < lo).sum()), int((px == 0).sum())
    free = [o["shape"] for o in objs if not _scored(o)]
    _caption(fig, ["n: episodes, pooled over the seeds. Shaded: the angle columns, right axis. "
                   "Solid: each column's arithmetic mean over all its episodes, succeeded and "
                   "failed; on the log axis the rare very large errors pull it up."]
             + ([f"No angle column for the {', '.join(free)}: the check leaves a circle's angle "
                 "out."] if free else [])
             + ([f"{below} position errors below {lo:g} px"
                 + (f" ({zeros} of them 0 px)" if zeros else "")
                 + f" drawn on the axis' floor, {lo:g} px."] if below else []) + notes)
    return fig


def _end_latent(latent, labels, notes):
    """Figure 3, each episode's latent distance to its goal at its end state (see the docstring);
    latent: {policy: (_end_latent_dist, the eval's success)}, labels: its strips' labels."""
    fig, ax = plt.subplots(figsize=(max(6.0, 1.6 + 1.3 * len(latent)), 4.0),
                           layout="constrained")
    fig.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    rng = np.random.default_rng(0)  # the jitter
    dist = np.concatenate([d for d, _ in latent.values()])
    lo, hi = 10.0 ** np.array(_decades(np.log10(dist)))
    ax.set_ylim(lo, hi)
    ax.set_yscale("log")
    for k, (v, success) in enumerate(latent.values()):
        _dots(ax, k + rng.uniform(-0.3, 0.3, len(v)), v, success)
        ax.hlines(v.mean(), k - 0.45, k + 0.45, colors=INK_HEX, lw=1.2, zorder=3)  # all episodes
    ax.set_xlim(-0.7, len(latent) - 0.3)
    ax.set_xticks(range(len(latent)), labels)
    ax.tick_params(axis="x", labelsize=8, labelcolor=INK_HEX, length=0)
    ax.tick_params(axis="y", labelsize=8, colors=MUTED_HEX)
    for side in ax.spines.values():
        side.set_color(AXIS)
    ax.set_ylabel("latent distance to the goal (log)\n(the planner's objective: visual MSE + "
                  "proprio MSE)", color=INK_HEX, fontsize=9)
    handles = [plt.Line2D([], [], ls="None", marker="o", ms=4, color=SUCCEEDED,
                          label="succeeded"),
               plt.Line2D([], [], ls="None", marker="o", ms=4, color=FAILED, label="failed"),
               plt.Line2D([], [], lw=1.2, color=INK_HEX, label="mean (all episodes)")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False,
              fontsize=7.5, labelcolor=INK_HEX)
    ax.set_title("End-state latent distance", loc="left", fontsize=10, color=INK_HEX, pad=20)
    _caption(fig, ["n: episodes, pooled over the seeds with goal_latent_dist. The end state: the "
                   "episode's last row's last state, as in end_distance. Solid: each strip's "
                   "arithmetic mean over all its episodes, succeeded and failed; on the log axis "
                   "the rare very large values pull it up."] + notes)
    return fig


def results(out, args):
    """The results figures of the arguments (<policy>:<env>=<success npz>, a policy's seeds
    pooled; pending:<env>=<note>; see the docstring) to <out>/<env>/<figure>.png."""
    envs = {}
    for arg in args:
        key, _, value = arg.partition("=")
        policy, _, name = key.partition(":")
        entry = envs.setdefault(name, {"evals": {}, "notes": []})
        if policy == "pending":
            entry["notes"].append(value)
            continue
        assert _parent(policy) in ORDER, f"{policy}: add it to ORDER"
        col = _Column(value)
        assert col.eval and col.env_cfg.name == name, f"{value}: not an eval of {name}"
        world = stage_world(col.env_cfg, int(col.t["stage"][0]))["objects"]
        if not _tests(world)[1]:  # end_distance's right axis
            raise ValueError(f"{value}: results reads worlds with an angle the check counts")
        entry["evals"].setdefault(policy, []).append((col, world))
    for name, entry in envs.items():
        evals = entry["evals"]
        steps = {col.checkpoint for seeds in evals.values() for col, _ in seeds}
        worlds = [world for seeds in evals.values() for _, world in seeds]
        assert len(steps) == 1, f"{name}: evals of checkpoint steps {sorted(steps)}"
        assert all(w == worlds[0] for w in worlds), f"{name}: evals of other worlds"
        objs = worlds[0]
        errors, labels, latent, strips = {}, [], {}, []
        for p, seeds in evals.items():
            ends = [(col, _end_errors(col, objs)) for col, _ in seeds]
            errors[p] = {k: np.concatenate([e[k] for _, e in ends]) for k in ends[0][1]}
            labels.append(f"{p}\nn={len(errors[p]['success'])}, seed "
                          f"{', '.join(str(col.seed) for col, _ in seeds)}")
            have = [(col, e) for col, e in ends if "goal_latent_dist" in col.t]
            if have:  # the seeds with goal_latent_dist, pooled
                latent[p] = (np.concatenate([_end_latent_dist(col) for col, _ in have]),
                             np.concatenate([e["success"] for _, e in have]))
                strips.append(f"{p}\nn={len(latent[p][0])}, seed "
                              f"{', '.join(str(col.seed) for col, _ in have)}")
        figures = {"failure_causes": _failure_causes(errors, labels, objs, entry["notes"]),
                   "end_distance": _end_distance(errors, labels, objs, entry["notes"])}
        left_out = [p for p in evals if p not in latent]
        if latent:
            notes = ([f"Left out, no goal_latent_dist: {', '.join(left_out)}."] if left_out
                     else []) + entry["notes"]
            figures["end_latent"] = _end_latent(latent, strips, notes)
        (Path(out) / name).mkdir(parents=True, exist_ok=True)
        for kind, fig in figures.items():
            fig.savefig(Path(out) / name / f"{kind}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {Path(out) / name / kind}.png")


def _angle_error(angle, goal):
    """The shortest arc from angle to goal, degrees, as the env's success check takes it."""
    return np.degrees(np.abs((goal - angle + np.pi) % (2 * np.pi) - np.pi))


def _period(obj):
    """An object's rotational symmetry period, deg, from stage_world's {shape, grown}: its
    shape's (SYMMETRY) while nothing has grown on it, else 360 (none: a grown square's outline
    has lost its square's symmetry)."""
    return 360 if obj["grown"] else SYMMETRY.get(obj["shape"], 360)


def _fold(error, period):
    """An angle error e (_angle_error's, 0-180 deg) folded by a symmetry period p (_period's):
    the arc to the nearest pose that looks the same, min(e mod p, p - e mod p), 0 to p / 2; a
    square's 0-45; p = 360 keeps the arc."""
    m = np.mod(error, period)
    return np.minimum(m, period - m)


def _score_map_windows(run_dir):
    """A run's score-map accuracy per probe window: the windows' last loop steps (windows,), and
    per metric (MAP_METRICS) the mean of its probe rows' values (_map_errors), (windows,)."""
    run_dir = Path(run_dir)
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    probe = cfg.probe
    horizon = OmegaConf.load(run_dir / "cem.yaml").horizon  # the model steps a map's plans run
    steps, pred, true = _paired_maps(load(run_dir))
    errors = _map_errors(pred, true, horizon)
    window = (steps - 1) // probe.every
    windows, rows = np.unique(window, return_counts=True)
    assert windows.tolist() == list(range(cfg.steps // probe.every)), f"{run_dir}: a window lacks"
    assert (rows == probe.rows).all(), f"{run_dir}: windows of {rows} probe rows, not {probe.rows}"
    means = {k: np.array([v[window == w].mean() for w in windows]) for k, v in errors.items()}
    return (windows + 1) * probe.every, means


def _paired_maps(t):
    """A trajectory table's probe rows with both score maps: their loop steps (rows,), and
    cem_score_map and cem_score_map_true there, (rows, cells, cells) float64. The true maps hold
    the last probe rows; the maps too after #105, before it the table's last rows."""
    mapped = np.flatnonzero(t["mapped"])
    pred, true = t["cem_score_map"], t["cem_score_map_true"]
    rows = np.arange(len(t["step"])) if len(pred) > len(mapped) else mapped  # >: before #105
    rows, at = rows[len(rows) - len(pred):], mapped[len(mapped) - len(true):]
    j = np.searchsorted(rows, at)  # each true map's map
    assert np.array_equal(rows[np.minimum(j, len(rows) - 1)], at), "a true map's row has no map"
    pred, true = pred[j].astype(np.float64), true.astype(np.float64)
    assert np.array_equal(np.isnan(pred), np.isnan(true)), "the paired maps' NaN cells differ"
    assert not (np.isinf(pred).any() or np.isinf(true).any()), "a map overflows float16"
    return t["step"][at], pred, true


def _map_errors(pred, true, horizon):
    """Per pair of maps (rows, cells, cells), each a score summed over horizon model steps: the
    gap, the mean over the cells where both are finite of |pred - true| / horizon; the distance,
    px, between the centres of their best cells (np.nanargmax)."""
    ok = np.isfinite(pred) & np.isfinite(true)
    gap = np.where(ok, np.abs(pred - true) / horizon, 0).sum((1, 2)) / ok.sum((1, 2))
    best = [np.stack(np.unravel_index(np.nanargmax(m.reshape(len(m), -1), 1), m.shape[1:]), -1)
            for m in (pred, true)]  # (rows, 2): each map's best cell (i, j)
    distance = ARENA_PX / SCORE_MAP_CELLS * np.linalg.norm(best[0] - best[1], axis=-1)
    return {"gap": gap, "distance": distance}


def scoremap(out, args):
    """The score-map accuracy figure of the arguments (<arm>:<env>=<run dir>, an arm's dirs its
    seeds; one environment) to out (.png), its values to out's .json."""
    runs, envs, lengths = {}, set(), set()
    for arg in args:
        key, _, path = arg.partition("=")
        arm, _, name = key.partition(":")
        cfg = OmegaConf.load(Path(path) / ".hydra" / "config.yaml")
        assert cfg.environment.name == name, f"{path}: a run of {cfg.environment.name}"
        assert int(cfg.seed) not in runs.get(arm, {}), f"{arm}: two runs of seed {cfg.seed}"
        assert arm in ARM_STYLES, f"{arm}: add it to ARM_STYLES"
        assert arm == arm_name(cfg.policy), f"{path}: a run of {arm_name(cfg.policy)}, not {arm}"
        runs.setdefault(arm, {})[int(cfg.seed)] = path
        envs.add(name)
        lengths.add(int(cfg.steps))
    assert len(envs) == len(lengths) == 1, f"one env, one run length: {envs}, {lengths}"
    (env,), (steps,) = envs, lengths
    values = {"env": env, "arms": {}}
    for arm, seeds in runs.items():
        windows = [_score_map_windows(seeds[s]) for s in sorted(seeds)]
        x, n = windows[0][0], len(seeds)
        assert all(np.array_equal(w[0], x) for w in windows), f"{arm}: seeds with other windows"
        drawn = {"x": x.tolist(), "n": n, "seeds": sorted(seeds),
                 "runs": [str(seeds[s]) for s in sorted(seeds)]}
        for metric in MAP_METRICS:
            y = np.array([w[1][metric] for w in windows])  # (seeds, windows)
            drawn[metric] = {"mean": y.mean(0).tolist(),
                             "std": y.std(0, ddof=1).tolist() if n > 1 else None,
                             "per_seed": y.tolist()}
        values["arms"][arm] = drawn
    fig = _scoremap_figure(values["arms"], steps)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    Path(out).with_suffix(".json").write_text(json.dumps(values, indent=1))
    print(f"wrote {out} and its .json")


def _scoremap_figure(arms, steps):
    """The figure of the arms' values ({arm: scoremap's per-arm values}): the gap (log y) above
    the best-cell distance, each panel 5 times as wide as tall, a curve per arm in its
    ARM_STYLES, a legend column per family."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True, layout="constrained")
    fig.set_facecolor(SURFACE)
    floor = 10.0 ** np.floor(np.log10(min(min(a["gap"]["mean"]) for a in arms.values())))
    families = {}  # each family's curves, for the legend
    for ax, metric in zip(axes, MAP_METRICS):
        for arm, a in arms.items():
            family, shade, line, marker = ARM_STYLES[arm]
            colour = _shade(CATEGORICAL[ORDER.index(FAMILY_HUES[family])], shade)
            x, mean = a["x"], np.array(a[metric]["mean"])
            curve, = ax.plot(x, mean, color=colour, ls=line, lw=1.5, marker=marker, ms=5,
                             label=f"{arm} (n={a['n']})")
            if a[metric]["std"] is not None:  # shade ±1 std of the seeds, the log axis' floor up
                lo, hi = mean - a[metric]["std"], mean + a[metric]["std"]
                lo = np.maximum(lo, floor) if metric == "gap" else lo
                ax.fill_between(x, lo, hi, color=colour, alpha=0.12, lw=0)
            if metric == "gap":
                families.setdefault(family, []).append(curve)
        _style(ax, steps)
        ax.set_box_aspect(1 / 5)
        ax.set_xlim(-steps / 40, steps * 41 / 40)
        ax.tick_params(labelsize=10)
        title, label = MAP_METRICS[metric]
        ax.set_title(title, color=INK_HEX, fontsize=11, loc="left")
        ax.set_ylabel(label, color=INK_HEX, fontsize=9.5)
    axes[0].set_yscale("log")
    axes[0].set_ylim(bottom=floor)
    axes[1].set_ylim(bottom=0)
    axes[1].set_xlabel("loop step", color=MUTED_HEX, fontsize=10.5)
    fig.suptitle("Score-map accuracy", color=INK_HEX, fontsize=12.5, x=0.01, ha="left")
    rows = 1 + max(len(c) for c in families.values())
    blank = plt.Line2D([], [], lw=0)
    entries = []  # pad each family to a column, its name on top: the legend fills by column
    for family, curves_ in families.items():
        column = [(blank, family)] + [(c, c.get_label()) for c in curves_]
        entries += column + [(blank, "")] * (rows - len(column))
    legend = fig.legend(*zip(*entries), loc="upper center", bbox_to_anchor=(0.5, 0),
                        ncol=len(families), frameon=False, fontsize=10, labelcolor=INK_HEX,
                        handlelength=3.2)
    for text in legend.get_texts():
        text.set_fontweight("bold" if text.get_text() in families else "normal")
    return fig


def _shade(hex_, t):
    """hex_'s colour mixed toward white by t > 0, toward black by t < 0."""
    c = np.array(matplotlib.colors.to_rgb(hex_))
    return tuple(c + t * (1 - c) if t > 0 else c * (1 + t))


def main(argv):
    commands = {"figure": lambda a: figure(a[0], a[1:]), "video": _video_main,
                "pathstats": lambda a: pathstats(a[0], a[1:]),
                "results": lambda a: results(a[0], a[1:]),
                "scoremap": lambda a: scoremap(a[0], a[1:])}
    if not argv or argv[0] not in commands:
        sys.exit(f"usage: readout.py {{{'|'.join(commands)}}} ...; see its docstring")
    commands[argv[0]](argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
