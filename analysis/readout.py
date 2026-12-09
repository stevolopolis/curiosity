"""Readouts of runs and evals from their logs: online/trajectory.py's npz files, read through its
load and load_steps. Four groups, a subcommand each.

1. figure: the environment suite's figure, `<out>.png`: a column per environment, a curve per
   policy against the step, in six rows:
   1. MPC success: the successes of each checkpoint's stage's eval goals (success/step<k>.npz);
   2. held-out visual prediction error (`z_visual_loss`, log) on the current stage's held-out
      segments: heldout/step<k>.npz's mean of the stage (online/trajectory.py's heldout_means:
      the mean over the segments of each one's mean over its rows; a file converted from an old
      heldout.jsonl, its stage_z_visual_loss), from the held-out file the runs' config names
      (`environment.heldout`, above the panel);
   3. and 4. the agent's movement per env step, in pixels: per window, the mean and the std
      (ddof=0) of ‖Δ(x, y)‖, the distance the agent moves in an env step, from the rows' states
      (state[:2]; a row holds the state before its first action, then one per env step), never
      the commanded actions, which the env's PD control covers only in part;
   5. and 6. the agent's contact ratio with object 1 and with object 2 (the objects as the
      environment lists them, named above the panels): per window, the fraction of its env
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
   <parent>_<variant> (e.g. novelty_recent), takes its parent's, dashed. Curves draw lines
   alone, save a stage's lone point, which a small marker keeps visible, hollow for a
   refinement. Columns and curves follow the arguments' order; one legend below the panels names
   them all, as lines.

2. video: one run's or one eval's video (a policy in an environment), a frame per --stride env
   steps (1; the frameskip gives a frame per model step), --scale times the full size. The input
   is a run dir (its trajectory/) or an eval's success npz. Each video's frames sit on a fixed
   axis, so videos rendered apart play in sync:
   - a run plays its loop steps --steps <first>-<last> (default: all it has): frame (L, j) shows
     row L's states[j], the env before the step's j-th action. Runs given the same --steps and
     --stride align.
   - an eval plays its episodes (the goals) back to back, each in a fixed slot of the eval's
     replan limit: states 0..S, S = max_iter * frameskip (the eval's planner.max_iter: its
     plan_cfg's under its planner, from its variant's config.yaml, else conf/online/eval.yaml;
     20: 101 states), frame s showing state s. Past the goal's last row (reached, or stopped) it
     holds that row's end. So goal g starts at frame g * slot in every eval of that limit and
     stride.
   A state is drawn in the env of its row's stage: the bodies placed without a physics step, so
   without contact points, and the env's fixed target hidden. The frame, top down:
   - the header: the env (an eval's checkpoint step beside it), then the loop step and env step,
     or the goal and env step;
   - the title: <policy>, seed <s>; with --goal, <policy> (<reached> / <episodes>) over the
     episodes so far, the seed on the right. <path>=<title> puts the title for the policy;
   - the env: with --cem, the row's CEM candidates (its cem_* fields) drawn in ascending score
     rank over the frame, coloured by their percentile in the call: their paths through the
     model steps' ends, with the plan's marks (the executed model step thick, the rest thin, a
     ring at its end). A row CEM did not plan shows the agent's path over the next
     frameskip ** 2 env steps instead, drawn as a plan, labelled in a run that planned
     elsewhere with why: no call yet (before the run's first), contact play (prederror_contact's
     contact phases, policy/prederror/contact_play), or no call. A table without cem_*
     (record_trajectory off, or a run converted without planned) has no CEM to draw: every row
     shows its executed path, and nothing says whether CEM planned it. Without --cem, the env
     alone;
   - with --goal, the goal in the env (orange outlines and agent ring), and a green border
     from the end of the episode's first row that reached it to the episode's end;
   - a red border for KICK_STEPS env steps after each kick (a run's kicks);
   - the chart, with a cursor at the frame: --chart contact (runs), per object, the share of env
     steps the agent touches it over the trailing --window loop steps; --chart distance (evals),
     the distance to the goal over the goal's slot: the agent's and each object's (x, y), px, on
     one plot, and each object's angle but a circle's, degrees, shortest arc, on another, its
     range the goal's angles, min to max, padded;
   - a legend, stacked to the video's width.
   - a footer: the planner (standard CEM, the policy.cem settings it changes, or none: contact
     and random play with no exploration CEM), where the run's CEM starts and what it plays
     before (its warm-up), the model steps per iteration where an iteration scored fewer, the
     source dir, each --source line (a tag, a commit, a job id) and the playback rate.
   A recorded call whose iterations scored fewer model steps (cem_horizon; cem_pos NaN past
   them) draws each candidate to its last scored step; a plan NaN past its length, to its end.
   --goals <id,...> plays an eval's goals (episodes) given alone, in that order, its counts over
   them.
   --latents <npz> (an eval, --chart distance) puts two plots above the distance ones, so four
   share the cursor: the visual latent MSE to the goal, then the proprio (agent state) one, from
   analysis/eval_latents.py's file of this eval (its sha256 checked): at each frame, the value
   at the env step the frame shows (held past the goal's end, as the state), the file's state
   there checked against the frame's.
   --iterations (a run with CEM's record) shows calls one by one: --calls <L,...>, the loop
   steps whose calls to show (default: the first, middle and last planned in --steps). Per call,
   each iteration alone for --hold s (its candidates' dots and paths, coloured by their
   percentile in the whole call; a ring at each elite's end, cem_elite or else the top k by
   score, k the CEM's topk; under DNS (cem_dns) cem_elite marks the candidates that became new
   parents, not the elites that refit the draw, and a ring also marks a carried parent where
   cem_carried is recorded, else the legend says carried ones are not drawn; a cross at sample
   0's end, the mean (under DNS the elites' mean), its path in ink), its horizon in the header
   and, below, the call's best, ringed ones' mean and median score per iteration with a
   cursor; then all iterations pooled with the returned plan,
   for --hold s; then the plan's executed model step, a frame per env step.
   The output follows the extension: .mp4 (H.264, CRF 28, yuv420p) or .gif, --fps frames a
   second (FPS, 5: half the simulator's 10 env steps a second at --stride 1). --part <k>/<n>
   writes the k-th of n near-equal frame ranges alone, for parallel jobs; ffmpeg's concat
   demuxer joins the parts' MP4s. A run given --steps loads only its trajectory files that hold
   those loop steps (and the contact chart's window before them).

3. distance: per eval goal, its final state against the goal, as the env's success check
   (PushTWrapper.eval_state) measures it: per object, the position error, px, of the agent's and
   the object's (x, y) together, and the angle error, degrees (a circle's left out). The
   function distances gives it per row of a run's trajectory too (each row's end state against
   its episode's goal).

usage (repo root, ts env):
  python analysis/readout.py figure <out> [<policy>:<env>=<run dir> ...]
      [released:<env>=<dir> ...] [oracle:<env>=<dir> ...] [pending:<env>=<note> ...]
  python analysis/readout.py video <out .mp4|.gif> <run dir | success .npz>[=<title>]
      [--goal] [--cem] [--chart contact|distance] [--steps <first>-<last>]
      [--window <loop steps>] [--stride <env steps>] [--scale <x>] [--part <k>/<n>]
      [--fps <x>] [--goals <id,...>] [--iterations [--calls <L,...>] [--hold <s>]]
      [--latents <eval_latents.py npz>]
      [--source <text> ...]
  python analysis/readout.py distance <success .npz>
"""

import argparse
import hashlib
import sys
import warnings
from pathlib import Path

import cv2
import gym
import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import ticker  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo root, for env and online
import env  # noqa: E402,F401  registers the gym ids
from env.pusht import pusht_env  # noqa: E402
from online import environment  # noqa: E402
from online.environment import AGENT_RADIUS, ENV_DIR, block_polygons, stage, stage_world  # noqa
from online.trajectory import heldout_means, load, load_steps  # noqa: E402

ORDER = ["contact", "prederror", "disagree_ensemble", "novelty", "goal", "empowerment",
         "progress", "infogain"]  # a policy's colour: CATEGORICAL at its index, in every figure
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
               "#e34948"]  # the dataviz reference palette's slots, in order
SURFACE, INK_HEX, MUTED_HEX, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
METRICS = {"success": "MPC success\n(successes of {n} eval goals)",
           "heldout": "held-out visual prediction error\n(z_visual_loss, log)",
           "movement_mean": "agent movement per env step, mean\n(pixels, ‖Δ(x, y)‖)",
           "movement_std": "agent movement per env step, std\n(pixels, ‖Δ(x, y)‖)",
           "contact1": "contact ratio, object 1\n(env steps touching it, per window)",
           "contact2": "contact ratio, object 2\n(env steps touching it, per window)"}
FORMATS = {"success": "{:.0f}", "heldout": "{:.3g}", "movement_mean": "{:.1f}",
           "movement_std": "{:.1f}", "contact1": "{:.2f}", "contact2": "{:.2f}"}
LEVELS = {"released": ("released model (step 0)", dict(color=MUTED_HEX, lw=0.75, ls=(0, (1, 2)))),
          "oracle": ("oracle: the eval's MPC with the simulator as the model",
                     dict(color=INK_HEX, lw=0.6, ls=(0, (5, 3))))}  # a level's label, style
WINDOW = 100  # loop steps per point of the movement and contact rows

FPS, CRF, COLORS = 5, 28, 64  # frames a second (default); the MP4's quality; GIF palette size
CONTROL_HZ = 10  # env steps a second in the simulator (PushTEnv's control_hz)
SIZE = 320  # px, a panel's side and a chart's width
ARENA_PX = 512  # px; the env draws at this size, then resizes to its render_size
HEADER, TITLE = 40, 24  # px, the strips' heights: the header's two lines, the title
LEFT, RIGHT, TOP, BOTTOM, GAP = 34, 14, 20, 22, 26  # px, a chart's margins; GAP between plots
PW = SIZE - LEFT - RIGHT  # px, a plot's width
CHART_PH = {1: 98, 2: 70}  # px, a contact plot's height by the env's object count
PH_DIST, PH_ANGLE = 80, 44  # px, the distance and angle plots' heights
PH_SCORE = 90  # px, the iteration view's score plot's height
PH_LATENT = 60  # px, a latent MSE plot's height (--latents)
LATENT_COLOUR = "#3b3a37"  # the latent MSE lines: dark grey, apart from the agent blue
INK, MUTED, HALO, ORANGE = (11, 11, 11), (82, 81, 78), (255, 255, 255), (235, 104, 52)
GREEN, RED, BORDER = (0, 160, 60), (220, 30, 30), 4  # the reached goal's, a kick's border; px
LINES = {"agent": "#2a78d6", 0: "#e34948", 1: "#6250d6"}  # the distance lines, by object
RAMP_HEX = "#c44a0e"  # the ramp's dark step, the elites' mean line
RAMP = np.array([[253, 226, 207], [248, 172, 128], [244, 114, 48], [196, 74, 14],
                 [122, 40, 4]], np.float64)  # the candidates' one-hue ramp, light to dark (RGB)
LINE_OPACITY = 0.25  # a candidate path's opacity, a 1-px AA line
KICK_STEPS = 25  # env steps a kick's border shows
NO_CALL = "no CEM call yet: executed path"
CONTACT_PLAY = "policy/prederror/contact_play"  # a prederror row played contact (#76's column)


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


def _panel(ax, metric, runs, levels, cfg):
    """One environment's panel of one row: its policies' curves, (policy, _seeds' curve, seeds),
    and the levels per stage ({"released"|"oracle": {stage: value}}), their values in a legend
    above it. Returns each curve's end, (step, value, label, colour)."""
    steps = cfg.steps
    changes = [(c.at * steps, c.change) for c in cfg.environment.curriculum]
    bounds = [0] + [at for at, _ in changes] + [steps]
    ends = []
    for policy, points, n in runs:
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
    return ends


def _parent(policy):
    """The policy's ORDER entry: itself, or a refinement's (<parent>_<variant>[_<variant>...])
    parent, its longest prefix in ORDER (prederror_contact_dns50 -> prederror); else the name
    left when no suffix is left, which ORDER's check names."""
    while policy not in ORDER and "_" in policy:
        policy = policy.rsplit("_", 1)[0]
    return policy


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


def _objects(cfg, k):
    """Object k's shapes over the stages, in order, e.g. "circle → triangle"."""
    n_stages = len(cfg.environment.curriculum) + 1
    shapes = [stage_world(cfg.environment, s)["objects"][k]["shape"] for s in range(n_stages)]
    return " → ".join(dict.fromkeys(shapes))


def figure(out, args):
    """The suite figure of the arguments (<kind>:<env>=<value>, see the docstring) to
    <out>.png."""
    envs, ns = {}, set()
    for arg in args:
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
    assert len(ns) == 1, f"the success files and oracles score different numbers of goals: {ns}"
    (n,) = ns
    fig, axes = plt.subplots(len(METRICS), len(envs), figsize=(4.6 * len(envs), 3 * len(METRICS)),
                             squeeze=False, layout="constrained")
    fig.set_facecolor(SURFACE)
    ylabels, ends = {}, []  # each row's first drawn panel; each panel's curve ends
    for col, (name, entry) in zip(axes.T, envs.items()):
        col[0].set_title(name, color=INK_HEX, fontsize=10, loc="left", pad=16)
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
        for ax, metric in zip(col, METRICS):
            if metric == "contact2" and n_objects < 2:
                ax.set_axis_off()
                ax.text(0.5, 0.5, "one object: no object 2", transform=ax.transAxes,
                        ha="center", va="center", fontsize=9, color=MUTED_HEX)
                continue
            levels = {"released": entry["levels"][metric]} if metric in entry["levels"] else {}
            if metric == "success":
                levels["oracle"] = entry["oracle"]
            ends.append((ax, metric, _panel(ax, metric, runs, levels, cfg)))
            if metric == "heldout" and cfg.environment.get("heldout"):
                ax.set_title(f"on {cfg.environment.heldout}", color=MUTED_HEX, fontsize=7.5,
                             loc="left", pad=16)
            elif metric.startswith("contact"):
                k = int(metric[-1])  # the object's number
                ax.set_title(f"object {k}: {_objects(cfg, k - 1)}", color=MUTED_HEX,
                             fontsize=7.5, loc="left", pad=4)
            ylabels.setdefault(metric, ax)
            bottom = ax
        bottom.set_xlabel("step", color=MUTED_HEX, fontsize=9)
    for metric, ax in ylabels.items():
        ax.set_ylabel(METRICS[metric].format(n=n), color=INK_HEX, fontsize=9)
    legend = {}  # one shared legend below the panels, each label once
    for ax in axes.flat:
        legend |= dict(zip(*ax.get_legend_handles_labels()[::-1]))
    shared = fig.legend(legend.values(), legend.keys(), loc="upper center",
                        bbox_to_anchor=(0.5, 0), ncol=len(legend), frameon=False, fontsize=8,
                        labelcolor=INK_HEX)
    for line in shared.get_lines():  # lines alone, a lone point's marker left out
        line.set_marker("None")
    fig.draw_without_rendering()  # lay the panels out, then place the end labels in points
    for ax, metric, curve_ends in ends:
        _label_ends(ax, curve_ends)
    fig.savefig(f"{out}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.png")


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


def _percentile(score, horizon=None):
    """Each score's (iters, samples) percentile among the call's finite ones, NaN for a
    non-finite one: an invalid candidate (DNS's NaN score or prediction), which no layer draws.
    rankdata alone turns every rank NaN if one score is. With horizon (iters,), each among the
    iterations of its own horizon alone: a score over another horizon covers other steps (the
    prederror objective sums over them), so it does not rank against it."""
    score = np.asarray(score, np.float64)
    out = np.full(score.shape, np.nan)
    groups = [np.ones(len(score), bool)] if horizon is None else [
        np.asarray(horizon) == h for h in np.unique(horizon)]
    for g in groups:
        sub = np.where(g[:, None], score, np.nan)
        valid = np.isfinite(sub)
        if valid.any():
            out[valid] = rankdata(sub[valid]) / valid.sum()
    return out


def _layer(pos, score, agent, rank=None):
    """A CEM call's candidates (pos (iters, samples, T, 2) px, score (iters, samples)) as a layer
    (SIZE, SIZE, 4) for the frame: colour, then transmittance. Each a polyline from the agent
    through its model steps' ends, in ascending score rank, ties by index, so the best lie on
    top; each coloured by its percentile in the call (rank: the percentiles, (iters, samples),
    if given, e.g. the whole call's for one iteration's layer). A candidate's model steps end at
    its first NaN one (an iteration that scored a shorter horizon). A candidate without a finite
    step, or with an inf one (float16's overflow), or without a finite score (invalid), is
    skipped, and one leaving the panel is cut at its edge: the eval plans without the arena
    clip, so its candidates can land far outside."""
    r = (_percentile(score) if rank is None else np.asarray(rank, np.float64)).ravel()
    order = np.argsort(r, kind="stable")  # NaN (invalid) last
    colours = np.c_[_ramp(np.nan_to_num(r[order])), np.zeros(len(order))]
    ends = pos.reshape(-1, *pos.shape[-2:]).astype(np.float64)[order]
    steps = (~np.isnan(ends)).all(2).cumprod(1).sum(1)  # each one's model steps before a NaN
    ok = np.isfinite(ends).all(2) | (np.arange(ends.shape[1]) >= steps[:, None])
    finite = (steps > 0) & ok.all(1) & np.isfinite(r[order])
    ends = np.concatenate([np.broadcast_to(agent, (len(ends), 1, 2)), ends], 1)
    with np.errstate(invalid="ignore"):
        pts = np.round(np.nan_to_num(ends, nan=0.0, posinf=0.0, neginf=0.0) * (SIZE / ARENA_PX)
                       ).astype(np.int32)
    img = np.zeros((SIZE, SIZE, 4))
    img[..., 3] = 1
    for p, n, c, ok in zip(pts, steps, colours, finite):
        p = p[: n + 1]  # the agent, then the finite model steps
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


def _draw_plan(img, path, agent, fs=5):
    """A plan's path (env steps, 2) px from the agent, to its first NaN step (a plan shorter than
    the record's horizon): its first model step, fs env steps (the executed one), thick, the rest
    thin, a ring at its end; each over a white halo."""
    path = np.asarray(path, np.float64)
    path = path[: (~np.isnan(path)).all(1).cumprod().sum()]
    pts = np.concatenate([agent[None], path]).astype(np.float64)
    pts = np.round(pts * (SIZE / ARENA_PX)).astype(np.int32)
    for width, colour in ((5, HALO), (2, INK)):
        if len(pts) > fs + 1:
            cv2.polylines(img, [pts[fs:]], False, colour, max(1, width - 2), cv2.LINE_AA)
        cv2.polylines(img, [pts[: fs + 1]], False, colour, width + 1, cv2.LINE_AA)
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


def _draw(frame, layer, path, agent, goal, fs=5):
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
    return img if path is None else _draw_plan(img, path, agent, fs)


def _fade(img, plot, end):
    """Plot's area right of x = end, washed halfway to white: the episode's last state held."""
    x0 = plot.col(end) + 1
    if x0 < LEFT + PW:
        area = img[plot.y0 : plot.y0 + plot.ph, x0 : LEFT + PW].astype(np.float64)
        img[plot.y0 : plot.y0 + plot.ph, x0 : LEFT + PW] = np.round(area + (255 - area) * 0.6)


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

    def axes(self, img, label, yticks):
        """The label above the plot, gridlines at the y ticks (the axis at the first), their
        labels."""
        _text(img, label, self.y0 - 7, 0.38, MUTED)
        for v in yticks:
            y = int(np.floor(self.py(v) + 0.5))
            img[y, LEFT : LEFT + PW] = _rgb(AXIS if v == yticks[0] else GRID)
            s = f"{v:g}"
            _text(img, s, y + 4, 0.34, MUTED, LEFT - 5 - _text_w(s, 0.34))

    def xticks(self, img, ticks):
        y = self.y0 + self.ph
        for t in ticks:
            x, s = self.col(t), str(t)
            img[y : y + 3, x] = _rgb(AXIS)
            _text(img, s, y + 15, 0.34, MUTED, min(round(x - _text_w(s, 0.34) / 2),
                                                   SIZE - _text_w(s, 0.34) - 2))

    def line(self, img, x, v, colour):
        ok = np.isfinite(v)
        pts = np.stack([self.px(np.asarray(x)[ok]), self.py(v[ok])], -1)
        cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, colour, 2,
                      cv2.LINE_AA, 4)

    def cursor(self, img, x, x0):
        """A 1-px ink column at x across the plot area, the chart's 0 at img's column x0."""
        img[self.y0 : self.y0 + self.ph, x0 + self.col(x)] = INK


def _run_dir(path):
    """The run dir of a run dir or of a file in it (a success file, under a variant or not)."""
    path = Path(path)
    return next(p for p in (path, *path.parents) if (p / ".hydra").is_dir())


def _load_steps(run_dir, first, last, window=WINDOW):
    """A run's table of the trajectory files that hold loop steps first - window .. last + 5 (the
    contact chart's trailing window before first; the rows an executed path crosses past last;
    5: the frameskip, the most), in step order: a long run's whole table need not fit in
    memory."""
    files = sorted(Path(run_dir).glob("trajectory/steps*.npz"),
                   key=lambda f: int(f.stem[len("steps"):].split("-")[0]))
    spans = [tuple(int(x) for x in f.stem[len("steps"):].split("-")) for f in files]
    keep = [f for f, (a, b) in zip(files, spans) if b >= first - window and a <= last + 5]
    if not keep:
        raise FileNotFoundError(f"{run_dir}: no trajectory file holds loop steps {first}-{last}")
    tables = [load(f) for f in keep]
    keys = dict.fromkeys(k for t in tables for k in t)
    return {k: np.concatenate([t[k] for t in tables if k in t]) for k in keys}


def _run_columns(run_dir, names):
    """The columns names of all a run's trajectory files, concatenated in step order."""
    files = sorted(Path(run_dir).glob("trajectory/steps*.npz"),
                   key=lambda f: int(f.stem[len("steps"):].split("-")[0]))
    out = {k: [] for k in names}
    for f in files:
        with np.load(f) as z:
            for k in names:
                out[k].append(z[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def _first_call(run_dir):
    """The first loop step a run's CEM planned, from its trajectory files' planned and step
    columns alone; None if it never did."""
    files = sorted(Path(run_dir).glob("trajectory/steps*.npz"),
                   key=lambda f: int(f.stem[len("steps"):].split("-")[0]))
    for f in files:
        with np.load(f) as z:
            if "planned" in z.files and z["planned"].any():
                return int(z["step"][np.argmax(z["planned"])])
    return None


def _select_goals(t, goals):
    """An eval's table with the rows of the goals (episodes) given alone, in that order, each
    goal's cem_* rows with them; its per-goal file fields (success, margin, final_state) too."""
    ep, n = t["episode"], len(t["episode"])
    if len(set(goals)) < len(goals):
        raise ValueError(f"a goal given twice: {goals}")
    missing = sorted(set(goals) - set(ep.tolist()))
    if missing:
        raise ValueError(f"the eval has no goal {missing}")
    rows = np.concatenate([np.flatnonzero(ep == g) for g in goals])
    planned = t["planned"] if "planned" in t else np.zeros(n, bool)
    cem = (np.cumsum(planned) - 1)[rows][planned[rows]]
    out = {}
    for k, v in t.items():
        if k.startswith("cem_"):
            out[k] = v[cem]
        elif k in ("success", "margin", "final_state"):
            out[k] = v[list(goals)]
        elif np.ndim(v) and len(v) == n:
            out[k] = v[rows]
        else:
            out[k] = v
    return out


class _Column:
    """An argument: its table of rows, its run's config and an env to draw its states."""

    def __init__(self, arg, steps=None, goals=None, window=WINDOW):
        path, _, title = arg.partition("=")
        path = Path(path)
        self.eval = path.is_file()  # an eval's success file, else a run dir
        run = _run_dir(path)
        self.path = path
        partial = not self.eval and steps is not None
        self.t = _load_steps(path, *steps, window) if partial else load(path)
        if goals is not None:
            self.t = _select_goals(self.t, goals)
        self.fs = self.t["actions"].shape[1]
        cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
        self.cfg = cfg
        self._planner = None if self.eval else self._describe_planner()
        self.first_call = None if self.eval else _first_call(path)  # the run's first CEM call
        self.env_cfg, self.policy, self.seed = cfg.environment, cfg.policy.name, cfg.seed
        self.resets = cfg.get("reset") == "per_task"  # each episode restarts the env
        self.title = title or self.policy
        self.checkpoint = int(self.t["ckpt_step"]) if self.eval else None
        n = len(self.t["step"])
        self.planned = self.t["planned"] if "planned" in self.t else np.zeros(n, bool)
        self.recorded = "cem_pos" in self.t  # CEM's record, to draw; else whether CEM planned
        self.cem = np.cumsum(self.planned) - 1  # row i's cem_* index, where planned
        ep, reached = self.t["episode"], self.t["reached"]
        if partial:  # the run's own episodes, from every file's episode and reached columns
            full = _run_columns(path, ("step", "episode", "reached"))
            at = np.searchsorted(full["step"], self.t["step"])
            ep, reached = full["episode"], full["reached"]
        self.episodes = ep[np.sort(np.unique(ep, return_index=True)[1])]  # in table order
        self.order = {int(e): k for k, e in enumerate(self.episodes)}
        won = np.array([reached[ep == e].any() for e in self.episodes])
        self.wins = np.concatenate([[0], np.cumsum(won)])  # episodes reached before each one
        before = np.zeros(len(ep), bool)  # a row of its episode reached the goal before it
        for i in range(1, len(ep)):
            before[i] = ep[i] == ep[i - 1] and (before[i - 1] or reached[i - 1])
        self.before = before[at] if partial else before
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

    def planner(self):
        """The run's exploration planner in words: None for a policy without CEM (contact,
        random); else standard CEM or the CEM settings its policy.cem changes."""
        return self._planner

    def _describe_planner(self):
        pol = self.cfg.policy
        if "plan_cfg" not in pol:
            return None
        extra = OmegaConf.to_container(pol.get("cem") or OmegaConf.create({}), resolve=True)
        extra = {k: v for k, v in extra.items() if v is not None}  # null: that setting is off
        if not extra:
            return "standard CEM"
        words = []  # its horizons are env steps, as sub_planner's; shown in model steps
        for k, v in extra.items():
            if k == "horizon":
                words.append(f"horizon {v // self.fs} model steps")
            elif k == "horizon_schedule":
                words.append("horizons " + "-".join(str(x // self.fs) for x in v))
            elif k == "dns_k":
                words.append(f"DNS search, k {v}")
            else:
                words.append(f"{k} {v}")
        return "CEM: " + ", ".join(words)

    def topk(self):
        """The CEM's elites per iteration: its plan_cfg's sub_planner.topk, or policy.cem's."""
        pol = self.cfg.policy
        plan = OmegaConf.load(Path(__file__).resolve().parents[1] / "conf" / pol.plan_cfg)
        return int((pol.get("cem") or {}).get("topk", plan.planner.sub_planner.topk))

    def warmup(self):
        """Where the run's CEM starts, and what it plays before, in words (None: no CEM call)."""
        first = self.first_call
        if first is None:
            return None
        pol, before = self.cfg.policy, []
        if "explore_chunks" in pol:  # prederror_contact's alternation (#76): no warm-up
            return f"CEM from loop step {first}; " + self.schedule()
        w = int(pol.get("warmup", 0) or 0)
        if w:
            before.append(f"contact play, loop steps 1-{w}")
        if first > w + 1:
            what = (f"random actions until its replay holds {pol.min_replay}"
                    if "min_replay" in pol else "no CEM call")
            before.append(f"{what}, loop steps {w + 1}-{first - 1}")
        return f"CEM from loop step {first}" + (f"; before: {'; '.join(before)}" if before else "")

    def schedule(self):
        """prederror_contact's phases, in words: its contact and explore loop steps (a chunk is
        one loop step), which comes first, and where the head trains."""
        pol = self.cfg.policy
        c, e = int(pol.contact_chunks), int(pol.explore_chunks)
        order = (f"contact {c}, explore {e}" if pol.get("contact_first", False)
                 else f"explore {e}, contact {c}")
        if _parent(str(pol.name)) != "prederror":  # e.g. novelty_contact50: no head to train
            return f"phases (loop steps, repeating): {order}"
        head = ("head trains in contact phases only" if pol.get("head_contact_only", False)
                else "head trains in both phases")
        return f"phases (loop steps, repeating): {order}; {head}"

    def no_call(self, i):
        """Why row i, of a run that planned elsewhere, has no CEM call, in words."""
        if CONTACT_PLAY in self.t and self.t[CONTACT_PLAY][i]:
            return "contact play, no exploration CEM"
        first = self.first_call
        if first is None or self.t["step"][i] < first:
            return NO_CALL
        if "explore_chunks" in self.cfg.policy and CONTACT_PLAY not in self.t:
            # an alternating run without #76's column (novelty_contact50): after its first
            # call, its explore chunks all call the CEM, so a row without one is a contact chunk
            return "contact play, no exploration CEM"
        return "no CEM call: executed path"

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

    def score(self, k):
        """Call k's cem_score (iters, samples) as float64, NaN for an invalid candidate: one
        without a finite score, or, under DNS, with cem_dns -inf (cem-variants 69f3f7c: a NaN
        loss or a NaN prediction; a valid one's cem_dns is >= 0 or +inf), whose score may be
        finite."""
        score = self.t["cem_score"][k].astype(np.float64)
        score[~np.isfinite(score)] = np.nan
        if "cem_dns" in self.t:
            score[self.t["cem_dns"][k] == -np.inf] = np.nan
        return score

    def horizons(self, k):
        """Call k's model steps per iteration (iters,): cem_horizon, else cem_pos's length."""
        if "cem_horizon" in self.t:
            return np.asarray(self.t["cem_horizon"][k])
        return np.full(self.t["cem_score"].shape[1], self.t["cem_pos"].shape[-2])

    def rank(self, k):
        """Call k's candidates' percentiles: among their own horizon's where it varies."""
        h = self.horizons(k)
        return _percentile(self.score(k), h if len(np.unique(h)) > 1 else None)

    def mixed_horizons(self):
        """Whether any recorded call's iterations differ in horizon."""
        if "cem_horizon" not in self.t:
            return False
        h = np.asarray(self.t["cem_horizon"])
        return bool((h != h[:, :1]).any())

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


def _angle_range(angles):
    """The angle plot's y range, shared by the columns: their angles' min to max, padded by 5%
    of it (at least 0.5 deg) and rounded out to whole degrees; 0-180 without an angle."""
    if not angles:
        return 0.0, 180.0
    lo, hi = min(a.min() for a in angles), max(a.max() for a in angles)
    pad = max(0.05 * (hi - lo), 0.5)
    return float(np.floor(lo - pad)), float(np.ceil(hi + pad))


def _distances(states, goal, objects):
    """Per series, the distance from each state to the goal: "agent" and each object's (x, y),
    px; ("angle", i) each object's angle but a circle's, degrees, shortest arc."""
    st, goal = states.astype(np.float64), goal.astype(np.float64)
    out = {"agent": np.linalg.norm(st[:, :2] - goal[:2], axis=1)}
    for i, shape in enumerate(objects):
        out[i] = np.linalg.norm(st[:, 2 + 3 * i : 4 + 3 * i] - goal[2 + 3 * i : 4 + 3 * i], axis=1)
        if shape != "circle":
            out[("angle", i)] = _angle_error(st[:, 4 + 3 * i], goal[4 + 3 * i])
    return out


def _max_replans(path):
    """An eval's replan limit, its planner's max_iter: its plan_cfg's under its planner, from its
    variant's config.yaml, else conf/online/eval.yaml (a default eval stores no config)."""
    conf = Path(__file__).resolve().parents[1] / "conf"
    variant = Path(path).parent / "config.yaml"
    cfg = OmegaConf.load(variant if variant.is_file() else conf / "online" / "eval.yaml")
    plan = OmegaConf.merge(OmegaConf.load(conf / cfg.plan_cfg), {"planner": cfg.planner})
    return int(plan.planner.max_iter)


def _latents(path, eval_file):
    """analysis/eval_latents.py's file, checked to be of this eval file (its sha256)."""
    with np.load(path) as z:
        lt = {k: z[k] for k in z.files}
    h = hashlib.sha256()
    with open(eval_file, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if str(lt["eval_sha256"]) != h.hexdigest():
        raise ValueError(f"{path} is the latents of another eval file than {eval_file}")
    return lt


def _nice_top(v):
    """A plot's top for values v >= 0: their max rounded up to 1, 2 or 5 times a power of 10."""
    m = float(np.nanmax(v)) if np.isfinite(v).any() else 1.0
    if m <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(m))
    return float(next(k * e for k in (1, 2, 5, 10) if k * e >= m))


def _wrap(text, width=SIZE - 16, size=0.4):
    """text as lines at most width px wide at font size, broken at spaces; a word wider than a
    line (a path, a tag) is broken inside it."""
    lines, line = [], ""
    for word in text.split():
        while _text_w(word, size) > width:  # the longest head that fits, on its own line
            if line:
                lines.append(line)
                line = ""
            n = max(k for k in range(1, len(word) + 1) if _text_w(word[:k], size) <= width)
            lines.append(word[:n])
            word = word[n:]
        if line and _text_w(f"{line} {word}", size) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line] if line else lines


def _mark_iteration(panel, pos, elite, agent):
    """On an iteration's panel: a ring at each elite's end, and sample 0's path in ink with a
    cross at its end; pos (samples, T, 2) px, NaN past the iteration's horizon."""
    pos = pos.astype(np.float64)
    steps = (~np.isnan(pos)).all(2).cumprod(1).sum(1)
    steps[~np.isfinite(np.where(np.isnan(pos), 0, pos)).all((1, 2))] = 0  # inf: skipped
    scale = SIZE / ARENA_PX
    for s_ in np.flatnonzero(elite & (steps > 0)):
        x, y = np.round(pos[s_, steps[s_] - 1] * scale).astype(int)
        cv2.circle(panel, (int(x), int(y)), 4, INK, 1, cv2.LINE_AA)
    if steps[0]:
        pts = np.concatenate([agent[None], pos[0, : steps[0]]]) * scale
        pts = np.round(pts).astype(np.int32)
        cv2.polylines(panel, [pts], False, INK, 1, cv2.LINE_AA)
        _cross(panel, int(pts[-1, 0]), int(pts[-1, 1]))


def _cross(img, x, y, r=4):
    """An ink x at (x, y), over a white halo."""
    for colour, width in ((HALO, 3), (INK, 1)):
        cv2.line(img, (x - r, y - r), (x + r, y + r), colour, width, cv2.LINE_AA)
        cv2.line(img, (x - r, y + r), (x + r, y - r), colour, width, cv2.LINE_AA)


SOURCES = {1: "radial", 2: "contact rule"}  # cem_source's codes; 0: the ordinary search


def _source_mark(img, code, x, y, r=4):
    """A proposal's mark at (x, y), in ink over a white halo: an open square (radial push) or
    an open triangle (contact-rule push)."""
    if code == 1:
        pts = np.array([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]])
    else:
        pts = np.array([[x, y - r - 1], [x + r + 1, y + r], [x - r - 1, y + r]])
    for colour, width in ((HALO, 3), (INK, 1)):
        cv2.polylines(img, [pts.astype(np.int32)], True, colour, width, cv2.LINE_AA)


def _mark_sources(panel, pos, source, score):
    """On a panel: each first-iteration proposal's mark at its path's end (pos (samples, T, 2)
    px, source (samples,) cem_source codes, score (samples,)); the ordinary search's (0) and
    invalid candidates unmarked. The path itself keeps its score colour."""
    pos = pos.astype(np.float64)
    steps = (~np.isnan(pos)).all(2).cumprod(1).sum(1)
    steps[~np.isfinite(np.where(np.isnan(pos), 0, pos)).all((1, 2))] = 0
    scale = SIZE / ARENA_PX
    for s_ in np.flatnonzero((source > 0) & (steps > 0) & np.isfinite(score)):
        x, y = np.round(pos[s_, steps[s_] - 1] * scale).astype(int)
        _source_mark(panel, int(source[s_]), int(x), int(y))


def _source_counts(source):
    """The first iteration's candidates by source, in words."""
    n = np.bincount(np.asarray(source, np.int64), minlength=3)
    words = [f"{n[0]} search"] + [f"{n[c]} {name}" for c, name in SOURCES.items()]
    if len(n) > 3 and n[3:].sum():
        words.append(f"{n[3:].sum()} unknown source")
    return "iteration 1: " + ", ".join(words)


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
    if mark == "elite":  # an elite's or a parent's ring
        cv2.circle(img, (x + 6, y - 4), 4, INK, 1, cv2.LINE_AA)
        return x + 17
    if mark == "mean":  # sample 0's cross
        _cross(img, x + 6, y - 4)
        return x + 17
    if mark in ("radial", "contact rule"):  # a proposal's mark
        _source_mark(img, 1 if mark == "radial" else 2, x + 6, y - 4)
        return x + 17
    if mark == "ring":  # a plan's end
        cv2.circle(img, (x + 6, y - 4), 6, INK, 2, cv2.LINE_AA)
        return x + 19
    if mark in ("green", "red"):  # a border's swatch
        _box(img, y - 10, x, 14, 22, GREEN if mark == "green" else RED, 3)
        return x + 28
    if mark is not None:  # a distance series' line
        img[y - 5 : y - 3, x : x + 18] = _rgb(LINES[mark])
        return x + 22
    return x


class _Video:
    """One run's or one eval's video: its layout, its fixed strips and its frames."""

    def __init__(self, col, args):
        self.col, self.a, self.fs = col, args, col.fs
        self.latents = _latents(args.latents, col.path) if args.latents else None
        first = 0 if col.eval else int(np.searchsorted(col.t["step"], args.steps[0]))
        stage_ = int(col.t["stage"][first])  # the shapes the charts name: the first frame's
        self.objects = [o["shape"] for o in stage_world(col.env_cfg, stage_)["objects"]]
        self.y_panels = HEADER + TITLE
        self.y_chart = self.y_panels + SIZE
        chart, n = 0, len(self.objects)
        if args.iterations:
            self._iterations_setup()
            chart = TOP + PH_SCORE + BOTTOM
        elif args.chart == "contact":
            chart = TOP + n * CHART_PH[n] + (n - 1) * GAP + BOTTOM
        elif args.chart == "distance":
            chart = TOP + PH_DIST + GAP + PH_ANGLE + BOTTOM
            if args.latents:  # two latent plots above them
                chart += 2 * (PH_LATENT + GAP)
        self.y_legend = self.y_chart + chart
        self.rows = self._legend_rows()
        height = self.y_legend + (6 + 16 * len(self.rows) if self.rows else 0)
        self.base = np.full((height + height % 2, SIZE, 3), 255, np.uint8)  # even, for yuv420p
        self._legend(self.base[self.y_legend :])
        if args.iterations:
            self.n = len(self.calls) * self.per_call
        elif col.eval:
            if col.t["step"].max() >= col.replans:
                raise ValueError(f"a goal replans past the eval's max_iter, {col.replans}")
            self.S = self.fs * col.replans  # a goal's slot: states 0..S
            self.slot = len(range(0, self.S + 1, args.stride))  # its frames
            self.n = len(col.episodes) * self.slot
        else:
            L0, L1 = args.steps
            self.n = -(-self.fs * (L1 - L0 + 1) // args.stride)

    def _legend_rows(self):
        """The legend's rows, by what the frames draw: each a list of (mark, label)."""
        a, col, rows = self.a, self.col, []
        mixed = col.mixed_horizons()
        scale = "path: " + ("percentile in horizon" if mixed else "score percentile in call")
        extra = [[(None, line)] for line in _wrap(
            "scores rank only against the same horizon's: one over a shorter horizon covers "
            "fewer steps" + ("; dashed: the horizon changes" if a.iterations else ""))] if mixed else []
        if a.iterations:
            top = f" (top {self.k})" if self.k else ""
            if not self.dns:
                kept = f"elite{top}: makes the next draw"
            elif "cem_carried" in col.t:
                kept = "DNS parent, new or carried"
            else:
                kept = "new DNS parent (carried ones not drawn)"
            rows += [[("scale", scale)], *extra,
                     [("elite", kept)],
                     [("mean", "sample 0: " + ("the elites' mean" if self.dns else "the mean"))],
                     [("thick", "executed step"), ("thin", "rest of plan")],
                     [(None, f"each iteration {a.hold:g} s; then pooled,")],
                     [(None, "the plan, and its executed step")]]
        elif a.cem and col.planner() is None and not col.eval and not col.recorded:  # no CEM
            rows += [[("thick", "executed step"), ("thin", "the next ones")],
                     [(None, f"path: the next {self.fs ** 2} env steps' executed path")]]
        elif a.cem:
            rows += [[("scale", scale)], *extra,
                     [("thick", "executed step"), ("thin", "rest of plan")],
                     [("ring", "plan end"), (None, "path: its model-step ends")]]
            if not col.recorded:
                rows.append([(None, f"path: the next {self.fs ** 2} env steps' executed path")])
            elif not self._shown_planned().all():
                rows.append([(None, f"no CEM call: the next {self.fs ** 2} env steps' path")])
        if (a.iterations or a.cem) and "cem_source" in col.t:
            rows.append([("radial", "radial push"), ("contact rule", "contact-rule push")])
            rows += [[(None, line)] for line in _wrap(
                "proposals in iteration 1 only, from the current geometry; colour: their "
                "score; contact not guaranteed")]
        if (a.iterations or a.cem) and col.recorded and len(calls := self._shown_calls()) \
                and any(np.isnan(col.score(k)).any() for k in calls):
            rows.append([(None, "invalid candidate (NaN score or prediction): not drawn")])
        if a.chart == "contact":
            rows += [[(None, "contact ratio: share of env steps touching it")],
                     [(None, f"over the trailing {a.window} loop steps")]]
        elif a.chart == "distance":
            if a.latents:
                rows += [[(None, line)] for line in _wrap(
                    "latent MSE: current obs vs goal obs, both encoded by the eval's "
                    "checkpoint; mean over latent dims")]
            rows += [[("agent", "agent"), *enumerate(self.objects)],
                     [(None, "distance to goal (angle: own plot)")]]
        if a.goal:
            rows.append([(None, "orange: the goal"), ("green", "goal reached")])
            if a.chart == "distance":
                rows.append([(None, "faded: after the episode ended, its")])
                rows.append([(None, "last state held (no new steps)")])
        if col.kicks[-1]:
            rows.append([("red", f"a kick, {KICK_STEPS} env steps")])
        return rows + self._provenance()

    def _provenance(self):
        """The footer's rows: the planner, where CEM starts, the source and the playback rate."""
        a, col, rows = self.a, self.col, []
        planner = col.planner() if not col.eval else "the eval's goal MPC, frozen model"
        rows += [[(None, line)] for line in _wrap("planner: " + (
            planner or f"none, {col.policy}: no exploration CEM"))]
        if "cem_horizon" in col.t and len(col.t["cem_horizon"]):
            h = ",".join(str(int(x)) for x in col.t["cem_horizon"][0])
            rows += [[(None, line)] for line in _wrap(f"model steps per iteration: {h}")]
        if not col.eval and planner and (w := col.warmup()):
            rows += [[(None, part)] for part in _wrap(w)]
        src = f"{col.path.parent.name}/{col.path.name}" if col.eval else col.path.name
        if self.latents is not None:
            lt = self.latents
            rows += [[(None, line)] for line in _wrap(
                f"latents: {Path(a.latents).name}, checkpoint sha256 "
                f"{str(lt['ckpt_sha256'])[:12]}, code {str(lt['commit'])[:10]}")]
        rows += [[(None, line)] for x in [f"source: {src}", *a.source] for line in _wrap(x)]
        if a.iterations:
            rate = f"{a.fps:g} frames/s"
        else:
            speed = a.fps * a.stride / CONTROL_HZ
            rate = f"{a.fps:g} frames/s, {a.stride} env step a frame: {speed:g}x real time"
        rows += [[(None, line)] for line in _wrap("playback: " + rate)]
        return rows

    def _shown_planned(self):
        """planned of the rows the video shows: a run's --steps, an eval's all."""
        col = self.col
        if col.eval:
            return col.planned
        L0, L1 = self.a.steps
        return col.planned[(col.t["step"] >= L0) & (col.t["step"] <= L1)]

    def _shown_calls(self):
        """The cem_* indices of the calls the video shows: --iterations' calls, else the planned
        rows within --steps (an eval: all)."""
        col, t = self.col, self.col.t
        if self.a.iterations:
            rows = np.asarray(self.calls, int)
        else:
            shown = np.ones(len(t["step"]), bool)
            if not col.eval:
                shown = (t["step"] >= self.a.steps[0]) & (t["step"] <= self.a.steps[1])
            rows = np.flatnonzero(shown & col.planned)
        return col.cem[rows].astype(int)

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
            t = f"{col.title}, seed {col.seed}"
            _text(img, t, 17, min(0.5, 0.5 * (SIZE - 12) / _text_w(t, 0.5)))
            return img
        e = col.order[int(col.t["episode"][i])]
        t, s = f"{col.title} ({col.wins[e] + border} / {e + 1})", f"seed {col.seed}"
        room = SIZE - 6 - 8 - _text_w(s, 0.4) - 8  # the title's px left of the seed
        _text(img, t, 17, min(0.5, 0.5 * room / _text_w(t, 0.5)))  # shrunk to fit if long
        _text(img, s, 17, 0.4, MUTED, SIZE - 8 - _text_w(s, 0.4))
        return img

    def _contact_chart(self, i0, i1, plots):
        """The run's contact chart over the video's loop steps (rows i0..i1), no cursor."""
        col = self.col
        img = np.full((self.y_legend - self.y_chart, SIZE, 3), 255, np.uint8)
        L0, L1 = self.a.steps
        curves_ = _contact_curves(col, i0, i1, self.fs * self.a.window)
        x = L0 + np.arange(curves_.shape[1]) / self.fs
        colour = _rgb(CATEGORICAL[ORDER.index(col.policy)]) if col.policy in ORDER else INK
        for k, plot in enumerate(plots):
            label = "contact ratio" + (f", {self.objects[k]}" if len(plots) > 1 else "")
            plot.axes(img, label, (0, 0.5, 1))
            plot.line(img, x, curves_[k], colour)
        span = L1 + 1 - L0
        steps = (s for e in range(2, 10) for s in (10**e, 25 * 10**e // 10, 5 * 10**e))
        step = next(s for s in steps if span / s <= 5)  # 100, 250, 500, 1000, ... loop steps
        plots[-1].xticks(img, [L0] + [t for t in range(step, L1 + 2, step) if t - L0 > step / 2])
        return img

    def _goal_latents(self, goal, picks, rows, shown):
        """The goal's visual and proprio latent MSE (the --latents file's) at each frame of its
        slot: the env step each pick shows, held past the goal's end like the states. The file's
        states at those env steps must be the eval's (its replay: same goal, same rows)."""
        lt = self.latents
        m = lt["episode"] == goal
        if not m.any():
            raise ValueError(f"--latents has no goal {goal}")
        steps = np.array([self.fs * int(np.searchsorted(rows, i)) + j for i, j in picks])
        if steps.max() >= m.sum():
            raise ValueError(f"--latents: goal {goal} has {m.sum()} env steps, the eval more")
        if not np.allclose(lt["state"][m][steps], shown, atol=1e-3):
            raise ValueError(f"--latents: goal {goal}'s states are not the eval's")
        return lt["visual_mse"][m][steps], lt["proprio_mse"][m][steps]

    def _latent_chart(self, img, lat, plots):
        """The goal's two latent MSE plots, into img (the chart strip), no cursor."""
        names = ("visual latent MSE to goal", "proprio (agent state) latent MSE to goal")
        x = np.arange(self.S + 1)
        for v, plot, name in zip(lat, plots, names):
            hi = plot.ys[1]
            _text(img, name, plot.y0 - 7, 0.38, MUTED)
            for t in (0, hi / 2, hi):  # gridlines; values inside the plot
                y = int(np.floor(plot.py(t) + 0.5))
                img[y, LEFT : LEFT + PW] = _rgb(AXIS if t == 0 else GRID)
                _text(img, f"{t:.3g}", min(y + 11, plot.y0 + plot.ph - 2) if t == hi else y - 2,
                      0.32, MUTED, LEFT + 2)
            plot.line(img, x, np.asarray(v, np.float64), _rgb(LATENT_COLOUR))

    def _distance_chart(self, dist, plots):
        """A goal's distance chart over its slot, no cursor."""
        img = np.full((self.y_legend - self.y_chart, SIZE, 3), 255, np.uint8)
        pd, pa = plots
        pd.axes(img, "distance to goal, px", (0, pd.ys[1] / 2, pd.ys[1]))
        angled = [i for i, o in enumerate(self.objects) if o != "circle"]
        label = f" ({self.objects[angled[0]]})" if len(self.objects) > 1 and angled else ""
        pa.axes(img, "angle to goal, deg" + label, (pa.ys[0], sum(pa.ys) / 2, pa.ys[1]))
        x = np.arange(self.S + 1)
        for i in reversed(range(len(self.objects))):
            pd.line(img, x, dist[i], _rgb(LINES[i]))
        pd.line(img, x, dist["agent"], _rgb(LINES["agent"]))
        for i in angled:
            pa.line(img, x, dist[("angle", i)], _rgb(LINES[i]))
        pa.xticks(img, list(range(0, self.S + 1, 25)))
        return img

    def _panel(self, i, img, cache):
        """The env at row i's frame img: with --cem, the candidates' paths (the row's layer
        drawn once, kept in cache) or the executed path; else the env alone."""
        col = self.col
        goal = col.goal_shapes(i) if self.a.goal else None
        if not self.a.cem:
            return _draw(img, None, None, None, goal, fs=self.fs)
        if i not in cache:
            agent = col.t["states"][i, 0, :2]
            if col.recorded and col.planned[i]:
                k = col.cem[i]
                layer = _layer(col.t["cem_pos"][k], col.score(k), agent, col.rank(k))
                cache[i] = layer, col.t["cem_plan_path"][k], agent
            else:
                cache[i] = None, col.executed(i), agent
        layer, path, agent = cache[i]
        panel = _draw(img, layer, path, agent, goal, fs=self.fs)
        if layer is not None:
            panel = self._sources(panel, col.cem[i])
        if layer is None:
            if col.recorded and col.planned.any():
                _text(panel, col.no_call(i), 18, 0.4, MUTED, 8)
            elif not col.eval and col.planner() is None:
                _text(panel, f"{col.policy}: no exploration CEM", 18, 0.4, MUTED, 8)
        return panel

    def _frame(self, base, header, i, j, x, plots, cache):
        """The frame of row i's state j (j = frameskip: the row's end), the cursor at x."""
        col, frame = self.col, base.copy()
        _text(frame, header[0], 16, 0.45)
        _text(frame, header[1], 33, 0.4, MUTED)
        img = col.render(i, col.t["states"][i, j])
        frame[self.y_panels : self.y_chart] = self._panel(i, img, cache)
        border = bool(col.before[i] or (j == self.fs and col.t["reached"][i]))
        frame[HEADER : self.y_panels] = self._title(i, border)
        h = self.y_chart - self.y_panels
        if self.a.goal and border:
            _box(frame, self.y_panels, 0, h, SIZE, GREEN)
        if j < self.fs and col.kicked(i, j):
            _box(frame, self.y_panels, 0, h, SIZE, RED)
        for p in plots:
            p.cursor(frame[self.y_chart : self.y_legend], x, 0)
        return frame

    def frames(self, lo, hi):
        """Frames lo..hi - 1 of the video."""
        if self.a.iterations:
            return self._iteration_frames(lo, hi)
        return self._eval_frames(lo, hi) if self.col.eval else self._run_frames(lo, hi)

    def _sources(self, panel, k):
        """Call k's first-iteration proposals (cem_source) marked on panel, their counts on top;
        a record without cem_source: panel unchanged."""
        t = self.col.t
        if "cem_source" not in t:
            return panel
        panel = panel.copy()
        src = t["cem_source"][k][0]
        _mark_sources(panel, t["cem_pos"][k][0], src, self.col.score(k)[0])
        _text(panel, _source_counts(src), 18, 0.4, MUTED, 8)
        return panel

    def _iterations_setup(self):
        """The iteration view's calls (rows), elites and timing."""
        col, a = self.col, self.a
        L0, L1 = a.steps
        step = col.t["step"]
        if a.calls:
            want = [int(x) for x in a.calls.split(",")]
            rows = [int(np.searchsorted(step, L)) for L in want]
            if any(r >= len(step) or step[r] != L or not col.planned[r]
                   for r, L in zip(rows, want)):
                raise ValueError(f"--calls {a.calls}: not all planned loop steps of the table")
        else:
            planned = np.flatnonzero(col.planned & (step >= L0) & (step <= L1))
            if not len(planned):
                raise ValueError(f"no CEM call in loop steps {L0}-{L1}")
            rows = sorted({int(planned[0]), int(planned[len(planned) // 2]), int(planned[-1])})
        self.calls = rows
        self.dns = "cem_dns" in col.t
        self.k = None if "cem_elite" in col.t else col.topk()
        self.hold = max(1, round(a.hold * a.fps))  # frames an iteration, and the pooled view
        self.iters = col.t["cem_score"].shape[1]
        self.per_call = (self.iters + 1) * self.hold + self.fs

    def _elite(self, k):
        """Call k's ringed candidates (iters, samples): the record's cem_elite (with cem_carried
        if recorded), else the top k by score."""
        t = self.col.t
        if "cem_elite" in t:
            out = t["cem_elite"][k].astype(bool)
            return out | t["cem_carried"][k].astype(bool) if "cem_carried" in t else out
        score = np.nan_to_num(self.col.score(k), nan=-np.inf)  # invalid ones never top
        top = np.argsort(-score, axis=1, kind="stable")[:, : self.k]
        out = np.zeros(score.shape, bool)
        np.put_along_axis(out, top, True, 1)
        return out

    def _horizons(self, k):
        """Call k's model steps per iteration."""
        return self.col.horizons(k)

    def _score_chart(self, k, plot):
        """Call k's score per iteration: best, elites' mean and median, no cursor."""
        score = self.col.score(k)
        elite = self._elite(k)
        img = np.full((self.y_legend - self.y_chart, SIZE, 3), 255, np.uint8)
        lo, hi = plot.ys
        ringed = "parents'" if self.dns else "elites'"
        _text(img, f"score by iteration: best, {ringed} mean, median", plot.y0 - 7, 0.38, MUTED)
        for v in (lo, (lo + hi) / 2, hi):  # gridlines, their values inside the plot
            y = int(np.floor(plot.py(v) + 0.5))
            img[y, LEFT : LEFT + PW] = _rgb(AXIS if v == lo else GRID)
            _text(img, f"{v:.3g}", min(y + 11, plot.y0 + plot.ph - 2) if v == hi else y - 2,
                  0.32, MUTED, LEFT + 2)
        x = np.arange(1, self.iters + 1)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an all-invalid iteration: NaN
            series = [(np.nanmedian(score, 1), MUTED_HEX),
                      (np.array([np.nanmean(s[e]) for s, e in zip(score, elite)]), RAMP_HEX),
                      (np.nanmax(score, 1), INK_HEX)]
        h = self._horizons(k)
        for it in np.flatnonzero(np.diff(h)):  # a horizon change: a dashed line between
            cx = int(round((plot.col(it + 1) + plot.col(it + 2)) / 2))
            img[plot.y0 : plot.y0 + plot.ph : 4, cx] = _rgb(MUTED_HEX)
            img[plot.y0 + 1 : plot.y0 + plot.ph : 4, cx] = _rgb(MUTED_HEX)
        for v, colour in series:
            plot.line(img, x, v, _rgb(colour))
        plot.xticks(img, list(x))
        return img

    def _iteration_frames(self, lo, hi):
        """Per call: each iteration's candidates held self.hold frames; the call's candidates
        pooled with the returned plan, held; then the row's executed env steps."""
        col, fs, t = self.col, self.fs, self.col.t
        shown = None
        for f in range(lo, hi):
            c, u = divmod(f, self.per_call)
            i = self.calls[c]
            k = int(col.cem[i])
            if shown != c:
                shown = c
                score = col.score(k)
                rank = col.rank(k)
                fin = score[np.isfinite(score)]
                pad = max(1e-6, 0.05 * (fin.max() - fin.min()))
                ys = float(fin.min() - pad), float(fin.max() + pad)
                plot = _Plot(TOP, PH_SCORE, (1, max(self.iters, 2)), ys)
                base = self.base.copy()
                base[self.y_chart : self.y_legend] = self._score_chart(k, plot)
                agent = t["states"][i, 0, :2]
                img = col.render(i, t["states"][i, 0])
                elite, horizon = self._elite(k), self._horizons(k)
                cache = {}
            it = u // self.hold
            if it < self.iters:  # one iteration's candidates
                if it not in cache:
                    pos, sc = t["cem_pos"][k][it : it + 1], col.score(k)[it : it + 1]
                    r = rank[it : it + 1]
                    panel = _draw(img, _layer(pos, sc, agent, r), None, agent, None, fs=fs)
                    _mark_iteration(panel, t["cem_pos"][k][it], elite[it], agent)
                    cache[it] = self._sources(panel, k) if it == 0 else panel
                panel = cache[it]
                h = int(horizon[it])
                header = (f"{col.env_cfg.name}, loop step {int(t['step'][i])}: CEM call",
                          f"iter {it + 1}/{self.iters}, horizon {h} model steps "
                          f"({h * fs} env)")
                x = it + 1
            elif it == self.iters:  # all pooled, with the plan returned
                if "pooled" not in cache:
                    pos, sc = t["cem_pos"][k], col.score(k)
                    path = t["cem_plan_path"][k]
                    cache["pooled"] = self._sources(_draw(
                        img, _layer(pos, sc, agent, rank), path, agent, None, fs=fs), k)
                panel = cache["pooled"]
                header = (f"{col.env_cfg.name}, loop step {int(t['step'][i])}: CEM call",
                          f"all {self.iters} iterations pooled, the returned plan")
                x = self.iters
            else:  # the executed model step, env step by env step
                j = u - (self.iters + 1) * self.hold + 1  # the state after env step j
                env_img = col.render(i, t["states"][i, j])
                path = t["cem_plan_path"][k]
                panel = _draw(env_img, None, path, agent, None, fs=fs)
                header = (f"{col.env_cfg.name}, loop step {int(t['step'][i])}: executed",
                          f"env step {j}/{fs} of the plan's first model step")
                x = self.iters
            frame = base.copy()
            _text(frame, header[0], 16, 0.45)
            _text(frame, header[1], 33, 0.4, MUTED)
            frame[HEADER : self.y_panels] = self._title(i, False)
            frame[self.y_panels : self.y_chart] = panel
            plot.cursor(frame[self.y_chart : self.y_legend], x, 0)
            yield frame

    def _run_frames(self, lo, hi):
        col, fs = self.col, self.fs
        L0, L1 = self.a.steps
        i0 = int(np.searchsorted(col.t["step"], L0))  # the row of L0
        if not np.array_equal(col.t["step"][i0 : i0 + L1 - L0 + 1], np.arange(L0, L1 + 1)):
            raise ValueError(f"the run lacks a loop step of {L0}-{L1}")
        base, plots = self.base.copy(), []
        if self.a.chart == "contact":
            n = len(self.objects)
            ph = CHART_PH[n]
            plots = [_Plot(TOP + k * (ph + GAP), ph, (L0, L1 + 1), (0, 1)) for k in range(n)]
            base[self.y_chart : self.y_legend] = self._contact_chart(i0, i0 + L1 - L0, plots)
        cache = {}  # the row's layers
        for f in range(lo, hi):
            L, j = divmod(f * self.a.stride, fs)
            if i0 + L not in cache:
                cache = {}
            header = col.env_cfg.name, f"loop step {L0 + L}, env step {j + 1}/{fs}"
            yield self._frame(base, header, i0 + L, j, L0 + L + j / fs, plots, cache)

    def _eval_frames(self, lo, hi):
        col, fs, S = self.col, self.fs, self.S
        header0 = f"{col.env_cfg.name}, checkpoint step {col.checkpoint}"
        shown = None  # the goal whose rows, picks and chart are at hand
        for f in range(lo, hi):
            g, s = divmod(f, self.slot)
            s *= self.a.stride
            if g != shown:
                shown, cache = g, {}
                r = np.flatnonzero(col.t["episode"] == col.episodes[g])
                last = [min(u // fs, len(r) - 1) for u in range(S + 1)]
                picks = [(r[k], min(u - fs * k, fs)) for u, k in enumerate(last)]  # (row, state)
                base, plots = self.base.copy(), []
                if self.a.chart == "distance":
                    shown_states = np.stack([col.t["states"][i, j] for i, j in picks])
                    dist = _distances(shown_states, col.t["goal"][r[0]], self.objects)
                    top = max(d.max() for k, d in dist.items() if not isinstance(k, tuple))
                    angles = [d for k, d in dist.items() if isinstance(k, tuple)]
                    y0, lat = TOP, None
                    if self.latents is not None:
                        lat = self._goal_latents(int(col.episodes[g]), picks, r, shown_states)
                        lat_plots = [_Plot(TOP + k * (PH_LATENT + GAP), PH_LATENT, (0, S),
                                           (0, _nice_top(v))) for k, v in enumerate(lat)]
                        y0 = TOP + 2 * (PH_LATENT + GAP)
                    plots = [_Plot(y0, PH_DIST, (0, S), (0, max(50.0, 50 * np.ceil(top / 50)))),
                             _Plot(y0 + PH_DIST + GAP, PH_ANGLE, (0, S), _angle_range(angles))]
                    base[self.y_chart : self.y_legend] = self._distance_chart(dist, plots)
                    if lat is not None:
                        self._latent_chart(base[self.y_chart : self.y_legend], lat, lat_plots)
                        plots = lat_plots + plots
                    end = fs * len(r)  # the episode's last state; past it, that state held
                    for plot in plots:  # faded past the end: not new observations
                        _fade(base[self.y_chart : self.y_legend], plot, end)
            goal_id = int(col.episodes[g])
            end = fs * len(r)
            step = f"env step {s}/{S}" if s <= end else f"env step {end} held ({s}/{S})"
            header = (header0, f"goal id {goal_id} ({g + 1}/{len(col.episodes)}), {step}")
            yield self._frame(base, header, *picks[s], s, plots, cache)


def _video_args(argv):
    p = argparse.ArgumentParser(prog="readout.py video",
                                description="A video of a run or an eval from its rows.")
    p.add_argument("out", help="the video: .mp4 or .gif")
    p.add_argument("input", help="<run dir | success .npz>[=<title>]")
    p.add_argument("--goal", action="store_true", help="the goal, its border, the reach count")
    p.add_argument("--cem", action="store_true", help="the CEM candidates and the plan")
    p.add_argument("--chart", choices=("contact", "distance"), help="the bottom row")
    p.add_argument("--steps", help="a run: the loop steps <first>-<last>")
    p.add_argument("--window", type=int, default=100, help="the contact chart's loop steps")
    p.add_argument("--stride", type=int, default=1, help="env steps a frame")
    p.add_argument("--scale", type=float, default=1.0, help="the output's size, of the full")
    p.add_argument("--part", default="0/1", help="<k>/<n>: the k-th of n frame ranges alone")
    p.add_argument("--fps", type=float, default=FPS, help="frames a second")
    p.add_argument("--goals", help="an eval: the goal ids (episodes) <id,id,...> alone, in order")
    p.add_argument("--iterations", action="store_true",
                   help="a run: each CEM call's iterations one by one, then its executed step")
    p.add_argument("--calls", help="with --iterations: the loop steps <L,L,...> whose calls to "
                   "show (default: the first, middle and last planned of --steps)")
    p.add_argument("--hold", type=float, default=1.0, help="with --iterations: s an iteration")
    p.add_argument("--latents", help="an eval with --chart distance: analysis/eval_latents.py's "
                   "file, two latent MSE plots above the distance plots")
    p.add_argument("--source", action="append", default=[],
                   help="a provenance line for the footer (tag, commit, job id), repeatable")
    return p.parse_args(argv)


def video(argv):
    """The video the arguments name (video's, past `video`), and the arguments."""
    a = _video_args(argv)
    if a.steps:
        a.steps = tuple(int(s) for s in a.steps.split("-"))
    a.goals = None if a.goals is None else [int(g) for g in a.goals.split(",")]
    col = _Column(a.input, steps=a.steps, goals=a.goals, window=a.window)
    if a.goals is not None and not col.eval:
        sys.exit("--goals: an eval's success file only")
    if a.latents and not (col.eval and a.chart == "distance"):
        sys.exit("--latents: an eval with --chart distance only")
    if a.iterations and (col.eval or not col.recorded):
        sys.exit("--iterations: a run with CEM's record only")
    if not a.steps and not col.eval:  # the run's loop steps
        a.steps = int(col.t["step"][0]), int(col.t["step"][-1])
    return _Video(col, a), a


def _scaled(frames, scale):
    """The frames resized by scale (area-averaged), each side rounded to even px for yuv420p."""
    for f in frames:
        h, w = f.shape[:2]
        size = 2 * round(w * scale / 2), 2 * round(h * scale / 2)
        yield f if size == (w, h) else cv2.resize(f, size, interpolation=cv2.INTER_AREA)


def _write(out, frames, fps=FPS):
    """Write the frames to out, by its extension: .gif, else an MP4, fps frames a second."""
    if out.endswith(".gif"):
        imgs = [Image.fromarray(f).quantize(COLORS, Image.Quantize.MEDIANCUT) for f in frames]
        imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=round(1000 / fps), loop=0,
                     optimize=True)
        return
    with imageio.get_writer(out, fps=fps, codec="libx264", quality=None, pixelformat="yuv420p",
                            macro_block_size=2,
                            ffmpeg_params=["-crf", str(CRF), "-movflags", "+faststart"]) as w:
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
    _write(a.out, _scaled(v.frames(lo, hi), a.scale), a.fps)
    print(f"{a.out}: frames {lo}-{hi - 1} of {v.n}")


def _angle_error(angle, goal):
    """The shortest arc from angle to goal, degrees, as the env's success check takes it."""
    return np.degrees(np.abs((goal - angle + np.pi) % (2 * np.pi) - np.pi))


def goal_distance(states, goal, shapes):
    """The distance from states (..., D) to goal (..., D) as the env's success check
    (PushTWrapper.eval_state) measures it, per object (shapes: the objects' shapes, in order):
    position, px, the norm of the agent's and the object's (x, y) errors together; angle, the
    shortest arc, degrees, NaN for a circle (the check leaves its angle out). Returns
    (position, angle), each (..., objects)."""
    st, goal = np.asarray(states, np.float64), np.asarray(goal, np.float64)
    position, angle = [], []
    for i, shape in enumerate(shapes):
        idx = [0, 1, 2 + 3 * i, 3 + 3 * i]
        position.append(np.linalg.norm(st[..., idx] - goal[..., idx], axis=-1))
        a = _angle_error(st[..., 4 + 3 * i], goal[..., 4 + 3 * i])
        angle.append(np.full_like(a, np.nan) if shape == "circle" else a)
    return np.stack(position, -1), np.stack(angle, -1)


def distances(path):
    """Per row of a run's trajectory (a run dir) or of an eval (a success file), its end state's
    goal_distance to its episode's goal, in its stage's world: (position, angle), each (rows,
    objects). A success file converted from an old eval, without rows: per goal, its
    final_state's, the goals from the environment's eval pairs of the file's stage."""
    t = load(path)
    env_cfg = OmegaConf.load(_run_dir(path) / ".hydra" / "config.yaml").environment
    if "episode" not in t:  # converted: final states, no rows
        s = int(t["ckpt_stage"])
        pairs = environment.load(env_cfg, "goals")["stages"][s]["eval"]
        goals = np.array([p["goal"] for p in pairs[: len(t["final_state"])]])
        states, stages = t["final_state"], np.full(len(goals), s)
    else:
        states, goals, stages = t["states"][:, -1], t["goal"], t["stage"]
    n = len(env_cfg.setup.objects)
    position, angle = np.full((len(states), n), np.nan), np.full((len(states), n), np.nan)
    for s in np.unique(stages):
        shapes = [o["shape"] for o in stage_world(env_cfg, int(s))["objects"]]
        m = stages == s
        position[m], angle[m] = goal_distance(states[m], goals[m], shapes)
    return position, angle


def _distance_main(argv):
    """Per goal of an eval (its last row, or a converted file's final state): success, then
    each object's position and angle error."""
    (path,) = argv
    t = load(path)
    position, angle = distances(path)
    rows = (np.arange(len(position)) if "episode" not in t else
            np.flatnonzero(np.append(t["episode"][1:] != t["episode"][:-1], True)))
    for g, i in enumerate(rows):
        errors = " ".join(f"object {k}: {p:.1f} px {a:.1f} deg"
                          for k, (p, a) in enumerate(zip(position[i], angle[i])))
        print(f"goal {g}: success {bool(t['success'][g])}, {errors}")


def main(argv):
    commands = {"figure": lambda a: figure(a[0], a[1:]), "video": _video_main,
                "distance": _distance_main}
    if not argv or argv[0] not in commands:
        sys.exit(f"usage: readout.py {{{'|'.join(commands)}}} ...; see its docstring")
    commands[argv[0]](argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
