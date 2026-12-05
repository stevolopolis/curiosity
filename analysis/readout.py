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
   axis, so stitch puts videos side by side in sync:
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
   - the env: with --cem two panels, the row's CEM candidates (its cem_* fields) drawn in
     ascending score rank over the frame, coloured by their percentile in the call: their end
     dots, then their paths through the model steps' ends; each panel with the plan's marks (the
     executed model step thick, the rest thin, a ring at its end). A row CEM did not plan shows
     the agent's path over the next frameskip ** 2 env steps instead, drawn as a plan, labelled
     in a run that planned elsewhere. A table without cem_* (record_trajectory off, or a run
     converted without planned) has no CEM to draw: every row shows its executed path, and
     nothing says whether CEM planned it. Without --cem, one panel: the env;
   - with --goal, the goal in each panel (orange outlines and agent ring), and a green border
     from the end of the episode's first row that reached it to the episode's end;
   - a red border for KICK_STEPS env steps after each kick (a run's kicks);
   - the chart, with a cursor at the frame: --chart contact (runs), per object, the share of env
     steps the agent touches it over the trailing --window loop steps; --chart distance (evals),
     the distance to the goal over the goal's slot: the agent's and each object's (x, y), px, on
     one plot, and each object's angle but a circle's, degrees, shortest arc, on another, its
     range the goal's angles, min to max, padded;
   - a legend, stacked to the video's width.
   The output follows the extension: .mp4 (H.264, CRF 28, yuv420p) or .gif, FPS frames a
   second. --part <k>/<n> writes the k-th of n near-equal frame ranges alone, for parallel jobs;
   ffmpeg's concat demuxer joins the parts' MP4s.

3. distance: per eval goal, its final state against the goal, as the env's success check
   (PushTWrapper.eval_state) measures it: per object, the position error, px, of the agent's and
   the object's (x, y) together, and the angle error, degrees (a circle's left out). The
   function distances gives it per row of a run's trajectory too (each row's end state against
   its episode's goal).

4. stitch: images (.png) into one image, or videos (.mp4 or .gif) into one grid video, --cols
   per row, in argument order; a cell is as large as the largest input, a short video holds its
   last frame, and a missing input (no such file) is a blank cell.

usage (repo root, ts env):
  python analysis/readout.py figure <out> [<policy>:<env>=<run dir> ...]
      [released:<env>=<dir> ...] [oracle:<env>=<dir> ...] [pending:<env>=<note> ...]
  python analysis/readout.py video <out .mp4|.gif> <run dir | success .npz>[=<title>]
      [--goal] [--cem] [--chart contact|distance] [--steps <first>-<last>]
      [--window <loop steps>] [--stride <env steps>] [--scale <x>] [--part <k>/<n>]
  python analysis/readout.py distance <success .npz>
  python analysis/readout.py stitch <out .png|.mp4|.gif> <in> [...] [--cols <n>]
"""

import argparse
import sys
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

FPS, CRF, COLORS = 25, 28, 64  # frames a second; the MP4's quality; the GIF's palette size
SIZE = 320  # px, a panel's side and a chart's width
ARENA_PX = 512  # px; the env draws at this size, then resizes to its render_size
HEADER, TITLE = 40, 24  # px, the strips' heights: the header's two lines, the title
LEFT, RIGHT, TOP, BOTTOM, GAP = 34, 14, 20, 22, 26  # px, a chart's margins; GAP between plots
PW = SIZE - LEFT - RIGHT  # px, a plot's width
CHART_PH = {1: 98, 2: 70}  # px, a contact plot's height by the env's object count
PH_DIST, PH_ANGLE = 80, 44  # px, the distance and angle plots' heights
INK, MUTED, HALO, ORANGE = (11, 11, 11), (82, 81, 78), (255, 255, 255), (235, 104, 52)
GREEN, RED, BORDER = (0, 160, 60), (220, 30, 30), 4  # the reached goal's, a kick's border; px
LINES = {"agent": "#2a78d6", 0: "#e34948", 1: "#6250d6"}  # the distance lines, by object
RAMP = np.array([[253, 226, 207], [248, 172, 128], [244, 114, 48], [196, 74, 14],
                 [122, 40, 4]], np.float64)  # the candidates' one-hue ramp, light to dark (RGB)
RADIUS, OPACITY = 2.0 * SIZE / 448, 0.85  # px, a dot's radius; its opacity at its centre
LINE_OPACITY = 0.25  # a candidate path's opacity, a 1-px AA line
KICK_STEPS = 25  # env steps a kick's border shows
NO_CALL = "no CEM call yet: executed path"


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
    """The policy's ORDER entry: itself, or a refinement's (<parent>_<variant>) parent."""
    return policy if policy in ORDER else policy.rsplit("_", 1)[0]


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


def _stamp():
    """A dot's coverage (k, k) in [0, 1], centred on the middle pixel: a disc drawn with
    cv2.LINE_AA at 8x and area-averaged down (cv2's AA disc at r ~ 2 px is lopsided)."""
    k = 2 * int(np.ceil(RADIUS)) + 3
    img = np.zeros((8 * k, 8 * k), np.uint8)
    c = int(round((8 * k / 2 - 0.5) * 16))
    cv2.circle(img, (c, c), int(round(RADIUS * 8 * 16)), 255, -1, cv2.LINE_AA, 4)
    return cv2.resize(img / 255.0, (k, k), interpolation=cv2.INTER_AREA)


def _layer(pos, score, agent, kind):
    """A CEM call's candidates (pos (iters, samples, T, 2) px, score (iters, samples)) as a layer
    (SIZE, SIZE, 4) for the frame: colour, then transmittance. In ascending score rank, ties by
    index, so the best lie on top; each coloured by its percentile in the call. dots: a dot at
    each candidate's end; paths: a polyline from the agent through each model step's end. A
    candidate wholly off the panel, or not finite, is skipped: the eval plans without the arena
    clip, so its candidates can land far outside."""
    r = (rankdata(score.ravel()) / score.size).ravel()
    order = np.argsort(r, kind="stable")
    colours = np.c_[_ramp(r[order]), np.zeros(len(order))]
    ends = pos.reshape(-1, *pos.shape[-2:]).astype(np.float64)[order]
    finite = np.isfinite(ends).all((1, 2))
    if kind == "paths":
        ends = np.concatenate([np.broadcast_to(agent, (len(ends), 1, 2)), ends], 1)
    with np.errstate(invalid="ignore"):
        pts = np.round(ends * (SIZE / ARENA_PX)).astype(np.int32)
    img = np.zeros((SIZE, SIZE, 4))
    img[..., 3] = 1
    if kind == "dots":
        stamp = _stamp()
        h = len(stamp) // 2
        for (x, y), c, ok in zip(pts[:, -1], colours, finite):
            y0, y1 = max(y - h, 0), min(y + h + 1, SIZE)
            x0, x1 = max(x - h, 0), min(x + h + 1, SIZE)
            if ok and y1 > y0 and x1 > x0:
                a = OPACITY * stamp[y0 - y + h : y1 - y + h, x0 - x + h : x1 - x + h, None]
                img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + c * a
        return img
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
        self.env_cfg, self.policy, self.seed = cfg.environment, cfg.policy.name, cfg.seed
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


def _mark(img, mark, x, y):
    """A legend label's mark drawn at x on the line of baseline y; the x after it."""
    if mark == "scale":  # the candidates' colour scale, 0 to 100
        _text(img, "0", y, 0.36, MUTED, x)
        x += 10
        bar = 255 * (1 - OPACITY) + _ramp(np.linspace(0, 1, 60)) * OPACITY
        img[y - 9 : y - 1, x : x + 60] = np.round(bar)[None].astype(np.uint8)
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
    if mark is not None:  # a distance series' line
        img[y - 5 : y - 3, x : x + 18] = _rgb(LINES[mark])
        return x + 22
    return x


class _Video:
    """One run's or one eval's video: its layout, its fixed strips and its frames."""

    def __init__(self, col, args):
        self.col, self.a, self.fs = col, args, col.fs
        first = 0 if col.eval else int(np.searchsorted(col.t["step"], args.steps[0]))
        stage_ = int(col.t["stage"][first])  # the shapes the charts name: the first frame's
        self.objects = [o["shape"] for o in stage_world(col.env_cfg, stage_)["objects"]]
        self.y_panels = HEADER + TITLE
        self.y_chart = self.y_panels + (2 if args.cem else 1) * SIZE
        chart, n = 0, len(self.objects)
        if args.chart == "contact":
            chart = TOP + n * CHART_PH[n] + (n - 1) * GAP + BOTTOM
        elif args.chart == "distance":
            chart = TOP + PH_DIST + GAP + PH_ANGLE + BOTTOM
        self.y_legend = self.y_chart + chart
        self.rows = self._legend_rows()
        height = self.y_legend + (6 + 16 * len(self.rows) if self.rows else 0)
        self.base = np.full((height + height % 2, SIZE, 3), 255, np.uint8)  # even, for yuv420p
        self._legend(self.base[self.y_legend :])
        if col.eval:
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
        if a.cem:
            rows += [[("scale", "dot: its score percentile in the call")],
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

    def _panels(self, i, img, cache):
        """The panels at row i's frame img: with --cem, the candidates' dots and paths (the
        row's layers drawn once, kept in cache) or the executed path; else the env."""
        col = self.col
        goal = col.goal_shapes(i) if self.a.goal else None
        if not self.a.cem:
            return [_draw(img, None, None, None, goal)]
        if i not in cache:
            agent = col.t["states"][i, 0, :2]
            if col.recorded and col.planned[i]:
                k = col.cem[i]
                pos, score = col.t["cem_pos"][k], col.t["cem_score"][k]
                cache[i] = (_layer(pos, score, agent, "dots"), _layer(pos, score, agent, "paths"),
                            col.t["cem_plan_path"][k], agent)
            else:
                cache[i] = None, None, col.executed(i), agent
        dots, paths, path, agent = cache[i]
        top = _draw(img, dots, path, agent, goal)
        if dots is None:
            if col.recorded and col.planned.any():
                _text(top, NO_CALL, 18, 0.4, MUTED, 8)
            return [top, top]
        return [top, _draw(img, paths, path, agent, goal)]

    def _frame(self, base, header, i, j, x, plots, cache):
        """The frame of row i's state j (j = frameskip: the row's end), the cursor at x."""
        col, frame = self.col, base.copy()
        _text(frame, header[0], 16, 0.45)
        _text(frame, header[1], 33, 0.4, MUTED)
        img = col.render(i, col.t["states"][i, j])
        for k, panel in enumerate(self._panels(i, img, cache)):
            y0 = self.y_panels + k * SIZE
            frame[y0 : y0 + SIZE] = panel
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
        return self._eval_frames(lo, hi) if self.col.eval else self._run_frames(lo, hi)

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
                    dist = _distances(np.stack([col.t["states"][i, j] for i, j in picks]),
                                      col.t["goal"][r[0]], self.objects)
                    top = max(d.max() for k, d in dist.items() if not isinstance(k, tuple))
                    angles = [d for k, d in dist.items() if isinstance(k, tuple)]
                    plots = [_Plot(TOP, PH_DIST, (0, S), (0, max(50.0, 50 * np.ceil(top / 50)))),
                             _Plot(TOP + PH_DIST + GAP, PH_ANGLE, (0, S), _angle_range(angles))]
                    base[self.y_chart : self.y_legend] = self._distance_chart(dist, plots)
            header = header0, f"goal {g + 1}/{len(col.episodes)}, env step {s}/{S}"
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


def _write(out, frames):
    """Write the frames to out, by its extension: .gif, else an MP4."""
    if out.endswith(".gif"):
        imgs = [Image.fromarray(f).quantize(COLORS, Image.Quantize.MEDIANCUT) for f in frames]
        imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=1000 // FPS, loop=0,
                     optimize=True)
        return
    with imageio.get_writer(out, fps=FPS, codec="libx264", quality=None, pixelformat="yuv420p",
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
    _write(a.out, _scaled(v.frames(lo, hi), a.scale))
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


def _cell(frame, h, w):
    """frame centred in an h x w cell on white; none: a blank cell."""
    cell = np.full((h, w, 3), 255, np.uint8)
    if frame is not None:
        y, x = (h - frame.shape[0]) // 2, (w - frame.shape[1]) // 2
        cell[y : y + frame.shape[0], x : x + frame.shape[1]] = frame
    return cell


def _sheet(cells, cols):
    """The cells, all one size, in rows of cols, in order; blank cells fill the last row."""
    cells = cells + [np.full_like(cells[0], 255)] * (-len(cells) % cols)
    return np.concatenate([np.concatenate(cells[r : r + cols], 1)
                           for r in range(0, len(cells), cols)], 0)


def stitch_images(paths, out, cols):
    """The images at paths into one, cols per row in order, each centred in a cell as large as
    the largest, on white; a missing one (no such file) a blank cell."""
    imgs = [np.asarray(Image.open(p).convert("RGB")) if Path(p).is_file() else None
            for p in paths]
    h, w = (max(i.shape[k] for i in imgs if i is not None) for k in (0, 1))
    Image.fromarray(_sheet([_cell(i, h, w) for i in imgs], cols)).save(out)


def _grid(videos, cols):
    """The videos (iterables of frames; None: missing) as one grid video's frames, cols per row
    in order, each centred in a cell as large as the largest, on white: a video that ends first
    holds its last frame, a missing one is a blank cell."""
    iters = [None if v is None else iter(v) for v in videos]
    last = [None if it is None else next(it, None) for it in iters]
    last = [None if f is None else np.asarray(f)[..., :3] for f in last]
    h, w = (max(f.shape[k] for f in last if f is not None) for k in (0, 1))
    fresh = True
    while fresh:
        yield _sheet([_cell(f, h, w) for f in last], cols)
        fresh = False
        for k, it in enumerate(iters):
            frame = None if it is None else next(it, None)
            if frame is not None:
                last[k], fresh = np.asarray(frame)[..., :3], True


def stitch_videos(paths, out, cols):
    """The videos at paths into one grid video at FPS (_grid); a missing one (no such file) a
    blank cell."""
    readers = [imageio.get_reader(p) if Path(p).is_file() else None for p in paths]
    try:
        _write(out, _grid(readers, cols))
    finally:
        for r in readers:
            if r is not None:
                r.close()


def _stitch_main(argv):
    p = argparse.ArgumentParser(prog="readout.py stitch",
                                description="Images or videos into one, in a grid.")
    p.add_argument("out", help="the result: .png, .mp4 or .gif")
    p.add_argument("inputs", nargs="+", help="images (.png) or videos (.mp4, .gif)")
    p.add_argument("--cols", type=int, default=0, help="cells per row; 0: all in one row")
    a = p.parse_args(argv)
    cols = a.cols or len(a.inputs)
    missing = [i for i in a.inputs if not Path(i).is_file()]
    if len(missing) == len(a.inputs):
        sys.exit("no input exists")
    for i in missing:
        print(f"{i}: no such file, a blank cell")
    if a.out.endswith(".png"):
        stitch_images(a.inputs, a.out, cols)
    else:
        stitch_videos(a.inputs, a.out, cols)
    print(f"wrote {a.out}")


def main(argv):
    commands = {"figure": lambda a: figure(a[0], a[1:]), "video": _video_main,
                "distance": _distance_main, "stitch": _stitch_main}
    if not argv or argv[0] not in commands:
        sys.exit(f"usage: readout.py {{{'|'.join(commands)}}} ...; see its docstring")
    commands[argv[0]](argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
