"""The environment suite's figure, `<out>.png`: a column per environment, a curve per policy
against the step, in six rows:
1. MPC success: the successes of each checkpoint's stage's eval goals;
2. held-out visual prediction error (`z_visual_loss`, log) on the current stage's held-out
   segments, from the held-out file the runs' config names (`environment.heldout`, above the
   panel);
3. and 4. the agent's movement per env step, in pixels: per window, the mean and the std (ddof=0)
   of ‖Δ(x, y)‖, the Euclidean distance the agent moves in an env step. (x, y) is its position in
   stream.jsonl's states (state[:2]; a target's record holds its start state, then one per env
   step), never the commanded actions, which the env's PD control covers only in part;
5. and 6. the agent's contact ratio with object 1 and with object 2 (the objects as the
   environment lists them, named above the panels): per window, the fraction of its env steps
   in which the agent touches the object. An env step touches object k when stream.jsonl's
   agent_contacts[k] > 0: the env counted a contact point between the agent and object k in one
   of the step's physics substeps. An environment of one object leaves row 6 blank.

Rows 1-2 have a point per checkpoint. Rows 3-6 have a point per window of WINDOW (100) loop
steps that the stream has played, at the window's last step (100, 200, ...). The stream is one
continuous run of env steps, FRAMESKIP per loop step, so a window is the env steps of its loop
steps (500); a target's record that crosses a window's end splits there. A run's stream.jsonl is
read beside its heldout.jsonl (a re-score copy links its run's).

Each checkpoint counts on the stage current at its step, so a curve breaks at each world change
(dashed, vertical). A window counts on the stage its last loop step plays in: the window that
ends at a change played the old stage, while the checkpoint at the change scores the new one.
The suite's changes (e.g. 2500, 5000, 7500 of 10,000 steps) fall on window ends, so no window
plays two stages. Each curve's last value is labelled at its end, in row 1 with its seed count n,
e.g. 54 (n=3).

Several dirs of one <policy>:<env> are seeds of one curve: the line is their mean, in a band
from their min to their max (light, in the curve's colour; none for one seed), at each point of
every row. The seeds must share their steps, so give only finished runs.

A dotted line per stage marks the released model on that stage, from every run's step 0 (the
held-out rows score every stage) and from `released:<env>=<dir>`: a run dir of the released
model, its config, its success rows each on its stage (e.g. a :base copy, launch eval.sbatch's
<policy>:base) and, if there, its step-0 held-out row. A dashed line per stage marks the oracle's
success from `oracle:<env>=<dir>`, a dir of oracle_eval_hanqi.py's results (#46): stage<s>.json
per stage (future_kicks=known), the eval's MPC on the stage's eval goals with the simulator as
the model. A legend above each panel of rows 1 and 2 gives these levels, a value per stage. An
environment may have released and oracle dirs alone, before any policy runs.
`pending:<env>=<note>` draws an empty column saying the note. A policy keeps its colour in every
figure (ORDER), a solid line; a refinement, <parent>_<variant> (e.g. novelty_recent), takes
its parent's, dashed. Curves draw lines alone, without markers, save a stage's lone point (e.g. a
run with its step-0 held-out row alone), which a small marker keeps visible, hollow for a
refinement. Columns and curves follow the arguments' order; one legend below the panels names
them all, as lines.

usage (repo root, ts env): python analysis/suite_figures.py <out>
  [<policy>:<env>=<run dir> ...] [released:<env>=<dir> ...] [oracle:<env>=<dir> ...]
  [pending:<env>=<note> ...]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from omegaconf import OmegaConf

from analysis.behaviour import AXIS, CATEGORICAL, FRAMESKIP, GRID, INK, MUTED, SURFACE
from online.environment import stage, stage_world
from online.success import read_successes

ORDER = ["contact", "prederror", "disagree_ensemble", "novelty", "goal", "empowerment",
         "progress", "infogain"]  # a policy's colour: CATEGORICAL at its index, in every figure
METRICS = {"success": "MPC success\n(successes of {n} eval goals)",
           "heldout": "held-out visual prediction error\n(z_visual_loss, log)",
           "movement_mean": "agent movement per env step, mean\n(pixels, ‖Δ(x, y)‖)",
           "movement_std": "agent movement per env step, std\n(pixels, ‖Δ(x, y)‖)",
           "contact1": "contact ratio, object 1\n(env steps touching it, per window)",
           "contact2": "contact ratio, object 2\n(env steps touching it, per window)"}
FORMATS = {"success": "{:.0f}", "heldout": "{:.3g}", "movement_mean": "{:.1f}",
           "movement_std": "{:.1f}", "contact1": "{:.2f}", "contact2": "{:.2f}"}
LEVELS = {"released": ("released model (step 0)", dict(color=MUTED, lw=0.75, ls=(0, (1, 2)))),
          "oracle": ("oracle: the eval's MPC with the simulator as the model",
                     dict(color=INK, lw=0.6, ls=(0, (5, 3))))}  # a level's legend label, style
WINDOW = 100  # loop steps per point of the movement and contact rows


def curves(run_dir):
    """A run's points per stage, {metric: {stage: ([step], [value])}}, and the released model's
    level per stage, {metric: {stage: value}}: every stage's held-out loss at step 0, and step
    0's success on stage 0's goals."""
    run_dir = Path(run_dir)
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    held = [json.loads(line) for line in open(run_dir / "heldout.jsonl")]
    succ = read_successes(run_dir)
    points = {metric: {} for metric in METRICS}
    for step, row in succ.items():
        steps, values = points["success"].setdefault(row["stage"], ([], []))
        steps.append(step)
        values.append(sum(row["successes"]))
    for row in held:
        s = stage(cfg.environment.curriculum, row["step"], cfg.steps)
        steps, values = points["heldout"].setdefault(s, ([], []))
        steps.append(row["step"])
        values.append(row["loss"][f"stage{s}"]["z_visual_loss"])
    for step, touch, move in _windows(run_dir):
        s = stage(cfg.environment.curriculum, step - 1, cfg.steps)  # loop step k plays at k - 1
        window = {"movement_mean": move.mean(), "movement_std": move.std()}  # std: ddof=0
        window |= dict(zip(("contact1", "contact2"), touch.mean(0).tolist()))
        for metric, value in window.items():
            steps, values = points[metric].setdefault(s, ([], []))
            steps.append(step)
            values.append(value)
    assert held[0]["step"] == 0, run_dir
    return points, _levels({0: succ[0]} if 0 in succ else {}, held[0])


def _windows(run_dir):
    """Per window of WINDOW loop steps that the stream has played, (step, touch, move) over its
    env steps, step its last loop step: whether the agent touches each object, (env steps,
    objects), and the distance it moves, px, (env steps,)."""
    stream = (run_dir / "heldout.jsonl").resolve().parent / "stream.jsonl"
    rows = [json.loads(line) for line in open(stream) if line.endswith("\n")]  # not one in writing
    if not rows:  # no target done yet
        return []
    touch = np.concatenate([row["agent_contacts"] for row in rows]) > 0  # (env steps, objects)
    xy = [np.asarray(row["states"])[:, :2] for row in rows]  # the agent's, start state first
    move = np.concatenate([np.linalg.norm(np.diff(p, axis=0), axis=1) for p in xy])
    last = rows[-1]["steps"][1]
    assert rows[0]["steps"][0] == 1 and len(touch) == len(move) == last * FRAMESKIP, stream
    ends = range(0, last + 1, WINDOW)  # the windows' bounds, loop steps
    return [(k, touch[prev * FRAMESKIP:k * FRAMESKIP], move[prev * FRAMESKIP:k * FRAMESKIP])
            for prev, k in zip(ends, ends[1:])]


def released(path):
    """A released model's dir: its level per stage, {metric: {stage: value}}, from its success
    rows (each on its stage) and its step-0 held-out row, if it has one."""
    path = Path(path)
    held = path / "heldout.jsonl"
    row = json.loads(held.open().readline()) if held.exists() else None
    assert row is None or row["step"] == 0, held
    return _levels(read_successes(path), row)


def oracle(path, env):
    """oracle_eval_hanqi.py's results for environment env: per stage, its stage<s>.json's
    successes (stage<s>-kicks_unknown.json is left out)."""
    files = [p for p in Path(path).glob("stage*.json") if p.stem[5:].isdigit()]
    rows = [json.loads(p.read_text()) for p in files]
    assert all(row["environment"] == env for row in rows), f"{path}: not {env}'s oracle"
    return {row["stage"]: row["successes"] for row in rows}


def _levels(success_rows, heldout_row):
    levels = {"success": {r["stage"]: sum(r["successes"]) for r in success_rows.values()},
              "heldout": {}}
    if heldout_row is not None:  # step 0 scores every stage's segments
        levels["heldout"] = {int(k[5:]): v["z_visual_loss"]
                             for k, v in heldout_row["loss"].items()}
    return levels


def _style(ax, steps):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_xlim(-steps / 40, steps * 9 / 8)  # room right of the last point for its label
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
                  frameon=False, fontsize=7, labelcolor=INK, borderaxespad=0.2, handlelength=2.4)
    for at, change in changes:
        ax.axvline(at, color=AXIS, lw=1, ls="--", zorder=0)
        ax.annotate(change, (at, 1), xycoords=("data", "axes fraction"), xytext=(3, -10),
                    textcoords="offset points", fontsize=7, color=MUTED)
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


def main():
    out, envs, ns = sys.argv[1], {}, set()
    for arg in sys.argv[2:]:
        key, _, value = arg.partition("=")
        kind, _, name = key.partition(":")
        env = envs.setdefault(name, {"runs": {}, "levels": {"success": {}, "heldout": {}},
                                     "oracle": {}, "cfg": None, "note": None})
        if kind == "pending":
            env["note"] = value
            continue
        if kind == "oracle":
            successes = oracle(value, name)
            env["oracle"] |= {s: sum(v) for s, v in successes.items()}
            ns |= {len(v) for v in successes.values()}
            continue
        assert kind == "released" or _parent(kind) in ORDER, f"{kind}: add it to ORDER"
        if kind == "released":
            levels = released(value)
        else:
            points, levels = curves(value)
            env["runs"].setdefault(kind, []).append(points)  # group a policy's seeds
        for metric, level in levels.items():
            env["levels"][metric] |= level
        cfg = OmegaConf.load(Path(value) / ".hydra" / "config.yaml")
        env["cfg"] = env["cfg"] or cfg
        assert cfg.environment.get("heldout") == env["cfg"].environment.get("heldout"), (
            f"{value}: another held-out file than {name}'s first dir")
        ns |= {len(row["successes"]) for row in read_successes(value).values()}
    assert len(ns) == 1, f"the success rows and oracles score different numbers of goals: {ns}"
    (n,) = ns
    fig, axes = plt.subplots(len(METRICS), len(envs), figsize=(4.6 * len(envs), 3 * len(METRICS)),
                             squeeze=False, layout="constrained")
    fig.set_facecolor(SURFACE)
    ylabels, ends = {}, []  # each row's first drawn panel; each panel's curve ends
    for col, (name, env) in zip(axes.T, envs.items()):
        col[0].set_title(name, color=INK, fontsize=10, loc="left", pad=16)
        if env["note"] is not None:  # nothing to draw yet
            for ax in col:
                ax.set_axis_off()
            col[0].text(0.5, 0.5, env["note"], transform=col[0].transAxes, ha="center",
                        va="center", fontsize=9, color=MUTED)
            continue
        cfg, bottom = env["cfg"], None
        assert cfg is not None, f"{name}: no run or released dir to draw on"
        n_objects = len(cfg.environment.setup.objects)
        runs = [(policy, _seeds(seeds), len(seeds)) for policy, seeds in env["runs"].items()]
        for ax, metric in zip(col, METRICS):
            if metric == "contact2" and n_objects < 2:
                ax.set_axis_off()
                ax.text(0.5, 0.5, "one object: no object 2", transform=ax.transAxes,
                        ha="center", va="center", fontsize=9, color=MUTED)
                continue
            levels = {"released": env["levels"][metric]} if metric in env["levels"] else {}
            if metric == "success":
                levels["oracle"] = env["oracle"]
            ends.append((ax, metric, _panel(ax, metric, runs, levels, cfg)))
            if metric == "heldout" and cfg.environment.get("heldout"):
                ax.set_title(f"on {cfg.environment.heldout}", color=MUTED, fontsize=7.5,
                             loc="left", pad=16)
            elif metric.startswith("contact"):
                k = int(metric[-1])  # the object's number
                ax.set_title(f"object {k}: {_objects(cfg, k - 1)}", color=MUTED, fontsize=7.5,
                             loc="left", pad=4)
            ylabels.setdefault(metric, ax)
            bottom = ax
        bottom.set_xlabel("step", color=MUTED, fontsize=9)
    for metric, ax in ylabels.items():
        ax.set_ylabel(METRICS[metric].format(n=n), color=INK, fontsize=9)
    legend = {}  # one shared legend below the panels, each label once
    for ax in axes.flat:
        legend |= dict(zip(*ax.get_legend_handles_labels()[::-1]))
    shared = fig.legend(legend.values(), legend.keys(), loc="upper center",
                        bbox_to_anchor=(0.5, 0), ncol=len(legend), frameon=False, fontsize=8,
                        labelcolor=INK)
    for line in shared.get_lines():  # lines alone, a lone point's marker left out
        line.set_marker("None")
    fig.draw_without_rendering()  # lay the panels out, then place the end labels in points
    for ax, metric, curve_ends in ends:
        _label_ends(ax, curve_ends)
    fig.savefig(f"{out}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.png")


if __name__ == "__main__":
    main()
