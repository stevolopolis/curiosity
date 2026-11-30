"""The environment suite's two figures, a panel per environment and a curve per policy against
the step:
- `<out>-success.png`: MPC success, the successes of each checkpoint's stage's eval goals;
- `<out>-heldout.png`: the held-out visual prediction error (`z_visual_loss`) on the current
  stage's held-out segments, log scale.

Each checkpoint counts on the stage current at its step, so a curve breaks at each world change
(dashed). A grey segment per stage marks the released model on that stage, from every run's step
0 (the held-out rows score every stage) and from `released:<env>=<dir>`: a run dir of the
released model, its config, its success rows each on its stage (e.g. a :base copy, launch
eval.sbatch's <policy>:base) and, if there, its step-0 held-out row. An environment may have
released dirs alone, before any policy runs. `pending:<env>=<note>` draws an empty panel saying
the note. A policy keeps its colour in every figure (ORDER); a refinement, <parent>_<variant>
(e.g. novelty_recent), takes its parent's, dashed with hollow markers. Panels and curves follow
the arguments' order; one legend below the panels names them all.

usage (repo root, ts env): python analysis/suite_figures.py <out prefix>
  [<policy>:<env>=<run dir> ...] [released:<env>=<dir> ...] [pending:<env>=<note> ...]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
from omegaconf import OmegaConf

from analysis.behaviour import AXIS, CATEGORICAL, GRID, INK, MUTED, SURFACE
from online.environment import stage
from online.success import read_successes

ORDER = ["contact", "prederror", "disagree_ensemble", "novelty", "goal", "empowerment",
         "progress", "infogain"]  # a policy's colour: CATEGORICAL at its index, in every figure
METRICS = {"success": "MPC success (successes of {n} eval goals)",
           "heldout": "held-out visual prediction error (z_visual_loss, log)"}


def curves(run_dir):
    """A run's points per stage, {metric: {stage: ([step], [value])}}, and the released model's
    level per stage, {metric: {stage: value}}: every stage's held-out loss at step 0, and step
    0's success on stage 0's goals."""
    run_dir = Path(run_dir)
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    held = [json.loads(line) for line in open(run_dir / "heldout.jsonl")]
    succ = read_successes(run_dir)
    points = {"success": {}, "heldout": {}}
    for step, row in succ.items():
        steps, values = points["success"].setdefault(row["stage"], ([], []))
        steps.append(step)
        values.append(sum(row["successes"]))
    for row in held:
        s = stage(cfg.environment.curriculum, row["step"], cfg.steps)
        steps, values = points["heldout"].setdefault(s, ([], []))
        steps.append(row["step"])
        values.append(row["loss"][f"stage{s}"]["z_visual_loss"])
    assert held[0]["step"] == 0, run_dir
    return points, _levels({0: succ[0]} if 0 in succ else {}, held[0])


def released(path):
    """A released model's dir: its level per stage, {metric: {stage: value}}, from its success
    rows (each on its stage) and its step-0 held-out row, if it has one."""
    path = Path(path)
    held = path / "heldout.jsonl"
    row = json.loads(held.open().readline()) if held.exists() else None
    assert row is None or row["step"] == 0, held
    return _levels(read_successes(path), row)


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
    ax.set_xlim(-steps / 40, steps * 41 / 40)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(steps / 4))
    ax.set_xlabel("step", color=MUTED, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _panel(ax, metric, runs, levels, cfg):
    """One environment's panel: its policies' curves and the released model's levels."""
    steps = cfg.steps
    changes = [(c.at * steps, c.change) for c in cfg.environment.curriculum]
    bounds = [0] + [at for at, _ in changes] + [steps]
    for policy, points in runs:
        color, child = CATEGORICAL[ORDER.index(_parent(policy))], policy not in ORDER
        for s, (x, y) in sorted(points[metric].items()):  # a line per stage
            ax.plot(x, y, color=color, lw=2, ls="--" if child else "-", marker="o", ms=5,
                    mfc=SURFACE if child else color, mec=color if child else SURFACE, mew=1.5,
                    label=policy if s == 0 else None)
    for s, y in sorted(levels[metric].items()):
        ax.hlines(y, bounds[s], bounds[s + 1], color=MUTED, lw=2, ls=(0, (2, 2)),
                  label="released model" if s == 0 else None, zorder=1)
        ax.annotate(f"{y:.3g}", ((bounds[s] + bounds[s + 1]) / 2, y), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=7, color=MUTED)
    for at, change in changes:
        ax.axvline(at, color=AXIS, lw=1, ls="--", zorder=0)
        ax.annotate(change, (at, 1), xycoords=("data", "axes fraction"), xytext=(3, -10),
                    textcoords="offset points", fontsize=7, color=MUTED)
    _style(ax, steps)
    ax.margins(y=0.15)  # room for the change and value labels
    if metric == "success":  # room above the highest point for its labels
        ys = [v for _, points in runs for _, y in points[metric].values() for v in y]
        ax.set_ylim(0, 1.2 * max(ys + list(levels[metric].values()) + [1]))
    else:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 1.5, 2, 3, 4, 5, 6, 8)))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.3g}"))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())


def _parent(policy):
    """The policy's ORDER entry: itself, or a refinement's (<parent>_<variant>) parent."""
    return policy if policy in ORDER else policy.rsplit("_", 1)[0]


def main():
    out, envs, n = sys.argv[1], {}, None
    for arg in sys.argv[2:]:
        key, _, value = arg.partition("=")
        kind, _, name = key.partition(":")
        env = envs.setdefault(name, {"runs": [], "levels": {"success": {}, "heldout": {}},
                                     "cfg": None, "note": None})
        if kind == "pending":
            env["note"] = value
            continue
        assert kind == "released" or _parent(kind) in ORDER, f"{kind}: add it to ORDER"
        if kind == "released":
            levels = released(value)
        else:
            points, levels = curves(value)
            env["runs"].append((kind, points))
        for metric, level in levels.items():
            env["levels"][metric] |= level
        env["cfg"] = env["cfg"] or OmegaConf.load(Path(value) / ".hydra" / "config.yaml")
        n = n or len(next(iter(read_successes(value).values()))["successes"])
    for metric, title in METRICS.items():
        fig, axes = plt.subplots(1, len(envs), figsize=(4.2 * len(envs), 3.6), squeeze=False,
                                 layout="constrained")
        fig.set_facecolor(SURFACE)
        for ax, (name, env) in zip(axes[0], envs.items()):
            ax.set_title(name, color=INK, fontsize=10, loc="left")
            if env["note"] is not None:  # nothing to draw yet
                ax.set_axis_off()
                ax.text(0.5, 0.5, env["note"], transform=ax.transAxes, ha="center",
                        va="center", fontsize=9, color=MUTED)
                continue
            _panel(ax, metric, env["runs"], env["levels"], env["cfg"])
        first = next(ax for ax, env in zip(axes[0], envs.values()) if env["note"] is None)
        first.set_ylabel(title.format(n=n), color=INK, fontsize=9)
        legend = {}  # one shared legend below the panels, each label once
        for ax in axes[0]:
            legend |= dict(zip(*ax.get_legend_handles_labels()[::-1]))
        fig.legend(legend.values(), legend.keys(), loc="upper center", bbox_to_anchor=(0.5, 0),
                   ncol=len(legend), frameon=False, fontsize=8, labelcolor=INK)
        fig.savefig(f"{out}-{metric}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}-{metric}.png")


if __name__ == "__main__":
    main()
