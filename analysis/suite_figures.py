"""The environment suite's two figures, a panel per environment and a curve per policy against
the step:
- `<out>-success.png`: MPC success, the successes of each checkpoint's stage's eval goals;
- `<out>-heldout.png`: the held-out visual prediction error (`z_visual_loss`) on the current
  stage's held-out segments, log scale.

Each checkpoint counts on the stage current at its step, so a curve breaks at each world change
(dashed). A grey segment per stage marks the released model on that stage: its step-0 row (the
held-out rows score every stage) and, for success on a later stage, the rows of a :base copy
(launch eval.sbatch's <policy>:base), given as `released:<env>=<copy dir>`. A policy keeps its
colour in every figure (ORDER); the panels and curves follow the arguments' order.

usage (repo root, ts env): python analysis/suite_figures.py <out prefix>
  <policy>:<env>=<run dir> [...] [released:<env>=<copy dir> ...]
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

ORDER = ["contact", "prederror", "disagree_ensemble", "disagree_pred", "progress", "infogain",
         "empowerment", "random"]  # a policy's colour: CATEGORICAL at its index, in every figure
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
    released = {"success": {0: sum(succ[0]["successes"])} if 0 in succ else {},
                "heldout": {int(k[5:]): v["z_visual_loss"] for k, v in held[0]["loss"].items()}}
    return points, released


def _released(copy_dir):
    """A :base copy's success per stage: the released model on each later stage's goals."""
    return {row["stage"]: sum(row["successes"]) for row in read_successes(copy_dir).values()}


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


def main():
    out, runs, copies = sys.argv[1], {}, {}
    for arg in sys.argv[2:]:
        key, _, path = arg.partition("=")
        policy, _, env = key.partition(":")
        if policy == "released":
            copies[env] = path
        else:
            assert policy in ORDER, f"{policy}: add it to ORDER for a colour of its own"
            runs.setdefault(env, []).append((policy, path))
    for metric, title in METRICS.items():
        fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 3.6), squeeze=False,
                                 layout="constrained")
        fig.set_facecolor(SURFACE)
        for ax, (env, env_runs) in zip(axes[0], runs.items()):
            cfg = OmegaConf.load(Path(env_runs[0][1]) / ".hydra" / "config.yaml")
            steps = cfg.steps
            changes = [(c.at * steps, c.change) for c in cfg.environment.curriculum]
            bounds = [0] + [at for at, _ in changes] + [steps]
            for i, (policy, path) in enumerate(env_runs):
                points, released = curves(path)
                for s, (x, y) in sorted(points[metric].items()):  # a line per stage
                    ax.plot(x, y, color=CATEGORICAL[ORDER.index(policy)], lw=2, marker="o",
                            ms=5, mec=SURFACE, mew=1.5, label=policy if s == 0 else None)
                if i == 0:  # the released model: the same step-0 checkpoint in every run
                    levels = released[metric] | (_released(copies[env]) if metric == "success"
                                                 and env in copies else {})
                    for s, y in sorted(levels.items()):
                        ax.hlines(y, bounds[s], bounds[s + 1], color=MUTED, lw=2,
                                  ls=(0, (2, 2)), label="released model" if s == 0 else None,
                                  zorder=1)
            for at, change in changes:
                ax.axvline(at, color=AXIS, lw=1, ls="--", zorder=0)
                ax.annotate(change, (at, 1), xycoords=("data", "axes fraction"), xytext=(3, -10),
                            textcoords="offset points", fontsize=7, color=MUTED)
            _style(ax, steps)
            ax.set_title(env, color=INK, fontsize=10, loc="left")
            if metric == "success":
                ax.set_ylim(bottom=0)
            else:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 1.5, 2, 3, 4, 5, 6, 8)))
                ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.3g}"))
                ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        n = len(next(iter(read_successes(next(iter(runs.values()))[0][1]).values()))["successes"])
        axes[0, 0].set_ylabel(title.format(n=n), color=INK, fontsize=9)
        axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK)
        fig.savefig(f"{out}-{metric}.png", dpi=130)
        plt.close(fig)
        print(f"wrote {out}-{metric}.png")


if __name__ == "__main__":
    main()
