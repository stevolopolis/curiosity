"""Success and held-out error of online runs at their checkpoints: one figure each.

Per run dir, success/step<k>.json (online_eval.py: per shape, whether each goal was reached) and
heldout.jsonl (online_train.py: per shape and shape group, the loss terms on held-out segments).
Each figure has a panel per shape group of the first run's config (shape_groups: trained, new)
and a line per run, coloured by the run's place in the arguments (the dataviz reference
palette's slots, as behaviour.py's), with a legend and a label at each line's end.
- success: the group's share of goals reached, pooled over its shapes, with a 95% Wilson
  interval, on 0 to 1. The oracle cap (success/oracle.json, from oracle_eval_hanqi.py: the same
  goals planned with the simulator as the model) is a dashed line: one in neutral ink when every
  run that has the file has the same results, else one per run in its colour;
- held-out error: the group's z_loss (the mean of its shapes', as online/evals.py takes it), on
  a log scale, with a band of +-2 standard errors (each shape's over its segments, combined).
A partial last line of heldout.jsonl, from a run still training, is left out.

usage: python curves.py <out prefix> <run dir>=<title> [...]
       writes <out prefix>-success.png and <out prefix>-heldout.png
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.ticker import FormatStrFormatter  # noqa: E402

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
               "#e34948"]  # the dataviz reference palette's slots, in order (behaviour.py's)
SURFACE, INK, SECONDARY, MUTED, GRID, AXIS = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
)
Z = 1.96  # the 95% normal quantile
GROUP_TITLES = {"trained": "trained shapes", "new": "new shape"}


def _shape_groups(run):
    with open(run / ".hydra" / "config.yaml") as f:
        return yaml.safe_load(f)["shape_groups"]


def _wilson(k, n):
    """The share k / n and its 95% Wilson interval, elementwise."""
    p = k / n
    centre = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return p, centre - half, centre + half


def _success(run, groups):
    """Per group: (steps, share reached, low, high), one point per success/step<k>.json; {}
    before the first. online/success.py's read_successes reads the same files, but importing it
    imports torch and plan.py, and plan.py cv2, which needs libGL."""
    rows = [json.loads(p.read_text()) for p in (run / "success").glob("step*.json")]
    rows.sort(key=lambda r: r["step"])
    out = {}
    if not rows:
        print(f"{run}: no success/step*.json yet, left out", file=sys.stderr)
        return out
    for group, shapes in groups.items():
        k =np.array([sum(sum(r["successes"][s]) for s in shapes) for r in rows], dtype=float)
        n = np.array([sum(len(r["successes"][s]) for s in shapes) for r in rows], dtype=float)
        out[group] = ([r["step"] for r in rows], *_wilson(k, n))
    return out


def _oracle(run):
    """success/oracle.json's per-shape successes, or None without the file."""
    path = run / "success" / "oracle.json"
    return json.loads(path.read_text())["successes"] if path.exists() else None


def _caps(runs, titles, groups):
    """The oracle caps to draw: (label, colour, {group: (reached, goals)}) each. One in neutral
    ink when every run with an oracle.json has the same results, else one per such run."""
    oracles = [_oracle(r) for r in runs]
    for run, successes in zip(runs, oracles):
        if successes is None:
            print(f"{run}: no success/oracle.json, no cap for it", file=sys.stderr)
    found = [(t, i, o) for i, (t, o) in enumerate(zip(titles, oracles)) if o is not None]
    shared = len({json.dumps(o, sort_keys=True) for _, _, o in found}) == 1
    caps = []
    for title, i, successes in found[:1] if shared else found:
        counts = {g: (sum(sum(successes[s]) for s in shapes),
                      sum(len(successes[s]) for s in shapes)) for g, shapes in groups.items()}
        caps.append(("oracle (simulator as model)" if shared else f"oracle ({title})",
                     SECONDARY if shared else CATEGORICAL[i], counts))
    return caps


def _heldout(run, groups):
    """Per group: (steps, z_loss, low, high), one point per complete heldout.jsonl row; {}
    before the first."""
    rows = []
    with open(run / "heldout.jsonl") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # a partial last line: the run is still writing it
                break
    out = {}
    if not rows:
        print(f"{run}: no complete heldout.jsonl row yet, left out", file=sys.stderr)
        return out
    for group, shapes in groups.items():
        z = np.array([r["loss"][group]["z_loss"] for r in rows])
        se = np.array([  # the group mean's standard error, from each shape's over its segments
            np.sqrt(sum(_se(r["segment_z_loss"][s]) ** 2 for s in shapes)) / len(shapes)
            for r in rows
        ])
        out[group] = ([r["step"] for r in rows], z, z - 2 * se, z + 2 * se)
    return out


def _se(values):
    values = np.asarray(values)
    return values.std(ddof=1) / np.sqrt(len(values))


def _figure(out, runs, groups, curves, ylabel, log=False, caps=(), ylim=None):
    """A panel per group, a line per run (none for a run without points), its band shaded, and
    a dashed line per cap, labelled with its count; the y axis shared across panels; the end
    labels placed once the layout is final."""
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 3.8), sharey=True,
                             facecolor=SURFACE, squeeze=False)
    ends = {}  # per panel, each line's end, for its label
    for ax, (group, shapes) in zip(axes[0], groups.items()):
        ax.set_facecolor(SURFACE)
        ends[ax] = []
        for i, (title, curve) in enumerate(zip(runs, curves)):
            if group not in curve:
                continue
            steps, y, low, high = curve[group]
            colour = CATEGORICAL[i]
            ax.fill_between(steps, low, high, color=colour, alpha=0.14, lw=0)
            ax.plot(steps, y, color=colour, lw=2, marker="o", ms=5, label=title,
                    markeredgecolor=SURFACE, markeredgewidth=1)  # a surface ring on overlaps
            ends[ax].append((steps[-1], y[-1], title))
        for label, colour, counts in caps:
            reached, goals = counts[group]
            ax.axhline(reached / goals, color=colour, lw=1.5, ls=(0, (4, 3)), label=label)
            ax.annotate(f"{reached}/{goals}", (0.01, reached / goals), xytext=(0, 4),
                        xycoords=("axes fraction", "data"), textcoords="offset points",
                        color=SECONDARY, fontsize=9, va="bottom")
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(f"{GROUP_TITLES.get(group, group)} ({', '.join(shapes)})", color=INK,
                     fontsize=11, loc="left")
        ax.set_xlabel("step", color=SECONDARY)
        if log:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))  # 0.01, not 10^-2
            ax.yaxis.set_minor_formatter(FormatStrFormatter("%g"))
        ax.margins(x=0.12)  # room for the end labels
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(which="both", colors=MUTED, labelsize=9)
    axes[0][0].set_ylabel(ylabel, color=SECONDARY)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, labelcolor=INK, fontsize=9,
               ncol=len(handles))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ax, panel_ends in ends.items():
        _end_labels(fig, ax, panel_ends)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def _end_labels(fig, ax, ends, gap=10):
    """Label each line at its end, in secondary ink, nudging labels at least gap points apart."""
    fig.canvas.draw()  # fixes the axes' scale, for the display positions
    pt = 72 / fig.dpi  # points per display pixel
    rows = sorted((ax.transData.transform((x, y))[1] * pt, x, y, title) for x, y, title in ends)
    placed = []
    for y_pt, x, y, title in rows:
        shown = max(y_pt, placed[-1] + gap) if placed else y_pt
        placed.append(shown)
        ax.annotate(title, (x, y), xytext=(7, shown - y_pt), textcoords="offset points",
                    color=SECONDARY, fontsize=9, va="center")


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    prefix, args = argv[0], argv[1:]
    runs = [Path(a.split("=", 1)[0]) for a in args]
    titles = [a.split("=", 1)[1] if "=" in a else Path(a).name for a in args]
    groups = _shape_groups(runs[0])
    _figure(f"{prefix}-success.png", titles, groups, [_success(r, groups) for r in runs],
           "share of goals reached", caps=_caps(runs, titles, groups), ylim=(0, 1))
    _figure(f"{prefix}-heldout.png", titles, groups, [_heldout(r, groups) for r in runs],
           "held-out one-step error (z_loss)", log=True)


if __name__ == "__main__":
    main(sys.argv[1:])
