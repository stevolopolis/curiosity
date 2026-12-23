"""Plot the verified paired CSV from analysis.dns_pairs, pilot or all seeds."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from analysis.arm_names import RENAMED
from analysis.dns_pairs import ARMS, STEPS, WORLDS

LABELS = ("Prediction error", "Novelty (APT)", "Disagreement")
COLORS = ("#F46030", "#E89B00", "#05AC7D")
PANELS = ("Square", "Square-circle", "Square-teleport", "Teleport goals")


def _deltas(rows, pilot):
    arms = ARMS[:1] if pilot else ARMS
    seeds = range(1 if pilot else 3)
    values = np.full((4, len(arms), len(seeds), len(STEPS)), np.nan)
    for r in rows:
        if r["dns_gpu"] != r["cem_gpu"]:
            raise ValueError(f"unmatched evaluation hardware: {r}")
        if r["split"] == "contact":
            continue
        i = WORLDS.index(r["environment"])
        if r["split"] == "teleport" and i == 2:
            i = 3
        elif r["split"] != "oracle_short":
            raise ValueError(r)
        n = 50 if i == 3 else 150
        j = arms.index(RENAMED.get(r["arm"], r["arm"]))  # a csv from before the renames
        k = seeds.index(int(r["seed"]))
        t = STEPS.index(int(r["step"]))
        diff = int(r["dns"]) - int(r["cem"])
        if int(r["goals"]) != n or int(r["delta"]) != diff:
            raise ValueError(r)
        if not np.isnan(values[i, j, k, t]):
            raise ValueError(f"duplicate row: {r}")
        values[i, j, k, t] = 100 * diff / n
    if np.isnan(values).any():
        raise ValueError("missing paired checkpoints")
    return values


def _draw(values, pilot):
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#858585", "axes.linewidth": .65,
                         "xtick.color": "#484848", "ytick.color": "#484848"})
    fig, axes = plt.subplots(1, 4, figsize=(7.15, 2.32), sharey=True)
    fig.subplots_adjust(left=.11, right=.98, bottom=.27, top=.72, wspace=.16)
    for ax, title, series in zip(axes, PANELS, values):
        ax.set_title(title, pad=5)
        ax.set_axisbelow(True)
        ax.grid(color="#E1DFDB", linewidth=.55)
        ax.axhline(0, color="#545454", lw=.8, ls=":")
        for arr, color, label in zip(series, COLORS, LABELS):
            if not pilot:
                ax.fill_between(STEPS, arr.min(0), arr.max(0), color=color, lw=0, alpha=.14)
            mean = arr.mean(0)
            ax.plot(STEPS, mean, color=color, lw=1.4, label=label)
            ax.plot(10000, mean[-1], ".", color=color, markersize=4)
        ax.set_xlim(-250, 10250)
        ax.set_xticks([0, 5000, 10000], ["0", "5k", "10k"])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, symmetric=True))
        ax.tick_params(length=2.5, width=.6)
    span = max(1, np.max(np.abs(values))) * 1.09
    axes[0].set_ylim(-span, span)
    axes[0].set_ylabel("DNS − CEM (pp)")
    fig.text(.54, .055, "Training loop step", ha="center", fontsize=8.5)
    lines, labels = axes[0].get_legend_handles_labels()
    if pilot:
        labels = ["Prediction error (pilot, seed 0)"]
    fig.legend(lines, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(.54, 1.02), handletextpad=.45, columnspacing=1.7)
    return fig


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    with args.csv.open() as f:
        values = _deltas(csv.DictReader(f), args.pilot)
    fig = _draw(values, args.pilot)
    fig.savefig(args.output, bbox_inches="tight", pad_inches=.035, dpi=300)


if __name__ == "__main__":
    _main()
