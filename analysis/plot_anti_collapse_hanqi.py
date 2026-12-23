"""Figures and the readout table of the anti-collapse sweep (#45): contact play on the square, one
run dir per arm and seed, <group>/contact-<arm>-square_seed<k>. Runs still training show what
they have so far.

- <out>-success.png: a panel per arm, each seed's MPC successes per checkpoint (thin), the seeds'
  mean (thick), base's mean (grey) for reference, the released model's level (step 0) and the
  oracle cap (the same MPC with the simulator as the model), when given.
- <out>-dynamics.png: per arm, the seeds' mean of: MPC successes, held-out visual error on the
  square's segments, and the weight drift from the release (train/weight_drift).
- stdout: the readout table, the bar's three tests per arm (#45's What), pooling the seeds per
  goal.

usage: python analysis/plot_anti_collapse_hanqi.py <group dir> <out prefix> [--oracle <oracle.json>]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest, wilcoxon  # noqa: E402

ARMS = ["base", "lr_div3", "lr_div10", "stream_replay", "ema", "stream_replay_ema"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # slots 1-6
SURFACE, INK, INK2, GRID, GREY = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#9b9a96"
EARLY, LATE = (1000, 2500), (3000, 5000)  # the no-decline test's two spans, in steps
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def _rows(path):
    """A jsonl file's rows, without a last line that a running job is still writing."""
    rows = []
    if path.exists():
        for line in open(path):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def _load(run):
    succ = {}
    for p in sorted((run / "success").glob("step*.json")):
        row = json.loads(p.read_text())
        succ[row["step"]] = np.array(row["successes"], bool)
    heldout = _rows(run / "heldout.jsonl")
    drift = [(u["step"], u["train/weight_drift"]) for u in _rows(run / "updates.jsonl")
             if "train/weight_drift" in u]
    return {"succ": dict(sorted(succ.items())), "drift": drift,
            "heldout": [(h["step"], h["loss"]["stage0"]["z_visual_loss"]) for h in heldout]}


def _runs(group):
    runs = {}
    for arm in ARMS:
        for d in sorted(group.glob(f"contact-{arm}-square_seed*")):
            runs.setdefault(arm, {})[int(d.name.rsplit("seed", 1)[1])] = _load(d)
    return runs


def _mean_curve(seeds):
    """Steps that every seed has scored, and the seeds' mean successes there."""
    steps = sorted(set.intersection(*(set(r["succ"]) for r in seeds.values())))
    return steps, [np.mean([seeds[s]["succ"][k].sum() for s in seeds]) for k in steps]


def _span(seeds, lo, hi):
    """Per goal, its success rate over the checkpoints in [lo, hi] and the seeds; None if a seed
    has none there."""
    rows = []
    for r in seeds.values():
        ks = [k for k in r["succ"] if lo <= k <= hi]
        if not ks:
            return None
        rows += [r["succ"][k] for k in ks]
    return np.mean(rows, axis=0)


def _table(runs):
    print("| arm | seeds | step 0 | mean 250-5000 | mean 1000-2500 | mean 3000-5000 | gain p | "
          "decline p | seeds with a checkpoint below step 0 (p<0.05) | last step |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm, seeds in runs.items():
        n = len(next(iter(seeds.values()))["succ"].get(0, []))
        base0 = _span(seeds, 0, 0)
        cells = [arm, str(len(seeds)), f"{base0.mean() * n:.1f}" if base0 is not None else "-"]
        spans = [_span(seeds, 250, 5000), _span(seeds, *EARLY), _span(seeds, *LATE)]
        cells += [f"{s.mean() * n:.1f}" if s is not None else "-" for s in spans]
        gain = (wilcoxon(spans[0], base0, alternative="greater", zero_method="zsplit").pvalue
                if spans[0] is not None and base0 is not None else None)
        decline = (wilcoxon(spans[2], spans[1], alternative="less", zero_method="zsplit").pvalue
                   if spans[1] is not None and spans[2] is not None else None)
        cells += [f"{gain:.2g}" if gain is not None else "-",
                  f"{decline:.2g}" if decline is not None else "-"]
        below = 0
        for r in seeds.values():
            s0 = r["succ"].get(0)
            for k, s in r["succ"].items():
                if k == 0 or s0 is None:
                    continue
                lost, gained = int((s0 & ~s).sum()), int((~s0 & s).sum())
                if lost + gained and binomtest(gained, lost + gained, 0.5,
                                               alternative="less").pvalue < 0.05:
                    below += 1
                    break
        cells += [str(below), str(min(max(r["succ"]) for r in seeds.values()))]
        print("| " + " | ".join(cells) + " |")


def _success_figure(runs, oracle, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.4), sharex=True, sharey=True)
    base_steps, base_mean = _mean_curve(runs["base"]) if "base" in runs else ([], [])
    level = np.mean([r["succ"][0].sum() for seeds in runs.values() for r in seeds.values()
                     if 0 in r["succ"]])
    n = next(len(r["succ"][0]) for seeds in runs.values() for r in seeds.values()
             if 0 in r["succ"])
    for ax, arm, color in zip(axes.flat, ARMS, COLORS):
        ax.axhline(level, color=INK2, lw=1, ls=(0, (1, 2)))
        if oracle is not None:
            ax.axhline(oracle, color=INK2, lw=1.5, ls=(0, (5, 3)))
        if arm != "base" and base_steps:
            ax.plot(base_steps, base_mean, color=GREY, lw=1.5)
        for seed, r in sorted(runs.get(arm, {}).items()):
            ks = list(r["succ"])
            ax.plot(ks, [r["succ"][k].sum() for k in ks], color=color, lw=1, alpha=0.45)
        if arm in runs:
            steps, mean = _mean_curve(runs[arm])
            ax.plot(steps, mean, color=color, lw=2.4, marker="o", ms=3.5)
            if steps:
                ax.annotate(f"{mean[-1]:.0f}", (steps[-1], mean[-1]), xytext=(5, 0),
                            textcoords="offset points", va="center", fontsize=8.5, color=INK2)
        ax.set_title(arm, loc="left", fontsize=10.5, color=INK)
        ax.set_ylim(0, max(n * 0.6, (oracle or 0) + 8))
    for ax in axes[:, 0]:
        ax.set_ylabel(f"square goals reached (of {n})")
    for ax in axes[1]:
        ax.set_xlabel("loop step (one chunk of 5 env steps; one update each)")
    handles = [plt.Line2D([], [], color=INK2, lw=2.4, marker="o", ms=3.5, label="mean of seeds"),
               plt.Line2D([], [], color=INK2, lw=1, alpha=0.45, label="each seed"),
               plt.Line2D([], [], color=GREY, lw=1.5, label="base, mean of seeds"),
               plt.Line2D([], [], color=INK2, lw=1, ls=(0, (1, 2)),
                          label=f"released model (step 0), {level:.0f}")]
    if oracle is not None:
        handles.append(plt.Line2D([], [], color=INK2, lw=1.5, ls=(0, (5, 3)),
                                  label=f"oracle cap (simulator as the model), {oracle}"))
    fig.suptitle("Contact play on the square: MPC success per checkpoint, per arm", x=0.01,
                 y=0.99, ha="left", fontsize=12, color=INK)
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False,
               fontsize=9, bbox_to_anchor=(0.005, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(f"{out}-success.png", dpi=150)


def _dynamics_figure(runs, oracle, out):
    fig, (sq, err, drift) = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True)
    for arm, color in zip(ARMS, COLORS):
        if arm not in runs:
            continue
        seeds = runs[arm]
        steps, mean = _mean_curve(seeds)
        sq.plot(steps, mean, color=color, lw=2, label=arm)
        hk = sorted(set.intersection(*(set(k for k, _ in r["heldout"]) for r in seeds.values())))
        hv = [np.mean([dict(r["heldout"])[k] for r in seeds.values()]) for k in hk]
        err.plot(hk, hv, color=color, lw=2)
        last = min(r["drift"][-1][0] for r in seeds.values() if r["drift"])
        grid = np.arange(1, last + 1, 25)
        dv = np.mean([np.interp(grid, *zip(*r["drift"])) for r in seeds.values()], axis=0)
        drift.plot(grid, dv, color=color, lw=2)
        if len(grid):  # the other panels' lines meet at the end, so the legend names them
            drift.annotate(f"{arm} {dv[-1]:.1f}", (grid[-1], dv[-1]), xytext=(5, 0),
                           textcoords="offset points", va="center", fontsize=8, color=INK2)
    if oracle is not None:
        sq.axhline(oracle, color=INK2, lw=1.5, ls=(0, (5, 3)))
        sq.annotate(f"oracle cap {oracle}", (0, oracle), xytext=(2, 3),
                    textcoords="offset points", fontsize=8.5, color=INK2)
    sq.set_ylabel("square goals reached, mean of seeds")
    sq.set_title("MPC success", loc="left", fontsize=10.5)
    err.set_ylabel("held-out z_visual_loss, mean of seeds")
    err.set_title("Held-out visual prediction error (lower is better)", loc="left",
                  fontsize=10.5)
    err.set_ylim(bottom=0)
    drift.set_ylabel("L2 distance of the trained weights from the release")
    drift.set_title("Weight drift", loc="left", fontsize=10.5)
    for ax in (sq, err, drift):
        ax.set_xlabel("loop step")
    sq.set_xlim(right=sq.get_xlim()[1] * 1.12)  # room for the drift labels; the x axis is shared
    handles, labels = sq.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.005, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(f"{out}-dynamics.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("group", type=Path)
    parser.add_argument("out")
    parser.add_argument("--oracle", type=Path, help="an oracle success json: its successes")
    args = parser.parse_args()
    runs = _runs(args.group)
    oracle = None
    if args.oracle:
        oracle = int(np.sum(json.loads(args.oracle.read_text())["successes"]))
    _table(runs)
    _success_figure(runs, oracle, args.out)
    _dynamics_figure(runs, oracle, args.out)
    print("wrote", f"{args.out}-success.png", f"{args.out}-dynamics.png")


if __name__ == "__main__":
    main()
