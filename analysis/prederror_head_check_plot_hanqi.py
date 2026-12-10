"""Figures for prederror_head_check_hanqi.py (Hanqi, 2026-12-10): CEM candidates' predicted vs
realized prediction error, for the head refit on the run's FIFO replay and on all its history.

Per environment, one figure:
- rows: the FIFO head, the all-history head; columns: three CEM moments (the first, middle and
  last probed rows), each as three arena panels (every candidate's agent path coloured by its
  predicted error, by its realized error, and by the gap, predicted - realized: red where the
  head overestimates, blue where it underestimates; the returned plan in black), then a scatter of
  predicted vs realized over every probed row's candidates.
Errors are the mean log one-step error over the plan's 5 model steps.

usage: python -m analysis.prederror_head_check_plot_hanqi <check dir> <out dir>
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Polygon as Patch
from omegaconf import OmegaConf

from online.environment import block_polygons, stage_world

ENVS = {"square": "Square", "square_circle": "Square Circle"}


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def _objects(ax, state0, world):
    for i, obj in enumerate(world["objects"]):
        x, y, ang = state0[2 + 3 * i: 5 + 3 * i]
        c, s = np.cos(ang), np.sin(ang)
        for poly in block_polygons(obj):
            xy = np.asarray(poly) @ np.array([[c, s], [-s, c]]) + (x, y)
            ax.add_patch(Patch(xy, closed=True, fc="#d9d9d9", ec="#888888", lw=0.8, zorder=1))
    ax.add_patch(plt.Circle(state0[:2], 15, fc="#f2a600", ec="none", zorder=4))


def _arena(ax, row, values, norm, cmap, world, title):
    paths = np.concatenate([np.repeat(row["state0"][None, None, :2], len(row["positions"]), 0),
                            row["positions"][:, :, :2]], axis=1)
    order = np.argsort(np.abs(values[:-1] - norm.vcenter) if isinstance(norm, TwoSlopeNorm)
                       else values[:-1])  # strongest drawn last
    lc = LineCollection(paths[:-1][order], array=values[:-1][order], cmap=cmap, norm=norm,
                        lw=0.9, alpha=0.85, zorder=2)
    ax.add_collection(lc)
    ax.plot(*paths[-1].T, color="black", lw=2, zorder=5)
    _objects(ax, row["state0"], world)
    ax.set_xlim(0, 512); ax.set_ylim(512, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=8)
    return lc


def main():
    check, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for env, label in ENVS.items():
        dirs = {"FIFO replay (last 2,000; the run's)": check / f"prederror_tuningbranch-{env}_seed0",
                "all past history": check / f"prederror_tuningbranch-{env}_seed0-history_all"}
        dirs = {k: v for k, v in dirs.items() if (v / "head_fit.json").exists()}
        if not dirs:
            continue
        run_cfg = OmegaConf.load(Path(json.loads(next(iter(dirs.values())).joinpath(
            "head_fit.json").read_text())["run"]) / ".hydra" / "config.yaml")
        world = stage_world(run_cfg.environment, 0)
        loaded = {k: [dict(np.load(f)) for f in sorted(v.glob("row*.npz"),
                                                       key=lambda p: int(p.stem[3:]))]
                  for k, v in dirs.items()}
        allv = np.concatenate([np.concatenate([r["predicted"].mean(1), r["realized"].mean(1)])
                               for rows in loaded.values() for r in rows])
        norm = Normalize(*np.percentile(allv, [2, 98]))
        gaps = np.concatenate([r["predicted"].mean(1) - r["realized"].mean(1)
                               for rows in loaded.values() for r in rows])
        g = np.percentile(np.abs(gaps), 98)
        gnorm = TwoSlopeNorm(0, -g, g)
        fig = plt.figure(figsize=(20, 4.6 * len(loaded) + 1.0))
        gs = fig.add_gridspec(2 * len(loaded), 10, width_ratios=[1] * 9 + [1.7],
                              height_ratios=[1, 0.06] * len(loaded), wspace=0.06, hspace=0.35)
        for r_i, (head, rows) in enumerate(loaded.items()):
            fit = json.loads((dirs[head] / "head_fit.json").read_text())
            picks = [rows[0], rows[len(rows) // 2], rows[-1]]
            for c_i, row in enumerate(picks):
                p, q = row["predicted"].mean(1), row["realized"].mean(1)
                rho = _spearman(p[:-1], q[:-1])
                s = int(row["step"])
                lc = _arena(fig.add_subplot(gs[2 * r_i, 3 * c_i]), row, p, norm, "viridis", world,
                            f"step {s}: predicted")
                _arena(fig.add_subplot(gs[2 * r_i, 3 * c_i + 1]), row, q, norm, "viridis", world,
                       f"real (rank corr {rho:.2f})")
                lg = _arena(fig.add_subplot(gs[2 * r_i, 3 * c_i + 2]), row, p - q, gnorm, "RdBu_r",
                            world, "gap: predicted - real")
            fig.colorbar(lc, cax=fig.add_subplot(gs[2 * r_i + 1, 0:5]), orientation="horizontal",
                         label=f"{head}: mean log error per model step (predicted and real panels)")
            fig.colorbar(lg, cax=fig.add_subplot(gs[2 * r_i + 1, 6:9]), orientation="horizontal",
                         label="gap = predicted - real (red: head overestimates)")
            ax = fig.add_subplot(gs[2 * r_i, 9])
            P = np.concatenate([r["predicted"].mean(1)[:-1] for r in rows])
            Q = np.concatenate([r["realized"].mean(1)[:-1] for r in rows])
            ax.scatter(Q, P, s=3, alpha=0.25, color="#257de0", lw=0)
            lo, hi = np.concatenate([P, Q]).min() - 0.05, np.concatenate([P, Q]).max() + 0.05
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_xlabel("real mean log error", fontsize=8)
            ax.set_ylabel("predicted", fontsize=8)
            rhos = [_spearman(r["predicted"].mean(1)[:-1], r["realized"].mean(1)[:-1]) for r in rows]
            plan_pct = [float((r["realized"].mean(1)[:-1] < r["realized"].mean(1)[-1]).mean())
                        for r in rows]
            ax.set_title(f"head: {head}\n{len(rows)} moments x 200 candidates; median rank corr "
                         f"{np.median(rhos):.2f}", fontsize=8)
            summary[f"{env} / {head}"] = {
                **{k: fit[k] for k in fit if k.startswith(("refit", "logged", "transitions"))},
                "candidates_bias_mean": float((P - Q).mean()),
                "candidates_mae": float(np.abs(P - Q).mean()),
                "rank_corr_per_moment": rhos,
                "plan_real_error_percentile_among_candidates": plan_pct,
            }
        fig.suptitle(f"{label}: plain prederror's error head at the end of training (final world "
                     f"model, step 10000), predicted vs real error of every CEM candidate. "
                     f"Black: the plan CEM returned; orange: the agent.", fontsize=10)
        fig.savefig(out / f"head_check_{env}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
