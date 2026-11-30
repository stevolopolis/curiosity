"""What an online run's MPC success is made of, from its success files and its environment's
goals alone, as four figures, a panel per environment:
- `<out>-runs.png`: successes per checkpoint, a curve per run on the panel's goals (e.g. one
  recipe's seeds, or two runs of one stream), with each run's Spearman of success against the
  step over the plateau (steps >= PLATEAU) and the first run's step 0 dashed;
- `<out>-fold.png`: the panel's first run's successes as scored, and with each object's angle
  folded by its symmetry (a square's 90 degrees, a triangle's 120; a circle's is not checked);
- `<out>-parts.png`: per checkpoint, the share of goals whose final agent position, and each
  object's position, lie within 20 px of the goal's, the success rate, and the success rate
  of the check on the objects' poses alone; dashed, the same at the pair's start (doing
  nothing). eval_state checks the 4-vector of agent and object position, so a goal can fail
  with each part within 20 px;
- `<out>-split.png`: each object's placement by its role in the pair: placed, of the goals it
  must move (it starts 20 px or more from its goal), and kept, of those it must stay.
The check is eval_state's, recomputed from each goal's final state (the success rows keep it)
and asserted equal to the saved successes and margins. A run from before the environment
standard (no final states, no environment config) joins `-runs` alone; the other figures draw
the panel's first run that keeps them. Trends are per curriculum stage (its own goals), the
stages split by dotted lines, and the released model's line spans stage 0, whose goals it was
scored on.

usage (repo root, ts env): python analysis/success_parts.py <out prefix>
  <panel>:<label>=<run dir> ...
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
from scipy.stats import spearmanr

from analysis.behaviour import AXIS, CATEGORICAL, GRID, INK, MUTED, SURFACE
from online.environment import load, stage_world

PLATEAU = 400  # first step of the plateau the trend is tested on
POS_PX, ANGLE = 20.0, np.pi / 9  # eval_state's tolerances
SYMMETRY = {"square": np.pi / 2, "triangle": 2 * np.pi / 3}  # angle periods of the fold


def _rows(run_dir):
    """A run's success rows by step; a row from before the standard kept {shape: successes}."""
    out = {}
    for p in (Path(run_dir) / "success").glob("step*.json"):
        row = json.loads(p.read_text())
        succ = row["successes"]
        if isinstance(succ, dict):
            (succ,) = succ.values()
        out[int(row["step"])] = {**row, "successes": np.array(succ, bool)}
    return dict(sorted(out.items()))


def _angle(goal, cur, period=2 * np.pi):
    return np.abs((goal - cur + period / 2) % period - period / 2)


def _check(goal, final, objects, fold=False, agent=True):
    """eval_state on arrays of states (n, dim): successes and log margins; with fold, each
    angle compared modulo its object's symmetry; without agent, the objects' poses alone."""
    ok, ratio = np.ones(len(goal), bool), np.zeros(len(goal))
    for i, obj in enumerate(objects):
        idx = [0, 1, 2 + 3 * i, 3 + 3 * i] if agent else [2 + 3 * i, 3 + 3 * i]
        pos = np.linalg.norm(goal[:, idx] - final[:, idx], axis=1)
        period = SYMMETRY.get(obj["shape"], 2 * np.pi) if fold and not obj["grown"] else 2 * np.pi
        angle = _angle(goal[:, 4 + 3 * i], final[:, 4 + 3 * i], period)
        circle = obj["shape"] == "circle"
        ok &= (pos < POS_PX) & (circle | (angle < ANGLE))
        ratio = np.maximum(ratio, pos / POS_PX)
        if not circle:
            ratio = np.maximum(ratio, angle / ANGLE)
    return ok, np.log(ratio)


def _within(goal, cur, objects):
    """Per part, the share of goals within 20 px of it: the agent's position, then each
    object's, keyed by object index (-1: the agent)."""
    out = {-1: np.mean(np.linalg.norm(goal[:, :2] - cur[:, :2], axis=1) < POS_PX)}
    for i in range(len(objects)):
        xy = slice(2 + 3 * i, 4 + 3 * i)
        out[i] = np.mean(np.linalg.norm(goal[:, xy] - cur[:, xy], axis=1) < POS_PX)
    return out


def _scorable(run_dir):
    """Whether a run keeps what _scored needs: its environment config and final states."""
    cfg = Path(run_dir) / ".hydra" / "config.yaml"
    first = next(iter(_rows(run_dir).values()))
    return cfg.exists() and "environment" in OmegaConf.load(cfg) and "final_states" in first


def _scored(run_dir):
    """Per step of a run with final states: (stage, objects, pairs' goals and starts, row), the
    recomputed check asserted equal to the saved one."""
    cfg = OmegaConf.load(Path(run_dir) / ".hydra" / "config.yaml").environment
    goals = load(cfg, "goals")["stages"]
    out = {}
    for step, row in _rows(run_dir).items():
        s = row["stage"]
        objects = stage_world(cfg, s)["objects"]
        goal = np.array([p["goal"] for p in goals[s]["eval"]])
        start = np.array([p["start"] for p in goals[s]["eval"]])
        ok, margin = _check(goal, np.array(row["final_states"]), objects)
        same = (ok == row["successes"]).all() and np.allclose(margin, row["margin"], atol=1e-5)
        assert same, (run_dir, step)  # the env computes in float32
        out[step] = (s, objects, goal, start, row)
    return out


def _style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_xlabel("step", color=MUTED, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _line(ax, x, y, color, label, **kw):
    ax.plot(x, y, color=color, lw=kw.pop("lw", 2), marker="o", ms=4, mec=SURFACE, mew=1,
            label=label, **kw)


def _stages(ax, r):
    """Dotted lines at the steps a new curriculum stage (new goals) starts."""
    steps = list(r)
    for a, b in zip(steps, steps[1:]):
        if r[b].get("stage", 0) != r[a].get("stage", 0):
            ax.axvline(b, color=MUTED, lw=1, ls=":")


def _runs(ax, runs):
    for j, (label, run_dir) in enumerate(runs):
        r = _rows(run_dir)
        trends = []
        for s in sorted({row.get("stage", 0) for row in r.values()}):  # each stage's own goals
            steps = [k for k, row in r.items() if row.get("stage", 0) == s and k >= PLATEAU]
            rho, p = spearmanr(steps, [r[k]["successes"].sum() for k in steps])
            trends.append(f"{'' if s == 0 else f'stage {s} '}rho {rho:+.2f}, p {p:.2f}")
        y = [row["successes"].sum() for row in r.values()]
        _line(ax, list(r), y, CATEGORICAL[j], f"{label} ({'; '.join(trends)})",
              lw=2.5 if j == 0 else 1.5)
        print(f"{label}: {' '.join(map(str, y))}; Spearman over >= {PLATEAU}, per stage: "
              f"{'; '.join(trends)}")
        _stages(ax, r)
    r = _rows(runs[0][1])
    first, stage0 = r[0]["successes"].sum(), [k for k, row in r.items() if row.get("stage", 0) == 0]
    ax.hlines(first, 0, max(stage0), color=MUTED, lw=1.5, ls="--",
              label=f"released model (step 0): {first}")
    ax.set_ylabel("successes of 150 eval goals", color=INK, fontsize=9)


def _fold(ax, run_dir):
    sc = _scored(run_dir)
    steps = list(sc)
    raw = [row["successes"].sum() for *_, row in sc.values()]
    fold = [_check(goal, np.array(row["final_states"]), objects, fold=True)[0].sum()
            for _, objects, goal, _, row in sc.values()]
    _line(ax, steps, raw, CATEGORICAL[0], "as scored")
    _line(ax, steps, fold, CATEGORICAL[1], "angles folded by symmetry", ls="--")
    print(f"{run_dir}: scored {raw}; folded {fold}")
    ax.set_ylabel("successes of 150 eval goals", color=INK, fontsize=9)


def _parts(ax, run_dir):
    sc = _scored(run_dir)
    names = {}
    for _, objects, *_ in sc.values():  # name each object by its shapes across stages
        for i, obj in enumerate(objects):
            names.setdefault(i, [])
            if obj["shape"] not in names[i]:
                names[i].append(obj["shape"])
    x = list(sc)
    series = [(f"{'/'.join(names[i])} position" if i >= 0 else "agent position",
               [_within(goal, np.array(row["final_states"]), objects)[i]
                for _, objects, goal, _, row in sc.values()],
               [_within(goal, start, objects)[i] for _, objects, goal, start, _ in sc.values()])
              for i in range(-1, len(names))]
    for agent in (False, True):
        series.append(("success" if agent else "success without the agent",
                       [_check(goal, np.array(row["final_states"]), objects, agent=agent)[0].mean()
                        for _, objects, goal, _, row in sc.values()],
                       [_check(goal, start, objects, agent=agent)[0].mean()
                        for _, objects, goal, start, _ in sc.values()]))
    for j, (label, y, start) in enumerate(series):
        color = INK if label == "success" else CATEGORICAL[j]
        _line(ax, x, y, color, label)
        ax.plot(x, start, color=color, lw=1, ls="--")
        print(f"{run_dir}: {label}: " + " ".join(f"{v:.2f}" for v in y)
              + f" | at the start: {' '.join(f'{v:.2f}' for v in sorted(set(start)))}")
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of goals within 20 px of the goal (dashed: the start)", color=INK,
                  fontsize=9)


def _split(ax, run_dir):
    """Each object's placement by its role in the pair: of the goals where it starts 20 px or
    more from its goal (it must move), the share it ends within 20 px (solid); of the rest (it
    must stay), the share it ends within 20 px (dotted). Doing nothing scores 0 and 1."""
    sc = _scored(run_dir)
    x = list(sc)
    for i in range(max(len(objects) for _, objects, *_ in sc.values())):
        moved, kept, n = [], [], {}
        for s, objects, goal, start, row in sc.values():
            xy = slice(2 + 3 * i, 4 + 3 * i)
            must = np.linalg.norm(goal[:, xy] - start[:, xy], axis=1) >= POS_PX
            end = np.linalg.norm(goal[:, xy] - np.array(row["final_states"])[:, xy], axis=1)
            moved.append(np.mean(end[must] < POS_PX))
            kept.append(np.mean(end[~must] < POS_PX) if (~must).any() else np.nan)
            n[s] = (must.sum(), (~must).sum())  # per stage: its goals differ
        shape = "/".join(dict.fromkeys(objects[i]["shape"] for _, objects, *_ in sc.values()))
        n_move, n_stay = ("/".join(str(c[k]) for c in n.values()) for k in (0, 1))
        _line(ax, x, moved, CATEGORICAL[i], f"{shape} that must move (n {n_move}), placed")
        _line(ax, x, kept, CATEGORICAL[i], f"{shape} that must stay (n {n_stay}), kept", ls=":")
        print(f"{run_dir}: object {i} must move, placed: " + " ".join(f"{v:.2f}" for v in moved)
              + "; must stay, kept: " + " ".join(f"{v:.2f}" for v in kept))
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of goals with the object within 20 px", color=INK, fontsize=9)


def main():
    out, panels = sys.argv[1], {}
    for arg in sys.argv[2:]:
        key, _, run_dir = arg.partition("=")
        panel, _, label = key.partition(":")
        panels.setdefault(panel, []).append((label, run_dir))
    for name, draw in (("runs", _runs), ("fold", _fold), ("parts", _parts), ("split", _split)):
        fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.8),
                                 squeeze=False, layout="constrained")
        fig.set_facecolor(SURFACE)
        for ax, (panel, runs) in zip(axes[0], panels.items()):
            _style(ax, panel)
            scorable = [d for _, d in runs if _scorable(d)]
            if name != "runs" and not scorable:
                continue  # no run of the panel keeps its final states
            draw(ax, runs if name == "runs" else scorable[0])
            if name != "runs":
                _stages(ax, _rows(scorable[0]))
            ax.legend(frameon=False, fontsize=7, labelcolor=INK)
        fig.savefig(f"{out}-{name}.png", dpi=130)
        plt.close(fig)
        print(f"wrote {out}-{name}.png")


if __name__ == "__main__":
    main()
