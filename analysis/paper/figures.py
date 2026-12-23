"""The report's figures from the runs' logs, at NeurIPS text width (5.5 in): per figure
<name>.pdf, <name>.png and <name>.json, the values it draws. REPRODUCE.md has the runs and the
commands that made them.

- paths: seed 0's agent and object paths over loop steps 9001-10000, a row per environment and a
  column per policy (the trajectory's rows; a line breaks at a put-back and a teleport); under
  each panel its contact share and its coverages. The json holds the numbers under the panels.
- success: MPC success on the oracle-short goals over training (success/oracle-short-goals/
  step<k>.npz's `success`): the seeds' mean in a band from their min to their max; dotted, the
  starting model, the mean of the step-0 evals of every run drawn in the panel. On top, a task
  of each panel.
- teleports, pathstats: readout.py pathstats' values, ±1 std (ddof=1) over the seeds.
- scoremap: a probe row's predicted and true heatmaps per curiosity policy (_snapshot), seed 0;
  the estimation error, readout.py scoremap's gap, and the CEM planning error (heatmaps.py's
  plan_to_pred), ±1 std (ddof=1) over the seeds. The json also holds heatmaps.py's checks.

They read, under --data: the runs, eval_outputs/online/<group>/<arm>-<env>_seed<k>, which the
path-stats files name; results/path-stats/shortlist/<env>.json (readout.py pathstats); and
results/score-map-accuracy/long-plan/square/all.json (readout.py scoremap).

usage (repo root, ts env; no GPU):
  python analysis/paper/figures.py [<figure> ...] [--data <dir>] [--out <dir>]
"""

import argparse
import json
import sys
from pathlib import Path

import gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgba  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # for analysis, env and online
from analysis import readout as R  # noqa: E402  (registers the gym ids)
from analysis.arm_names import arm_name  # noqa: E402
from analysis.paper import heatmaps as H  # noqa: E402
from env.pusht import pusht_env  # noqa: E402
from online.environment import (AGENT_RADIUS, ENV_DIR, EPISODE_SEED, WALLS,  # noqa: E402
                                block_polygons, stage_world)
from online.trajectory import TRAJECTORY_STEPS_PER_FILE  # noqa: E402

RUNS = "eval_outputs/online"  # under --data, as the next two
PATHSTATS = "results/path-stats/shortlist"
SCOREMAP = "results/score-map-accuracy/long-plan"

ARMS = [("prederror", "Prediction error", "#eb6834"),
        ("disagree", "Disagreement", "#1baf7a"),
        ("novelty", "Novelty", "#eda100"),
        ("contact", "Contact heuristic", "#2a78d6"),
        ("random", "Random", "#6250d6")]  # arm, label, readout colour; the CEM arms first
ENVS = {"square": "Square", "square_teleport": "Square-teleport",
        "square_circle": "Square-circle"}
SEEDS = [0, 1, 2]
STEPS = list(range(0, 10001, 1000))  # the success evals' checkpoints
FIRST, WINDOW = 9001, 1000  # paths: its first loop step, its loop steps
SCENES = [("square", 92), ("square_circle", 109), ("square_teleport", 3),
          ("square_teleport", 112)]  # success's thumbnails: (env, oracle-short eval pair)

WIDTH = 5.5  # in: NeurIPS text width
INK, MUTED, GRID, AXIS = "#1a1a1a", "#555555", "#e4e3dc", "#8c8c8c"
BLUE = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # paths: the agent's ramp, light to dark
RAMPS = (["#f8ac80", "#f47230", "#c44a0e", "#7a2804"],
         ["#8fdcc8", "#00b894", "#00866b", "#004d3d"])  # the objects', in env order
NAN_GREY, TRUE_RED = "#d4d4d4", "#dc1e1e"  # heatmaps: out of reach; the true best cell
GOAL_ORANGE = "#eb6834"  # online/video.py's ORANGE, (235, 104, 52): a goal's outline
HALO = [pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()]
EDGE = [pe.Stroke(linewidth=1.6, foreground=INK), pe.Normal()]  # a white line's dark edge

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.titlepad": 3, "axes.labelpad": 2})


def _save(fig, out, name, values, dpi="figure"):
    """<name>.pdf (vector; dpi: its rasterized parts'), <name>.png (200 dpi) and <name>.json (the
    values drawn) in out."""
    fig.savefig(out / f"{name}.pdf", dpi=dpi)
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    (out / f"{name}.json").write_text(json.dumps(values, indent=1))
    print(f"wrote {out}/{name}.pdf, .png and .json")


def _arm_stats(data, env):
    """{arm: its entry of the env's path-stats file}, `runs` its run dirs of seeds 0-2 under data.
    An arm's entry is found by its runs' arm (arm_name), whatever its label and their folders."""
    policies = json.loads((data / PATHSTATS / f"{env}.json").read_text())["policies"].values()
    entries = []
    for p in policies:
        runs = [data / RUNS / Path(r).parent.name / Path(r).name for r in p["runs"]]
        cfgs = [OmegaConf.load(r / ".hydra" / "config.yaml") for r in runs]
        entries.append(({arm_name(cfg.policy) for cfg in cfgs}, {**p, "runs": runs}))
    stats = {}
    for arm, *_ in ARMS:
        (p,) = [p for names, p in entries if names == {arm}]
        assert [r.name.split("-")[1] for r in p["runs"]] == [f"{env}_seed{k}" for k in SEEDS], arm
        assert p["n"] == 3 and p["seeds"] == SEEDS, (env, arm, p["seeds"])
        stats[arm] = p
    return stats


def _grid(ax, xmax=10000):
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(-xmax / 40, xmax * 41 / 40)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5000))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(2500))
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
    ax.tick_params(which="minor", length=1.5, width=0.5, color=MUTED)


def _figure(rows, cols, height, legend_in, width=WIDTH, ratios=None, **kwargs):
    """A constrained figure: a legend row legend_in tall on top (an axis off, as matplotlib
    3.5's constrained layout leaves figure legends out), then rows x cols panels (ratios: the
    rows' heights)."""
    fig = plt.figure(figsize=(width, height), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[legend_in, height - legend_in])
    lax = fig.add_subplot(gs[0])
    lax.axis("off")
    axes = gs[1].subgridspec(rows, cols, height_ratios=ratios).subplots(squeeze=False, **kwargs)
    return fig, axes, lax


def _legend(lax, handles, ncol):
    lax.legend(handles=handles, loc="center", ncol=ncol, frameon=False, handlelength=1.6,
               handletextpad=0.4, columnspacing=1.1, borderaxespad=0)


def _arm_handles(arms=ARMS, lw=1.3):
    return [plt.Line2D([], [], color=c, lw=lw, label=label) for _, label, c in arms]


def _frame_axes(ax):
    """An image panel: no ticks, a thin frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(AXIS)
        s.set_linewidth(0.5)


def _render(sim, state):
    """state drawn by the env: the bodies placed, no physics step (readout's video column's
    render: the agent, then each block's angle and position; contact points not drawn)."""
    sim.agent.position = tuple(float(v) for v in state[:2])
    sim.space.reindex_shapes_for_body(sim.agent)
    for k, block in enumerate(sim.blocks):
        block.angle = float(state[4 + 3 * k])
        block.position = (float(state[2 + 3 * k]), float(state[3 + 3 * k]))
        sim.space.reindex_shapes_for_body(block)
    init = pusht_env.DrawOptions.__init__

    def shapes_only(options, surface):
        init(options, surface)
        options.flags = options.DRAW_SHAPES | options.DRAW_CONSTRAINTS

    pusht_env.DrawOptions.__init__ = shapes_only
    try:
        return sim._render_frame("rgb_array")
    finally:
        pusht_env.DrawOptions.__init__ = init


def _frame(run, name, state):
    """state of env name drawn on stage 0's world with the fixed target hidden (512 px, an image
    px an env px), the env as run's model config makes it; and that world."""
    model_cfg = OmegaConf.load(run / "hydra.yaml")
    sim = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs).unwrapped
    sim.render_size = 512  # the env's window: an image px is an env px
    world = stage_world(OmegaConf.load(ENV_DIR / f"{name}.yaml"), 0)
    sim.update_env({**world, "goal_color": "White"})  # hide the env's fixed target
    sim.prepare(EPISODE_SEED, state)
    return _render(sim, state), world


def _outlines(world, state):
    """The objects' polygons, px, at the state's poses."""
    outlines = []
    for i, obj in enumerate(world["objects"]):
        x, y, angle = state[2 + 3 * i:5 + 3 * i]
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, s], [-s, c]])  # row vectors: v @ rot = R(angle) v
        outlines += [p @ rot + (x, y) for p in block_polygons(obj)]
    return outlines


def _oracle_goals(name):
    (stage,) = json.loads((ENV_DIR / f"{name}.oracle_short.goals.json").read_text())["stages"]
    return stage


def _successes(run, mask=None):
    """Per checkpoint in STEPS, the run's successes on the 150 oracle-short goals (mask: on those
    goals alone), from each eval file's stored `success`."""
    out = []
    for k in STEPS:
        with np.load(run / "success/oracle-short-goals" / f"step{k}.npz") as z:
            success, stage, step = z["success"], int(z["ckpt_stage"]), int(z["ckpt_step"])
        assert len(success) == 150 and stage == 0 and step == k, (run, k, len(success), step)
        out.append(int(success[mask].sum()) if mask is not None else int(success.sum()))
    return np.array(out)


def _thumbnail(ax, run, name, i):
    """Eval pair i of env name's oracle-short goals: its start drawn by the env, its goal on top
    as online/video.py draws one (the objects' outlines and the agent's ring, orange over a white
    halo); for a teleport goal, the teleport's arrow from the marker to its landing spot."""
    stage = _oracle_goals(name)
    start, goal = np.array(stage["eval"][i]["start"]), np.array(stage["eval"][i]["goal"])
    frame, world = _frame(run, name, start)
    ax.imshow(frame, extent=(0, 512, 512, 0), interpolation="antialiased")
    ax.set_anchor("S")  # on its curve panel's title
    _frame_axes(ax)
    for colour, lw in (("white", 2.2), (GOAL_ORANGE, 1.0)):  # every halo, then every outline
        style = dict(fill=False, ec=colour, lw=lw, zorder=2)
        for p in _outlines(world, goal):
            ax.add_patch(plt.Polygon(p, closed=True, **style))
        ax.add_patch(plt.Circle(tuple(goal[:2]), AGENT_RADIUS, **style))
    if stage["eval_tags"][i]["teleport"]:  # the marker sends the block to `to`
        tp = world["teleport"]
        ax.annotate("", xy=tuple(tp["to"]), xytext=tuple(tp["marker"]),
                    arrowprops=dict(arrowstyle="-|>", color="#00a03c", lw=0.8, ls=(0, (3, 2)),
                                    shrinkA=3, shrinkB=3, mutation_scale=6,
                                    connectionstyle="arc3,rad=-0.3"), zorder=3)
        ax.text(500, tp["marker"][1] + 24, "marker", fontsize=6, color="#00803a", ha="right",
                va="top")
        ax.text(tp["to"][0] + 62, tp["to"][1], "landing", fontsize=6, color="#00803a",
                ha="left", va="center")


def success(data, out):
    tags = _oracle_goals("square_teleport")["eval_tags"]
    teleport = np.array([bool(t["teleport"]) for t in tags])
    assert teleport.sum() == 50, teleport.sum()
    assert [teleport[i] for _, i in SCENES[2:]] == [False, True]  # (c) not a teleport goal; (d) one
    panels = [("square", None, "(a) Square", 150),
              ("square_circle", None, "(b) Square-circle", 150),
              ("square_teleport", None, "(c) Square-teleport", 150),
              ("square_teleport", teleport,
               "(d) Square-teleport\n(only goals that\nrequire teleportation)", 50)]
    fig, axes, lax = _figure(2, len(panels), 3.55, 0.3, ratios=[1.1, 1.25], sharey="row")
    values = {"x": STEPS, "panels": []}
    for (top, ax), (env, mask, title, n), scene in zip(axes.T, panels, SCENES):
        stats = _arm_stats(data, env)
        _thumbnail(top, stats["random"]["runs"][0], *scene)
        start, arms = [], {}
        for arm, _, colour in ARMS:
            hits = np.stack([_successes(r, mask) for r in stats[arm]["runs"]])  # seeds, steps
            y = 100 * hits / n
            start += y[:, 0].tolist()
            ax.plot(STEPS, y.mean(0), color=colour, lw=1.1, zorder=3)
            ax.fill_between(STEPS, y.min(0), y.max(0), color=colour, alpha=0.15, lw=0, zorder=2)
            arms[arm] = {"successes": hits.tolist(), "mean": y.mean(0).tolist(),
                         "min": y.min(0).tolist(), "max": y.max(0).tolist()}
        level = float(np.mean(start))
        ax.axhline(level, color=MUTED, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
        _grid(ax)
        ax.set_title(title, loc="left")
        values["panels"].append({"title": title, "env": env, "goals": n, "scene": scene,
                                 "starting_model": level, "arms": arms})
    axes[1, 0].set_ylim(0, 100)
    axes[1, 0].yaxis.set_major_locator(ticker.MultipleLocator(25))
    axes[1, 0].set_ylabel("success rate (%)")
    fig.supxlabel("training steps", fontsize=7, color=INK)
    handles = _arm_handles() + [plt.Line2D([], [], color=MUTED, lw=0.8, ls=(0, (1, 1.5)),
                                           label="Starting model (step 0)")]
    _legend(lax, handles, ncol=3)
    _save(fig, out, "success", values)


def _stat_curves(ax, data, env, metric):
    """A path-stats metric's curves, the y axis from 0: per arm the seeds' mean in a band of ±1
    std (ddof=1), as the file holds them; and {arm: its values}."""
    top, drawn = 0, {}
    for (arm, _, colour), p in zip(ARMS, _arm_stats(data, env).values()):
        x, v = p["x"], p[metric]
        mean, std = np.array(v["mean"]), np.array(v["std"])
        per_seed = np.array(v["per_seed"])
        assert np.allclose(per_seed.mean(0), mean) and np.allclose(per_seed.std(0, ddof=1), std)
        ax.plot(x, mean, color=colour, lw=1.1, zorder=3)
        ax.fill_between(x, mean - std, mean + std, color=colour, alpha=0.15, lw=0, zorder=2)
        top = max(top, (mean + std).max())
        drawn[arm] = {"x": x, **v}
    _grid(ax)
    ax.set_ylim(0, 1.08 * top)
    return drawn


def pathstats(data, out):
    panels = [("square", "contact1", "Square", "square contact (% of steps)"),
              ("square", "coverage1", "Square", "square coverage (% of cells)"),
              ("square_teleport", "teleports", "Square-teleport", "teleports per 1k steps"),
              ("square_circle", "touches1-2", "Square-circle",
               "square–circle touches\nper 1k steps")]
    fig, axes, lax = _figure(1, 4, 1.95, 0.15)
    values = []
    for i, (ax, (env, metric, title, ylabel)) in enumerate(zip(axes[0], panels)):
        values.append({"env": env, "metric": metric, "arms": _stat_curves(ax, data, env, metric)})
        ax.set_ylabel(ylabel)
        ax.set_title(f"({'abcd'[i]}) {title}", loc="left")
    fig.supxlabel("training steps (end of 1,000-step window)", fontsize=7, color=INK)
    _legend(lax, _arm_handles(), ncol=5)
    _save(fig, out, "pathstats", {"panels": values})


def teleports(data, out):
    fig, axes, lax = _figure(1, 1, 1.9, 0.26, width=2.2)
    ax = axes[0, 0]
    values = _stat_curves(ax, data, "square_teleport", "teleports")
    ax.set_xlabel("training steps")
    ax.set_ylabel("teleports per 1k steps")
    lax.legend(handles=_arm_handles(lw=1.1), loc="center", ncol=3, frameon=False, fontsize=6,
               handlelength=1.0, handletextpad=0.3, columnspacing=0.6, borderaxespad=0)
    _save(fig, out, "teleports", {"arms": values})


def _snapshot(run):
    """A probe row of the run's loop steps 9,901-10,000 that shows its plan clearly: among the
    rows whose agent starts at least 150 px from the block's centre (120 px if fewer than 5 do),
    the one whose plan ends farthest from the agent's start, skipping a row whose predicted and
    true best cells both lie within 30 px of the agent. Its step, state, maps (pred, true), plan
    (the path, the agent at the plan row's start, the env steps executed) and best cells'
    distance, px, with the window's median of that distance."""
    with np.load(run / "trajectory" / "steps9501-10000.npz") as z:
        t = {k: z[k] for k in ("step", "mapped", "planned", "states", "cem_score_map",
                               "cem_score_map_true", "cem_plan_path")}
    steps, pred, true = R._paired_maps(t)
    keep = steps >= 9901
    assert keep.sum() == 100 and steps[keep][-1] == 10000, (run, keep.sum())
    steps, pred, true = steps[keep], pred[keep], true[keep]
    dist = R._map_errors(pred, true, OmegaConf.load(run / "cem.yaml").horizon)["distance"]
    rows = np.searchsorted(t["step"], steps)
    assert np.array_equal(t["step"][rows], steps) and t["mapped"][rows].all()
    k = H.execute_steps(run)
    fs = t["states"].shape[1] - 1
    horizon = t["cem_plan_path"].shape[1] // fs
    plans = []
    for i in rows:
        p = H.plan_row(t, int(i), k)
        plans.append((t["cem_plan_path"][H.plan_index(t, "cem_plan_path", p)],
                      t["states"][p, 0, :2], min(k, horizon) * fs))
    agent = t["states"][rows, 0, :2].astype(np.float64)
    block = t["states"][rows, 0, 2:4].astype(np.float64)
    apart = np.linalg.norm(agent - block, axis=1)  # px, the agent's start to the block's centre
    reach = np.array([np.linalg.norm(path[-1] - a) for (path, _, _), a in zip(plans, agent)])

    def by_agent(cells, j):  # the best cell's centre lies within 30 px of the agent
        i, c = H.best_cell(cells)
        return np.linalg.norm(np.array([(c + 0.5) * H.SIDE, (i + 0.5) * H.SIDE]) - agent[j]) < 30

    threshold = 150 if (apart >= 150).sum() >= 5 else 120
    for j in sorted(np.flatnonzero(apart >= threshold), key=lambda x: -reach[x]):
        if not (by_agent(pred[j], j) and by_agent(true[j], j)):
            break
    return (int(steps[j]), t["states"][rows[j], 0], pred[j], true[j], plans[j], float(dist[j]),
            float(np.median(dist)))


def _map_panel(ax, frame, world, state, cells, pred, true, plan):
    """One map: the env at the row's start under the map (viridis, opaque, the map's own range,
    NaN cells grey), the objects' outlines and the agent on top, the plan's path (executed: black,
    thick; the rest: white, thin; a black ring at its end); a white square on pred's best cell and
    a red ring on true's."""
    side = 512 / cells.shape[0]  # px: a cell, the grid over the env's frame
    ax.imshow(frame, extent=(0, 512, 512, 0), interpolation="antialiased")
    lo, hi = np.nanmin(cells), np.nanmax(cells)
    rgba = plt.get_cmap("viridis")(np.nan_to_num((cells - lo) / (hi - lo if hi > lo else 1.0)))
    rgba[np.isnan(cells)] = to_rgba(NAN_GREY)
    ax.imshow(rgba, extent=(0, 512, 512, 0), interpolation="nearest")
    for colour, lw in (("white", 1.4), (INK, 0.6)):  # the objects at the state's poses
        for poly in _outlines(world, state):
            ax.add_patch(plt.Polygon(poly, closed=True, fill=False, ec=colour, lw=lw, zorder=3))
    ax.add_patch(plt.Circle(tuple(state[:2]), AGENT_RADIUS, fc="royalblue", ec="white", lw=0.5,
                            zorder=3))
    path, agent, executed = plan
    pts = np.concatenate([agent[None], path])
    ax.plot(*pts[executed:].T, color="white", lw=0.8, zorder=4, path_effects=EDGE)
    ax.plot(*pts[:executed + 1].T, color=INK, lw=1.2, zorder=4, path_effects=HALO)
    ax.plot(*pts[-1], "o", ms=5, mfc="none", mec=INK, mew=1.0, zorder=5, path_effects=HALO)
    i, j = H.best_cell(pred)
    ax.add_patch(plt.Rectangle((j * side, i * side), side, side, fill=False, ec="white", lw=0.9,
                               zorder=6, path_effects=[pe.Stroke(linewidth=2.0, foreground=INK),
                                                       pe.Normal()]))
    i, j = H.best_cell(true)
    ax.plot((j + 0.5) * side, (i + 0.5) * side, "o", ms=6, mfc="none", mec=TRUE_RED, mew=1.1,
            zorder=6, path_effects=HALO)
    ax.set_xlim(0, 512)
    ax.set_ylim(512, 0)
    _frame_axes(ax)


def scoremap(data, out):
    arms = ARMS[:3]
    lab, side, gap, vgap = 0.2, 1.1, 0.05, 0.06  # in: row labels; a map; between maps; rows
    a_right = lab + 3 * side + 2 * gap
    b_left = a_right + 0.62
    b_w = WIDTH - b_left - 0.06
    top, bottom = 0.3, 0.77  # in: the part labels and titles; the colour bar and keys
    h = top + 2 * side + vgap + bottom
    fig = plt.figure(figsize=(WIDTH, h))
    stats, values = _arm_stats(data, "square"), {"maps": {}, "curves": {}, "checks": {}}
    for c, (arm, label, colour) in enumerate(arms):
        step, state, pred, true, plan, apart, median = _snapshot(stats[arm]["runs"][0])
        frame, world = _frame(stats["random"]["runs"][0], "square", state)
        for r, cells in enumerate((pred, true)):
            y0 = bottom + (1 - r) * (side + vgap)
            ax = fig.add_axes([(lab + c * (side + gap)) / WIDTH, y0 / h, side / WIDTH, side / h])
            _map_panel(ax, frame, world, state, cells, pred, true, plan)
            if r == 0:
                ax.set_title(label, fontsize=7.5, pad=3)
            if c == 0:
                ax.set_ylabel(("Predicted", "True")[r], fontsize=7.5, color=INK, labelpad=3)
        pred, true = (np.where(np.isnan(m), None, m).tolist() for m in (pred, true))
        values["maps"][arm] = {"step": step, "state": state.tolist(), "pred": pred, "true": true,
                               "plan_path": plan[0].tolist(), "executed_env_steps": plan[2],
                               "optimum_distance": apart, "window_median_distance": median}
    fig.text(0.02 / WIDTH, 1 - 0.04 / h, "(a)", fontsize=8, fontweight="bold", va="top")
    fig.text((a_right + 0.08) / WIDTH, 1 - 0.04 / h, "(b)", fontsize=8, fontweight="bold",
             va="top")
    bar_l, bar_r = lab + 0.75, a_right - 0.75  # the colour bar, under (a)
    cax = fig.add_axes([bar_l / WIDTH, (bottom - 0.16) / h, (bar_r - bar_l) / WIDTH, 0.06 / h])
    cax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap="viridis", alpha=1.0,
               extent=(0, 1, 0, 1))
    cax.set_xticks([])
    cax.set_yticks([])
    for s in cax.spines.values():
        s.set_linewidth(0.4)
        s.set_color(AXIS)
    cax.text(-0.02, 0.5, "low", transform=cax.transAxes, ha="right", va="center", fontsize=6.5)
    cax.text(1.02, 0.5, "high", transform=cax.transAxes, ha="left", va="center", fontsize=6.5)
    fig.text((bar_l + bar_r) / 2 / WIDTH, (bottom - 0.19) / h,
             "curiosity score (each map scaled to its own range)", ha="center", va="top",
             fontsize=6.5, color=INK)
    marks = [plt.Line2D([], [], lw=0, marker="s", ms=5, mfc="white", mec=INK, mew=0.9,
                        label="predicted optimum"),
             plt.Line2D([], [], color=INK, lw=1.2, label="executed"),
             plt.Line2D([], [], lw=0, marker="o", ms=5.5, mfc="none", mec=TRUE_RED, mew=1.1,
                        label="true optimum"),
             plt.Line2D([], [], color="white", lw=0.8, label="planned, not executed",
                        path_effects=EDGE),
             plt.Line2D([], [], lw=0, marker="o", ms=5, mfc="none", mec=INK, mew=1.0,
                        label="plan end", path_effects=HALO)]
    fig.legend(handles=marks, loc="upper center", ncol=3, frameon=False, fontsize=6.5,
               bbox_to_anchor=((lab + a_right) / 2 / WIDTH, (bottom - 0.36) / h), handlelength=1.6,
               handletextpad=0.4, columnspacing=1.0, labelspacing=0.25, borderaxespad=0)
    entries = json.loads((data / SCOREMAP / "square" / "all.json").read_text())["arms"].values()
    d = {}
    for arm, *_ in arms:  # the arm's entry holds the figure's runs; heatmaps.py's checks on them
        names = [r.name for r in stats[arm]["runs"]]
        (d[arm],) = [a for a in entries if [Path(r).name for r in a["runs"]] == names]
        checks = [H.checks(r) for r in stats[arm]["runs"]]
        checks = {key: np.stack([v[key] for v in checks]) for key in checks[0]}  # seeds, windows
        assert np.allclose(checks["optimum_distance"], d[arm]["distance"]["per_seed"]), arm
        values["checks"][arm] = {key: v.tolist() for key, v in checks.items()}
    floor = 10.0 ** np.floor(np.log10(min(min(d[a]["gap"]["mean"]) for a, *_ in arms)))
    hb = (2 * side + vgap - 0.2) / 2  # in: a (b) panel; 0.2 between them for the lower's title
    axes = []
    for r, (metric, title, ylabel) in enumerate(
            (("gap", "Estimation error", "curiosity metric\nestimation error"),
             ("plan_to_pred", "CEM planning error", "distance to optimal\ndestination (px)"))):
        y0 = h - top - hb if r == 0 else bottom
        ax = fig.add_axes([b_left / WIDTH, y0 / h, b_w / WIDTH, hb / h],
                          sharex=axes[0] if axes else None)
        for arm, _, colour in arms:
            x = d[arm]["x"]
            if metric == "gap":
                mean, std = np.array(d[arm]["gap"]["mean"]), np.array(d[arm]["gap"]["std"])
            else:
                per_seed = np.array(values["checks"][arm][metric])
                mean, std = per_seed.mean(0), per_seed.std(0, ddof=1)
            lo, hi = mean - std, mean + std
            if metric == "gap":
                lo = np.maximum(lo, floor)
            ax.plot(x, mean, color=colour, lw=1.1, marker="o", ms=2, zorder=3)
            ax.fill_between(x, lo, hi, color=colour, alpha=0.15, lw=0, zorder=2)
            values["curves"].setdefault(metric, {})[arm] = {"x": x, "mean": mean.tolist(),
                                                            "std": std.tolist()}
        _grid(ax)
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        axes.append(ax)
    axes[0].set_yscale("log")
    axes[0].set_ylim(bottom=floor)
    axes[0].yaxis.set_major_locator(ticker.LogLocator(numticks=10))
    axes[0].yaxis.set_minor_formatter(ticker.NullFormatter())
    axes[0].tick_params(labelbottom=False)
    axes[1].set_ylim(bottom=0)
    axes[1].set_xlabel("training steps")
    fig.legend(handles=_arm_handles(arms, lw=1.1), loc="upper center", ncol=1, frameon=False,
               fontsize=6.5, bbox_to_anchor=((b_left + b_w / 2) / WIDTH, (bottom - 0.34) / h),
               handlelength=1.4, handletextpad=0.4, labelspacing=0.2, borderaxespad=0)
    _save(fig, out, "scoremap", values, dpi=300)


def _window(run):
    """Loop steps FIRST..FIRST + WINDOW - 1 of a run: its trajectory files' tables, joined."""
    tables = []
    for a in range(FIRST, FIRST + WINDOW, TRAJECTORY_STEPS_PER_FILE):
        f = run / "trajectory" / f"steps{a}-{a + TRAJECTORY_STEPS_PER_FILE - 1}.npz"
        with np.load(f) as z:  # the fields drawn alone, not the CEM record
            tables.append({k: z[k] for k in ("step", "states", "contacts", "put_backs")})
    t = {k: np.concatenate([x[k] for x in tables]) for k in tables[0]}
    assert t["step"].tolist() == list(range(FIRST, FIRST + WINDOW)), run  # the window exactly
    assert np.array_equal(t["states"][:-1, -1], t["states"][1:, 0]), run  # rows join up
    return t


def _segments(xy, shift=0.0):
    """Per env step, (from, to) px, (env steps, 2, 2): xy (rows, fs + 1, 2), each step's end less
    its put-back shift (rows, fs, 2), so no segment crosses a jump."""
    return np.stack([xy[:, :-1], xy[:, 1:] - shift], 2).reshape(-1, 2, 2)


def _panel_paths(t, n, teleport):
    """A panel's paths and numbers: the agent's segments, each object's, the share of env steps
    the agent touches any object, and the env steps that teleported (in a world with a teleport:
    left out of the segments)."""
    st = t["states"]  # (rows, fs + 1, D): agent xy, then x, y, angle per object, agent velocity
    agent = _segments(st[..., :2])
    objects = [_segments(st[..., 2 + 3 * i:4 + 3 * i], t["put_backs"][:, :, i]) for i in range(n)]
    touch = ~np.isnan(t["contacts"][:, :, 0, 1:1 + n, 0])  # (rows, fs, n)
    jumped = np.zeros(len(agent), bool)
    if teleport:  # the step starts by moving a block to `to`, the agent by the same vector
        for s in objects:
            jumped |= np.linalg.norm(s[:, 1] - s[:, 0], axis=1) > R.JUMP
        agent, objects = agent[~jumped], [s[~jumped] for s in objects]
    return agent, objects, float(touch.any(-1).mean()), int(jumped.sum())


def _coverage(t, n):
    """Path stats' coverage (readout.py's _path_stats) over a window's states alone: the share of
    the CELLS x CELLS cells over the arena (WALLS' inner faces) that the agent's centre, and any
    object's centre (their union), is in at some state: the first row's start, then every env
    step's end."""
    st = t["states"].astype(np.float64)
    xy = np.stack([st[..., :2], *(st[..., 2 + 3 * i:4 + 3 * i] for i in range(n))], 2)
    at = np.concatenate([xy[:1, 0], xy[:, 1:].reshape(-1, n + 1, 2)])  # (states, n + 1, 2)
    cell = np.clip((at - WALLS[0]) // ((WALLS[1] - WALLS[0]) / R.CELLS), 0, R.CELLS - 1).astype(int)
    ids = cell[..., 1] * R.CELLS + cell[..., 0]
    return len(np.unique(ids[:, 0])) / R.CELLS**2, len(np.unique(ids[:, 1:])) / R.CELLS**2


def _path(ax, seg, colours, width):
    """Segments coloured light to dark by env step."""
    cmap = LinearSegmentedColormap.from_list("ramp", colours)
    ax.add_collection(LineCollection(seg, colors=cmap(np.linspace(0, 1, len(seg))),
                                     linewidths=width, capstyle="round", rasterized=True))


def _arena(ax):
    ax.set_xlim(0, 512)
    ax.set_ylim(512, 0)  # the env's y points down
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#e1e0d9")
        s.set_linewidth(0.5)
    ax.add_patch(plt.Rectangle((WALLS[0], WALLS[0]), WALLS[1] - WALLS[0], WALLS[1] - WALLS[0],
                               fill=False, ec="#666666", lw=0.8))


def paths(data, out):
    marker_colour = np.array(pusht_env.MARKER_COLOR) / 255
    left, right, gap, top = 0.22, 0.02, 0.07, 0.6  # in
    side = (WIDTH - left - right - 4 * gap) / 5
    stats_in, vgap = 0.23, 0.05  # in: the contact and coverage lines under a cell; between rows
    pitch = side + stats_in + vgap
    h = top + 3 * pitch
    fig = plt.figure(figsize=(WIDTH, h))
    last, names_all, values = FIRST + WINDOW - 1, [], {"steps": [FIRST, FIRST + WINDOW - 1]}
    for r, env in enumerate(ENVS):
        stats = _arm_stats(data, env)
        setup = OmegaConf.load(stats["random"]["runs"][0] / ".hydra/config.yaml").environment.setup
        names = [o.shape for o in setup.objects]
        names_all += [n for n in names if n not in names_all]
        teleport = setup.get("teleport")
        for c, (arm, label, _) in enumerate(ARMS):
            run = stats[arm]["runs"][0]
            y0 = h - top - r * pitch - side
            ax = fig.add_axes([(left + c * (side + gap)) / WIDTH, y0 / h, side / WIDTH, side / h])
            _arena(ax)
            if teleport is not None:  # the marker, as the env draws it: a green square
                (mx, my), size = teleport.marker, pusht_env.MARKER_SIZE
                ax.add_patch(plt.Rectangle((mx - size / 2, my - size / 2), size, size,
                                           color=marker_colour, lw=0, zorder=0.5))
            t = _window(run)
            agent, objects, contact, jumps = _panel_paths(t, len(names), teleport is not None)
            _path(ax, agent, BLUE, 0.3)
            for seg, ramp in zip(objects, RAMPS):
                _path(ax, seg, ramp, 1.0)
                ax.plot(*seg[-1, 1], "o", ms=3, color=ramp[-1], mec="white", mew=0.5)
            cov_agent, cov_objects = _coverage(t, len(names))
            assert 100 * cov_agent <= stats[arm]["coverage0"]["per_seed"][0][-1] + 1e-9, run
            ax.text(0.5, -0.03, f"contact {contact:.0%}\ncoverage {cov_agent:.0%} / "
                    f"{cov_objects:.0%}", transform=ax.transAxes, ha="center", va="top",
                    fontsize=6.5, color=MUTED, linespacing=1.15)
            values.setdefault(env, {})[arm] = {
                "run": f"{run.parent.name}/{run.name}", "contact": contact,
                "coverage_agent": cov_agent, "coverage_objects": cov_objects, "teleports": jumps}
            if r == 0:
                ax.set_title(label, fontsize=7.5, pad=3)
            if c == 0:
                ax.set_ylabel(ENVS[env], fontsize=7.5, color=INK, labelpad=3)
    name_in, bar_in, bar_h, sep = 0.34, 0.85, 0.07, 0.16  # in: a key entry's name, its bar, gap
    x = (WIDTH - 3 * (name_in + bar_in + sep) - 0.85) / 2  # the key row centred (marker: 0.85)
    for ramp, name in zip([BLUE, *RAMPS], ["agent", *names_all]):  # a ramp's bar, by step
        bax = fig.add_axes([(x + name_in) / WIDTH, 1 - (0.05 + bar_h) / h, bar_in / WIDTH,
                            bar_h / h])
        bax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", extent=(0, 1, 0, 1),
                   cmap=LinearSegmentedColormap.from_list("ramp", ramp))
        bax.set_axis_off()
        fig.text((x + name_in - 0.04) / WIDTH, 1 - (0.05 + bar_h / 2) / h, name, ha="right",
                 va="center", fontsize=7)
        for end, label, ha in ((0, f"step {FIRST:,}", "left"), (1, f"{last:,}", "right")):
            bax.text(end, -0.5, label, transform=bax.transAxes, ha=ha, va="top", fontsize=6,
                     color=MUTED)
        x += name_in + bar_in + sep
    fig.add_artist(plt.Line2D([(x + 0.05) / WIDTH], [1 - (0.05 + bar_h / 2) / h], marker="s",
                              ms=4, lw=0, color=marker_colour, transform=fig.transFigure))
    fig.text((x + 0.12) / WIDTH, 1 - (0.05 + bar_h / 2) / h, "teleport marker", ha="left",
             va="center", fontsize=7)
    fig.text(0.5, 1 - 0.27 / h, "contact: % of env steps touching an object;  coverage: % of "
             f"{R.CELLS} × {R.CELLS} arena cells visited (agent / objects)",
             ha="center", va="top", fontsize=6.5, color=MUTED)
    _save(fig, out, "paths", values, dpi=400)


FIGURES = {f.__name__: f for f in (paths, success, teleports, scoremap, pathstats)}


def main():
    parser = argparse.ArgumentParser(description="The report's figures; see the docstring.")
    parser.add_argument("figures", nargs="*", help=f"default: all, {', '.join(FIGURES)}")
    parser.add_argument("--data", type=Path, default=REPO,
                        help="the dir that holds eval_outputs/online/ and results/")
    parser.add_argument("--out", type=Path, default=REPO / "results/paper-figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.figures or FIGURES:
        FIGURES[name](args.data, args.out)


if __name__ == "__main__":
    main()
