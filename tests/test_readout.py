"""analysis/readout.py reads the run logs (online/trajectory.py's writers make them here) into:
1. the suite figure: each checkpoint counts on the stage current at its step: success from its
   success file, the held-out loss of that stage (from its rows, or from a file converted without
   rows, alike), and the released model's level per
   stage from step 0; the agent's movement (its mean and std) and contact ratio per object over
   each window of 100 loop steps, on the stage its last step plays in; a released model's dir and
   an oracle dir give a level per stage, drawn alone beside a pending column, and a one-object
   world leaves object 2's panel blank; a refinement (novelty_recent) draws in its parent's
   colour, dashed; every curve and the legend draw 1-pt lines alone, save a stage's lone point,
   marked; the released and oracle levels draw at 0.75 and 0.6 pt; a policy's seeds draw their
   mean in a band from their min to their max (none for one seed), row 1's end label giving their
   count; with --split, rows 3-6 draw a panel per split, 1/k of the row's height, of its policies
   alone on one y-range, the row's y-label and note at the middle of its panels, and a policy in
   no split fails; each panel's compact legend names the families it draws, an entry each by
   its first word in its base colour, a policy of another hue its own; the figure, each column
   and each panel have their titles;
2. the video, one run's or one eval's: each frame from its row: a run's loop steps a frame per
   env step; an eval's goals back to back, each in a fixed slot of its max_iter's
   states, holding its last row's end past it, so two evals rendered apart align frame by
   frame; a row's executed path, stopping where the env restarts; the green border
   from the end of the row that reached the goal to its episode's end, the red one for 25 env
   steps after a kick; with --cem one env panel: a planned row's candidates' paths in ascending
   score rank, the best on top, one not finite skipped, and the plan's marks; a contact run's
   chart stands right of the env, as tall, x over the configured steps, its curve drawn to the
   frame's step alone, so parts rendered apart match the whole's frames bit for bit; a goal the
   eval counts as success shows the badge in all its frames, a failed one in none;
3. an eval's latent distance to its goal on a third plot, per state of the goal's slot;
4. --scale's frames keep even sides;
5. pathstats: per window, the agent's contact with each object, each body's path less its
   put-back shifts and without a teleport's env steps, the teleports, the blocks' touches counted
   where they start, and each body's coverage up to the window's end; a policy's seeds as their
   mean in a band of ±1 std (ddof=1), its n in the legend.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import json

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf
from matplotlib.collections import PolyCollection
from matplotlib.legend import Legend

from analysis import readout as R
from online.environment import ENV_DIR, stage_world
from online.trajectory import save_config, save_heldout, save_success, save_trajectory

STEPS, HELD = (0, 200, 400), {0: (0.10, 0.50), 200: (0.20, 0.60), 400: (0.30, 0.70)}  # stage0, 1
FS = 5  # env steps per row
F32 = lambda v: float(np.float32(v))  # noqa: E731  a loss as the held-out file stores it
SQUARE_GROWING = OmegaConf.load(ENV_DIR / "square_growing.yaml")


def _touch(j):
    """Whether the agent touches the square and the circle at env step j, of the windows' 500
    each: the square in 175, 50 (the 100 env steps from 450 cross a window's end), 100 and 0; the
    circle in 0, 0, 250 and 500."""
    return [j < 125 or 450 <= j < 550 or 1000 <= j < 1100, 1000 <= j < 1250 or j >= 1500]


def _move(j):
    """The agent's move at env step j, (dx, dy) px, of the windows' 500 env steps each: 5 in 100
    of the first (50 just before its end) and 0 in the rest; 15 in 250, then 5; 5 in all; 15 in
    250, then 5."""
    if 500 <= j < 750 or 1500 <= j < 1750:
        return (9, 12)
    return (3, 4) if j < 50 or 450 <= j < 500 or 750 <= j < 1500 or j >= 1750 else (0, 0)


def _run(path, shapes=("square", "circle"), counts=(1, 2, 3), scale=1, converted=False):
    """A 400-step run whose world changes at step 200: its config, success files (counts of 4
    successes at STEPS), held-out files (HELD, x scale after step 0; a segment per stage, a row
    without a window then one with; converted: no rows, its stage_z_visual_loss) and trajectory
    rows (the agent's moves x scale, its contacts)."""
    (path / ".hydra").mkdir(parents=True)
    change = {"at": 0.5, "change": "grow", "object": 0, "seed": 0}
    environment = {"name": "square_growing", "setup": {"objects": [{"shape": s} for s in shapes]},
                   "curriculum": [change], "heldout": "square_growing.heldout.json"}
    cfg = {"steps": 400, "environment": environment}
    (path / ".hydra" / "config.yaml").write_text(yaml.safe_dump(cfg))
    for step, k in zip(STEPS, counts):  # k of 4 successes, on stage 0 at step 0 alone
        save_success(path / "success" / f"step{step}.npz", [True] * k + [False] * (4 - k),
                     ckpt_step=step, ckpt_stage=int(step >= 200))
    for step, losses in HELD.items():
        losses = [v * (scale if step else 1) for v in losses]
        rows = [{"stage": s, "episode": 0, "z_visual_loss": z} for s, v in enumerate(losses)
                for z in (np.nan, v)]
        fields = {"stage_z_visual_loss": losses} if converted else {}
        save_heldout(path / "heldout" / f"step{step}.npz", () if converted else rows,
                     latent_std=[0.0, 0.0], latent_erank=[1.0, 1.0], **fields)
    moves = [(0, 0)] + [_move(j) for j in range(FS * cfg["steps"])]
    xy = np.cumsum(scale * np.array(moves), axis=0)
    n, rows = len(shapes), []
    for step in range(1, cfg["steps"] + 1):
        js = range(FS * (step - 1), FS * step)
        states = np.zeros((FS + 1, 4 + 3 * n), np.float32)
        states[:, :2] = xy[js[0] : js[-1] + 2]  # the state before the step, then one per env step
        contacts = np.full((FS, n + 2, n + 2, 2), np.nan, np.float32)
        for e, j in enumerate(js):
            for k, touched in enumerate(_touch(j)[:n]):
                if touched:
                    contacts[e, 0, k + 1] = contacts[e, k + 1, 0] = 10.0
        rows.append({"step": step, "states": states, "contacts": contacts,
                     "actions": np.zeros((FS, 2), np.float32)})
    for first in range(0, len(rows), 150):  # files of 150 rows: load joins them
        save_trajectory(path, rows[first : first + 150])
    return path


def _oracle(path, worlds=SQUARE_GROWING):
    """oracle_eval_hanqi.py's dir for square_growing (worlds: the environment whose worlds its
    config holds): 3, then 4 of 4 goals; and an unknown-kicks variant, which the figure leaves
    out."""
    stages = len(worlds.curriculum) + 1
    save_config(path / "config.yaml", {"seed": 100, "future_kicks": "known",
                                       "world": {s: stage_world(worlds, s) for s in range(stages)}})
    for s, k in ((0, 3), (1, 4)):
        save_success(path / "success" / f"stage{s}.npz", [True] * k + [False] * (4 - k),
                     ckpt_stage=s)
    save_success(path / "success" / "kicks-unknown" / "stage2.npz", [False] * 4, ckpt_stage=2)
    return path


def test_curves_count_each_step_on_its_stage(tmp_path, monkeypatch):
    run = _run(tmp_path / "contact-square_growing_seed0")
    points, released = R.curves(run)
    windows = ([100, 200], [300, 400])  # a point per 100 loop steps; 200 plays stage 0
    assert points == {"success": {0: ([0], [1]), 1: ([200, 400], [2, 3])},
                      "heldout": {0: ([0], [F32(0.10)]), 1: ([200, 400], [F32(0.6), F32(0.7)])},
                      "movement_mean": {0: (windows[0], [1.0, 10.0]), 1: (windows[1], [5.0, 10.0])},
                      "movement_std": {0: (windows[0], [2.0, 5.0]), 1: (windows[1], [0.0, 5.0])},
                      "contact1": {0: (windows[0], [0.35, 0.10]), 1: (windows[1], [0.20, 0.0])},
                      "contact2": {0: (windows[0], [0.0, 0.0]), 1: (windows[1], [0.50, 1.0])}}
    assert released == {"success": {0: 1}, "heldout": {0: F32(0.10), 1: F32(0.50)}}
    converted = R.curves(_run(tmp_path / "converted", converted=True))  # held-out without rows
    assert converted[0]["heldout"] == points["heldout"] and converted[1] == released
    started = tmp_path / "prederror-square_growing_seed0"  # its step-0 held-out file alone
    (started / ".hydra").mkdir(parents=True)
    (started / ".hydra" / "config.yaml").write_text((run / ".hydra" / "config.yaml").read_text())
    save_heldout(started / "heldout" / "step0.npz",
                 [{"stage": 0, "episode": 0, "z_visual_loss": 0.1},
                  {"stage": 1, "episode": 0, "z_visual_loss": 0.5}],
                 latent_std=[0.0, 0.0], latent_erank=[1.0, 1.0])
    figs = []
    monkeypatch.setattr(R.plt, "close", figs.append)
    R.figure(tmp_path / "suite", [f"contact:square_growing={run}",
                                  f"novelty_recent:square_growing={run}",
                                  f"prederror_cap50:square_growing={started}",
                                  f"released:square_growing={run}"])
    assert (tmp_path / "suite.png").exists()
    success, heldout, mean, std, contact1, contact2 = figs[-1].axes  # figure closes it last
    assert [t.get_text() for t in mean.texts] == ["grow", "10.0", "10.0"]  # each curve's end
    assert [t.get_text() for t in std.texts] == ["grow", "5.0", "5.0"]
    assert [t.get_text() for t in contact1.texts] == ["grow", "0.00", "0.00"]
    assert [t.get_text() for t in contact2.texts] == ["grow", "1.00", "1.00"]
    scored = ("contact", "novelty_recent")  # stage 0: step 0 alone, then two steps in stage 1
    assert _segments(success) == [_segment(p, n) for p in scored for n in (1, 2)]
    assert _segments(heldout) == [_segment(p, n) for p in scored for n in (1, 2)] + [
        _segment("prederror_cap50", 1)]
    for ax in (mean, std, contact1, contact2):  # two windows per stage
        assert _segments(ax) == [_segment(p, 2) for p in scored for _ in (0, 1)]
    legend = {line.get_label(): (line.get_color(), line.get_linestyle(), line.get_linewidth(),
                                 line.get_marker()) for line in figs[-1].legends[0].get_lines()}
    assert {p: legend[p] for p in POLICIES} == {p: _segment(p, 2)[:4] for p in POLICIES}


POLICIES = ("contact", "novelty_recent", "prederror_cap50")


def _segment(policy, n):
    """A policy's curve on a stage of n points: (colour, line style, width, marker, marker face,
    n), a 1-pt line in its parent's colour, solid or a refinement's dashed, alone save a lone
    point's marker, filled or a refinement's hollow."""
    parent = policy.split("_")[0]
    colour = R.CATEGORICAL[R.ORDER.index(parent)]
    face = colour if policy == parent else R.SURFACE
    return colour, "-" if policy == parent else "--", 1, "o" if n == 1 else "None", face, n


def _segments(ax):
    """The policies' curves in a panel, a line per stage in drawing order, as _segment gives
    them."""
    colours = {_segment(p, 2)[0] for p in POLICIES}
    return [(line.get_color(), line.get_linestyle(), line.get_linewidth(), line.get_marker(),
             line.get_markerfacecolor(), len(line.get_xdata()))
            for line in ax.get_lines() if line.get_color() in colours]


def test_released_and_oracle_draw_each_stage(tmp_path, monkeypatch):
    run = _run(tmp_path / "released-square_growing", shapes=("square",))
    assert R.released(run) == {"success": {0: 1, 1: 3},  # step 400's file last
                               "heldout": {0: F32(0.10), 1: F32(0.50)}}
    oracle = _oracle(tmp_path / "oracle")
    assert R.oracle(oracle, "square_growing") == {0: [True] * 3 + [False], 1: [True] * 4}
    other = _oracle(tmp_path / "other", OmegaConf.load(ENV_DIR / "square_circle.yaml"))
    with pytest.raises(AssertionError, match="not square_growing's oracle"):
        R.oracle(other, "square_growing")
    figs = []
    monkeypatch.setattr(R.plt, "close", figs.append)
    R.figure(tmp_path / "step0", [f"released:square_growing={run}",
                                  f"oracle:square_growing={oracle}",
                                  "pending:square_circle_kick=pending"])
    assert (tmp_path / "step0.png").exists()
    success, heldout, mean, std, contact1, contact2 = figs[-1].axes[0::2]  # square_growing's
    legend = [t.get_text() for t in success.get_legend().get_texts()]
    assert legend == ["released 1 · 3", "oracle 3 · 4"]
    widths = [line.get_linewidth() for line in success.get_legend().get_lines()]
    assert widths == [0.75, 0.6]  # released, oracle: half a curve's width or less
    assert [c.get_linewidth()[0] for c in success.collections] == [0.75] * 2 + [0.6] * 2
    assert contact1.axison and not contact2.axison  # one object: no object 2


def test_seeds_draw_their_mean_in_a_min_max_band(tmp_path, monkeypatch):
    seeds = [_run(tmp_path / f"contact-square_growing_seed{k}", counts=counts, scale=k + 1)
             for k, counts in enumerate(((1, 2, 4), (1, 4, 1), (1, 3, 1)))]
    one = _run(tmp_path / "novelty-square_growing_seed0")  # 1, 2, 3 successes; one seed
    figs = []
    monkeypatch.setattr(R.plt, "close", figs.append)
    args = [f"contact:square_growing={run}" for run in seeds] + [f"novelty:square_growing={one}"]
    R.figure(tmp_path / "seeds", args)
    success, heldout, mean, std, contact1, contact2 = figs[-1].axes
    assert [t.get_text() for t in success.texts] == ["grow", "square_growing", "2 (n=3)",
                                                     "3 (n=1)"]  # the change, column, ends
    assert _means(success) == [([0], [1]), ([200, 400], [3, 2])]  # contact: the seeds' mean
    assert _bands(success) == [{0: (1, 1)}, {200: (2, 4), 400: (1, 4)}]  # min, max; novelty none
    assert _means(heldout) == [([0], [0.1]), ([200, 400], [1.2, 1.4])]
    assert _bands(heldout) == [{0: (0.1, 0.1)}, {200: (0.6, 1.8), 400: (0.7, 2.1)}]
    assert _means(mean) == [([100, 200], [2, 20]), ([300, 400], [10, 20])]  # moves x1, x2, x3
    assert _bands(mean) == [{100: (1, 3), 200: (10, 30)}, {300: (5, 15), 400: (10, 30)}]
    assert _bands(std) == [{100: (2, 6), 200: (5, 15)}, {300: (0, 0), 400: (5, 15)}]
    for ax, ys in ((contact1, ([0.35, 0.1], [0.2, 0])), (contact2, ([0, 0], [0.5, 1]))):
        curve = [([100, 200], ys[0]), ([300, 400], ys[1])]  # the same contacts in every seed
        assert _means(ax) == curve
        assert _bands(ax) == [{x: (y, y) for x, y in zip(*c)} for c in curve]  # of no width
    (seeds[2] / "success" / "step400.npz").unlink()  # a seed still scoring
    with pytest.raises(AssertionError, match="seeds with other steps: success"):
        R.figure(tmp_path / "seeds", args)


def test_splits_draw_rows_3_to_6_a_panel_per_group(tmp_path, monkeypatch):
    runs = {p: _run(tmp_path / p, scale=k + 1) for k, p in enumerate(POLICIES)}  # moves x1, x2, x3
    one = _run(tmp_path / "one", shapes=("square",))
    args = [f"{p}:one={one}" for p in POLICIES] + [f"{p}:two={runs[p]}" for p in POLICIES]
    splits = ["--split", "contact,empowerment", "--split", "prederror_cap50", "--split",
              "novelty_recent"]  # a split may name a policy no environment has
    figs = []
    monkeypatch.setattr(R.plt, "close", figs.append)
    R.figure(tmp_path / "split", args + splits)
    axes = np.array(figs[-1].axes).reshape(-1, 2)  # (rows, columns)
    assert axes[0, 0].get_subplotspec().get_gridspec().get_height_ratios() == [3, 3] + [1] * 12
    groups = [{"contact"}, {"prederror_cap50"}, {"novelty_recent"}]
    assert [_drawn(ax) for ax in axes[:, 1]] == [set(POLICIES)] * 2 + groups * 4
    assert len({ax.get_ylim() for ax in axes[2:5, 1]}) == 1  # one y-range for a row's panels
    assert [bool(ax.get_ylabel()) for ax in axes.T.flat] == (
        [True] * 2 + [True, False, False] * 3 + [False] * 3  # one object: no contact2 label
        + [False] * 11 + [True, False, False])
    texts = [(axes[r, 0].yaxis.label, axes[r : r + 3, 0]) for r in (2, 5, 8)] + [
        (axes[11, 1].yaxis.label, axes[11:, 1]), (axes[11, 0].texts[0], axes[11:, 0])]
    for text, panels in texts:  # the y-labels and the note at the middle of their panels
        top, low = panels[0].get_window_extent(), panels[-1].get_window_extent()
        y = text.get_transform().transform(text.get_position())[1]
        assert abs(y - (top.y1 + low.y0) / 2) < 1
    with pytest.raises(AssertionError, match="novelty_recent: in 0 --split groups"):
        R.figure(tmp_path / "split", args + splits[:4])


def test_each_panel_names_its_policy_families(tmp_path, monkeypatch):
    """A panel's compact legend: an entry per family drawn in it, its parents' first word in its
    base colour: novelty_recent's novelty; prederror and prederror_plan20_do5, a slot of its own
    in a darker shade (the long-plan's), one prederror in prederror's colour, though the shade
    draws first. A hybrid of another hue (novelty_prederror, pink) keeps its own entry. A split's
    panel names its group's alone."""
    slot = len(R.ORDER)
    shade, pink = "#aa3b01", R.CATEGORICAL[4]  # the long-plan's prederror_plan20 colour; a hybrid's
    monkeypatch.setattr(R, "ORDER", R.ORDER + ["prederror_plan20_do5", "novelty_prederror"])
    monkeypatch.setattr(R, "CATEGORICAL", R.CATEGORICAL[:slot] + [shade, pink])
    run = _run(tmp_path / "run")
    policies = ["contact", "novelty_recent", "prederror_plan20_do5", "prederror",
                "novelty_prederror"]
    args = [f"{p}:square_growing={run}" for p in policies]
    splits = ["--split", ",".join(policies[:2]), "--split", ",".join(policies[2:])]
    figs = []
    monkeypatch.setattr(R.plt, "close", figs.append)
    R.figure(tmp_path / "families", args + splits)
    colours = {p: R.CATEGORICAL[R.ORDER.index(p)] for p in ("contact", "novelty", "prederror")}
    colours["novelty_prederror"] = pink
    every = list(colours)
    groups = [["contact", "novelty"], ["prederror", "novelty_prederror"]]
    assert len(figs[-1].axes) == 10  # rows 1-2, then rows 3-6 a panel per split
    for ax, names in zip(figs[-1].axes, [every] * 2 + groups * 4):
        (legend,) = [a for a in ax.artists if isinstance(a, Legend)]
        assert [t.get_text() for t in legend.get_texts()] == names
        assert [h.get_color() for h in legend.get_lines()] == [colours[n] for n in names]


def test_titles_name_the_figure_its_columns_and_panels(tmp_path, monkeypatch):
    """The figure's title, Exploration runs; a column's, its environment above its top panel's,
    below the figure's; a panel's, its row's, a contact row's by its object's shape, a split's
    with its group (the first standard arms, the others variants). With the success row alone,
    on evals of a named goal set: MPC success, oracle-short goals, the column's goal count left
    out, though a _panel wrapper reads the full name off the top panel (the long-plan's)."""
    run = _run(tmp_path / "run")
    figs = []
    monkeypatch.setattr(R.plt, "close", figs.append)
    args = [f"contact:square_growing={run}", f"novelty_recent:square_growing={run}"]
    R.figure(tmp_path / "titles", args + ["--split", "contact", "--split", "novelty_recent"])
    rows = ["Movement mean", "Movement std", "Square contact", "Circle contact"]
    assert [t.get_text() for t in figs[-1].texts] == ["Exploration runs"]
    assert [ax.get_title(loc="left") for ax in figs[-1].axes] == (
        ["MPC success", "Held-out prediction error"]
        + [f"{row}, {group}" for row in rows for group in ("standard arms", "variants")])
    full = figs[-1]  # figs[0] may be pyplot's close("all") as it picks its backend
    points = R.curves(run)  # read under every row, as a success-row caller reads them
    monkeypatch.setattr(R, "curves", lambda _: points)
    monkeypatch.setattr(R, "METRICS", {"success": R.METRICS["success"]})
    seen, draw = [], R._panel

    def panel(ax, *args):  # read the column's name as the long-plan's suite.py does
        seen.append(ax.get_title(loc="left"))
        return draw(ax, *args)

    monkeypatch.setattr(R, "_panel", panel)
    (run / "success" / "config.yaml").write_text("goal_set: oracle_short\n")
    R.figure(tmp_path / "short", [f"contact:square_growing: teleport goals (2 of 4)={run}"])
    assert [t.get_text() for t in figs[-1].texts] == ["MPC success, oracle-short goals"]
    assert seen == ["square_growing: teleport goals (2 of 4)"]
    for fig, name in zip([full, figs[-1]], ["square_growing", "square_growing: teleport goals"]):
        ax, renderer = fig.axes[0], fig.canvas.get_renderer()
        (column,) = [t for t in ax.texts if t.get_text() == name]
        title = column.xycoords  # the artist it sits on
        assert title.get_text() == "MPC success"
        box = column.get_window_extent(renderer)
        assert title.get_window_extent(renderer).y1 < box.y0
        assert box.y1 < fig.texts[0].get_window_extent(renderer).y0  # below the figure's title


def _drawn(ax):
    """The policies with a curve in a panel, by colour."""
    colours = {_segment(p, 2)[0]: p for p in POLICIES}
    return {colours[line.get_color()] for line in ax.get_lines() if line.get_color() in colours}


def _means(ax):
    """Contact's curve in a panel, a (steps, values) per stage, rounded to 6 places."""
    colour = _segment("contact", 2)[0]
    return [(list(line.get_xdata()), [round(float(v), 6) for v in line.get_ydata()])
            for line in ax.get_lines() if line.get_color() == colour]


def _bands(ax):
    """A panel's bands, one per stage in drawing order: {step: (min, max)}, rounded to 6
    places."""
    bands = []
    for c in ax.collections:
        if isinstance(c, PolyCollection):
            v = c.get_paths()[0].vertices
            ys = {x: v[v[:, 0] == x, 1] for x in np.unique(v[:, 0])}
            bands.append({int(x): (round(y.min(), 6), round(y.max(), 6)) for x, y in ys.items()})
    return bands


C = (R.WALLS[1] - R.WALLS[0]) / R.CELLS  # px, a coverage cell's side


def _path_run(path, seed=0, agent=1):
    """A 4-step run of square and circle with a teleport, its states at cells' centres: the agent
    moves `agent` cells right per env step to env step 10, then holds; the square a cell down per
    env step to 10, env step 5's put-back moving it 2 cells left too, then holds, then a cell
    left per env step from 15; env step 14 teleports the square and the agent 20 cells down; the
    circle holds. The agent touches the square in env steps 0-3 and 10-11; the blocks touch in
    3-5, 8-12 and 15."""
    (path / ".hydra").mkdir(parents=True)
    setup = {"objects": [{"shape": "square"}, {"shape": "circle"}],
             "teleport": {"marker": [429, 423], "to": [107, 112]}}
    cfg = {"seed": seed, "steps": 4,
           "environment": {"name": "square_circle", "setup": setup, "curriculum": []}}
    (path / ".hydra" / "config.yaml").write_text(yaml.safe_dump(cfg))
    moves, shifts = np.zeros((4 * FS, 3, 2)), np.zeros((4 * FS, 3, 2))  # cells: agent, objects
    moves[:10, 0], moves[:10, 1], shifts[5, 1] = (agent, 0), (0, 1), (-2, 0)
    moves[14, :2], moves[15:, 1] = (0, 20), (-1, 0)
    cells = np.cumsum(np.concatenate([[[(2, 2), (19, 9), (30, 30)]], moves + shifts]), 0)
    xy = R.WALLS[0] + (cells + 0.5) * C  # (states, bodies, 2) px
    touch = np.zeros((4 * FS, 4, 4), bool)  # per env step: agent, square, circle, walls
    touch[[0, 1, 2, 3, 10, 11], 0, 1] = touch[[3, 4, 5, 8, 9, 10, 11, 12, 15], 1, 2] = True
    rows = []
    for step in range(1, 5):
        js = range(FS * (step - 1), FS * step)
        states = np.zeros((FS + 1, 10), np.float32)  # agent xy, x y angle per object, velocity
        states[:, [0, 1, 2, 3, 5, 6]] = xy[js[0] : js[-1] + 2].reshape(FS + 1, 6)
        contacts = np.full((FS, 4, 4, 2), np.nan, np.float32)
        for e, j in enumerate(js):
            for a, b in zip(*np.nonzero(touch[j])):
                contacts[e, a, b] = contacts[e, b, a] = 10.0
        rows.append({"step": step, "states": states, "contacts": contacts,
                     "put_backs": shifts[js, 1:] * C, "actions": np.zeros((FS, 2), np.float32)})
    save_trajectory(path, rows)
    return path


def test_path_stats_count_each_window(tmp_path, monkeypatch):
    """Two windows of 10 env steps: the square's path leaves out its put-back shift, both
    bodies' leave out the teleport; the blocks' touch from 8 to 12 starts once; coverage counts
    the cells from the run's start, the agent's teleport cell added to its first window's 11."""
    monkeypatch.setattr(R, "PATH_WINDOW", 2)  # loop steps a window
    steps, stats = R._path_stats(_path_run(tmp_path / "run"))
    want = {"contact1": [40, 20], "contact2": [0, 0], "teleports": [0, 1], "touches1-2": [2, 1],
            "path0": [10 * C, 0], "coverage0": [11 / 16, 12 / 16],  # % of 1,600 cells
            "path1": [10 * C, 5 * C], "coverage1": [11 / 16, 17 / 16],
            "path2": [0, 0], "coverage2": [1 / 16, 1 / 16]}
    assert steps.tolist() == [2, 4] and stats.keys() == want.keys()
    for metric, values in want.items():
        assert stats[metric].tolist() == pytest.approx(values, abs=1e-3), metric


def test_pathstats_draws_each_policys_seeds_mean_and_std(tmp_path, monkeypatch):
    """Two seeds of contact, the agent moving 10 and 20 cells in the first window: their mean,
    15, in a band of ±1 std, ddof=1; novelty_recent's one seed, no band. A panel per metric, a
    row per kind; the legend gives each policy's n; the json holds what is drawn."""
    monkeypatch.setattr(R, "PATH_WINDOW", 2)
    seeds = [_path_run(tmp_path / f"contact{s}", seed=s, agent=s + 1) for s in (0, 1)]
    figs = []
    monkeypatch.setattr(R.plt, "close", figs.append)
    R.pathstats(tmp_path / "stats.png", [f"contact={r}" for r in seeds]
                + [f"novelty_recent={_path_run(tmp_path / 'novelty')}"])
    values = json.loads((tmp_path / "stats.json").read_text())
    contact, novelty = values["policies"]["contact"], values["policies"]["novelty_recent"]
    assert (contact["n"], contact["seeds"], novelty["n"]) == (2, [0, 1], 1)
    std = np.sqrt(50) * C  # of 10 C and 20 C, ddof=1
    assert contact["path0"]["mean"] == pytest.approx([15 * C, 0])
    assert contact["path0"]["std"] == pytest.approx([std, 0]) and novelty["path0"]["std"] is None
    fig = figs[-1]
    titles = [ax.get_title(loc="left") for ax in fig.axes if ax.axison]
    assert titles == ["Square contact", "Circle contact", "Teleports", "Square-circle touches",
                      "Square path", "Circle path", "Agent path",
                      "Square coverage", "Circle coverage", "Agent coverage"]
    agent = fig.axes[6]  # rows of 4 panels: Agent path is the second row's third
    assert agent.get_title(loc="left") == "Agent path"
    (band,) = _bands(agent)  # contact's alone
    assert band[2] == pytest.approx((15 * C - std, 15 * C + std), abs=1e-3)
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["contact (n=2)",
                                                                  "novelty_recent (n=1)"]


SQUARE = OmegaConf.to_container(OmegaConf.load(ENV_DIR / "square.yaml"))
RENDER = R._Column.render  # unpatched, as each video's recorder wraps it


def _table(n, episode_len, reached=(), kicks=(), x0=100, eval_=False):
    """n rows of a square world, episodes of episode_len rows: the agent moves 2 px an env step
    from x0, the block stays; reached: the rows that end at the goal; kicks: (row, env step). An
    eval's step is the replan, from 0 per episode; it has no contacts, kicks or put-backs."""
    x = x0 + 2.0 * (FS * np.arange(n)[:, None] + np.arange(FS + 1))
    states = np.zeros((n, FS + 1, 7), np.float32)
    states[..., 0], states[..., 1], states[..., 2:5] = x, 100, (300, 300, 0)
    table = {"episode": np.arange(n) // episode_len,
             "step": np.arange(n) % episode_len if eval_ else np.arange(1, n + 1),
             "stage": np.zeros(n, int), "goal": np.tile([[256, 256, 200, 200, 1, 0, 0]], (n, 1)),
             "start": np.tile(states[:1, 0], (n, 1)), "seed": np.zeros(n, int),
             "states": states, "actions": np.zeros((n, FS, 2), np.float32),
             "reached": np.isin(np.arange(n), reached), "planned": np.zeros(n, bool)}
    if not eval_:
        k = np.zeros((n, FS, 1, 2), np.float32)
        for i, j in kicks:
            k[i, j, 0] = 0.5, 40.0  # a direction, rad, and a speed, px/s
        table |= {"contacts": np.full((n, FS, 3, 3, 2), np.nan, np.float32), "kicks": k,
                  "put_backs": np.zeros((n, FS, 1, 2), np.float32)}
    return table


def _video_run(path, table, eval_=False, reset="never", max_iter=None, cem=None):
    """A square world's run dir of 200 loop steps configured: its config, and the table as its
    trajectory (as an eval's success/step10.npz: that file's path; with max_iter, a variant's
    that sets it); cem: {row: its cem_* fields}."""
    (path / ".hydra").mkdir(parents=True)
    cfg = {"seed": 0, "steps": 200, "policy": {"name": "contact"}, "environment": SQUARE,
           "reset": reset}
    (path / ".hydra" / "config.yaml").write_text(yaml.safe_dump(cfg))
    env = {"name": "pushobj", "args": [], "kwargs": {"with_velocity": True, "with_target": True}}
    (path / "hydra.yaml").write_text(yaml.safe_dump({"env": env, "frameskip": FS}))
    rows = [{k: v[i] for k, v in table.items()} | (cem or {}).get(i, {})
            for i in range(len(table["step"]))]
    if not eval_:
        save_trajectory(path, rows)
        return path
    episodes = np.unique(table["episode"])
    success = [bool(table["reached"][table["episode"] == e].any()) for e in episodes]
    out = path / "success"
    if max_iter is not None:
        out = out / "v"
        save_config(out / "config.yaml", {"seed": 100, "plan_cfg": "adajepa_plan_cem_pushobj.yaml",
                                          "planner": {"max_iter": max_iter},
                                          "record_trajectory": False})
    return save_success(out / "step10.npz", success, rows, ckpt_step=10, ckpt_stage=0)


def _render(monkeypatch, argv):
    """The video's frames, and the agent x of the state each draws."""
    shown = []

    def record(col, i, state):
        shown.append(float(state[0]))
        return RENDER(col, i, state)

    monkeypatch.setattr(R._Column, "render", record)
    video, _ = R.video(["x.mp4", *argv])
    return list(video.frames(0, video.n)), shown


def test_frames_show_the_rows_states(tmp_path, monkeypatch):
    run = _video_run(tmp_path / "run", _table(6, 6))
    _, shown = _render(monkeypatch, [str(run), "--steps", "2-4"])
    assert shown == list(100 + 2.0 * np.arange(5, 20))  # rows 2-4, before each env step


def test_evals_rendered_apart_align_in_their_goals_slots(tmp_path, monkeypatch):
    """Goal g fills frames g * slot.. in every eval of a max_iter (4: 21 states), whatever its
    replans; past its last row it holds that row's end."""
    table = _table(6, 3, reached=[0], eval_=True)  # two goals of 3 replans, x 100 + 2 a state
    a = _video_run(tmp_path / "a", {k: v[[0, 3, 4, 5]] for k, v in table.items()}, eval_=True,
                   max_iter=4)  # goal 0 reached at its first replan
    b = _video_run(tmp_path / "b", {k: v[:5] for k, v in table.items()}, eval_=True, max_iter=4)
    fa, xa = _render(monkeypatch, [str(a)])
    fb, xb = _render(monkeypatch, [str(b)])
    assert len(fa) == len(fb) == 2 * 21
    run = [100 + 2.0 * s for s in range(21)]  # goal 1's rows played on, state by state
    assert xa == run[:6] + [110.0] * 15 + [130 + 2.0 * s for s in range(16)] + [160.0] * 5
    assert xb == run[:16] + [130.0] * 5 + [130 + 2.0 * s for s in range(11)] + [150.0] * 10


def test_the_executed_path_stops_where_the_env_restarts(tmp_path):
    table = _table(4, 2)
    table["states"][2:, :, 0] += 1000  # the second episode restarts elsewhere
    never = R._Column(str(_video_run(tmp_path / "never", table)))
    per_task = R._Column(str(_video_run(tmp_path / "per_task", table, reset="per_task")))
    assert never.executed(0)[:, 0].tolist() == [102 + 2.0 * e for e in range(9)] + [
        1120 + 2.0 * e for e in range(11)] + [1140.0] * 5  # on into the next episode, then held
    assert per_task.executed(0)[:, 0].tolist() == [102 + 2.0 * e for e in range(10)] + [120.0] * 15


@pytest.mark.parametrize("planned", ["none", "all"])
def test_a_run_without_cem_record_draws_every_rows_executed_path(tmp_path, monkeypatch, planned):
    """A run without cem_*, converted without planned or recorded with record_trajectory off
    (every row planned): every row draws its executed path; the legend says nothing of calls."""
    table = _table(4, 4)
    if planned == "none":
        del table["planned"]
    else:
        table["planned"][:] = True
    run = _video_run(tmp_path / "run", table)
    paths, draw = [], R._draw

    def record(frame, layer, path, agent, goal):
        paths.append(path)
        return draw(frame, layer, path, agent, goal)

    monkeypatch.setattr(R, "_draw", record)
    video, _ = R.video(["x.mp4", str(run), "--cem"])  # a frame per env step, FS per row
    assert len(list(video.frames(0, video.n))) == 4 * FS and len(paths) == 4 * FS
    assert all(np.array_equal(path, video.col.executed(f // FS)) for f, path in enumerate(paths))
    labels = [label for row in video.rows for _, label in row]
    assert "path: the next 25 env steps' executed path" in labels
    assert not any("CEM call" in label for label in labels)


def test_a_cem_frame_draws_the_candidates_paths_in_one_panel(tmp_path, monkeypatch):
    """With --cem, one env panel, SIZE px between the title and the chart: a planned row's
    candidates' paths and its plan's marks; a row CEM did not plan, its executed path."""
    table = _table(2, 2)
    table["planned"][0] = True
    cem = {"cem_objective": "policy/contact", "cem_score": np.float32([[0, 1, 2]]),
           "cem_pos": np.tile(np.float16([400, 100]), (1, 3, FS, 1)),  # to (400, 100) from x 100
           "cem_plan": np.zeros((FS, 2 * FS), np.float32),
           "cem_plan_path": np.full((FS * FS, 2), 300, np.float32)}
    run = _video_run(tmp_path / "run", table, cem={0: cem})
    calls, draw = [], R._draw

    def record(*args):
        calls.append((args, draw(*args)))
        return calls[-1][1]

    monkeypatch.setattr(R, "_draw", record)
    video, _ = R.video(["x.mp4", str(run), "--cem"])  # a frame per env step, FS per row
    frames = list(video.frames(0, video.n))
    assert len(calls) == len(frames) == 2 * FS
    for frame, (_, img) in zip(frames, calls):
        assert (frame[video.y_panels : video.y_panels + R.SIZE] == img).all()
    (_, layer, path, _, _), _ = calls[0]
    y, x = np.round(np.array([100, 250]) * R.SIZE / R.ARENA_PX).astype(int)
    assert layer[y, x, 3] < 1 and np.array_equal(path, cem["cem_plan_path"])  # a path's middle
    (_, layer, path, _, _), _ = calls[FS]  # row 1's first frame
    assert layer is None and np.array_equal(path, video.col.executed(1))
    assert video.rows[0] == [("scale", "path: score percentile in call")]


def _border(frame, video, colour):
    """The column's panel has a border of colour all round."""
    box = frame[video.y_panels : video.y_panels + R.SIZE, : R.SIZE]
    edges = (box[: R.BORDER], box[-R.BORDER :], box[:, : R.BORDER], box[:, -R.BORDER :])
    return all((e == colour).all() for e in edges)


def test_the_goal_border_lasts_to_the_episode_end_a_kicks_25_env_steps(tmp_path):
    run = _video_run(tmp_path / "run", _table(12, 10, reached=[7, 10], kicks=[(2, 3)]))
    video, _ = R.video(["x.mp4", str(run), "--goal"])
    frames = list(video.frames(0, video.n))
    green = [f for f, img in enumerate(frames) if _border(img, video, R.GREEN)]
    red = [f for f, img in enumerate(frames) if _border(img, video, R.RED)]
    assert green == list(range(40, 50)) + list(range(55, 60))  # rows 8-9 of goal 1, 11 of goal 2
    assert red == list(range(14, 39))  # the kick in env step 13 (row 2's fourth), then 24 more


def test_the_contact_chart_is_the_share_of_env_steps_touching(tmp_path):
    table = _table(4, 4)
    table["contacts"][1, :2, 0, 1] = table["contacts"][1, :2, 1, 0] = 50.0  # row 1's first two
    col = R._Column(str(_video_run(tmp_path / "run", table)))
    curve = R._contact_curves(col, 0, 3, 10)[0]  # the trailing 10 env steps at each state
    touched = np.r_[0, np.zeros(5), [1, 1], np.zeros(13)].cumsum()  # per state, so far
    e = np.arange(21)
    with np.errstate(invalid="ignore"):
        assert np.allclose(curve, (touched[e] - touched[np.maximum(e - 10, 0)])
                           / (e - np.maximum(e - 10, 0)), equal_nan=True)


def _contact_run(path):
    """A 100-row run of 200 loop steps configured, the agent touching the square in rows 20-39
    and 60-79."""
    table = _table(100, 100)
    for rows in (slice(20, 40), slice(60, 80)):
        table["contacts"][rows, :, 0, 1, 0] = 10.0
    return _video_run(path, table)


def test_a_contact_runs_chart_stands_right_of_the_env(tmp_path):
    """The frame: the header, the title and the env on the left, the chart and its legend on the
    right, as tall: 2 SIZE x (HEADER + TITLE + SIZE), even, and half at --scale 0.5."""
    run = _contact_run(tmp_path / "run")
    video, _ = R.video(["x.mp4", str(run), "--chart", "contact", "--cem", "--steps", "1-2"])
    frame = next(video.frames(0, 1))
    assert frame.shape == (R.HEADER + R.TITLE + R.SIZE, 2 * R.SIZE, 3)
    assert frame.shape[0] % 2 == 0 and video.y_legend < frame.shape[0]  # the legend under it
    (half,) = R._scaled([frame], 0.5)
    assert half.shape == (192, 320, 3)


def test_a_contact_chart_draws_its_curve_to_the_frames_step_alone(tmp_path):
    """The curve stops at the cursor, so loop steps 51-100 rendered alone are frames 51-100 of
    1-100's, bit for bit, and right of the cursor each frame holds the first's pixels."""
    run = _contact_run(tmp_path / "run")
    argv = ["x.mp4", str(run), "--chart", "contact", "--window", "10"]  # a frame per env step
    frames = {}
    for steps in ("1-100", "51-100"):
        video, _ = R.video([*argv, "--steps", steps])
        frames[steps] = list(video.frames(0, video.n))
    whole, part = frames["1-100"], frames["51-100"]
    assert len(whole) == 100 * FS and len(part) == 50 * FS
    assert all(np.array_equal(a, b) for a, b in zip(whole[50 * FS :], part))
    plot = R._Plot(R.TOP, video.ph, (0, 200), (0, 1))  # x: the loop steps done, frame f's f / FS
    rows, end = slice(plot.y0, plot.y0 + plot.ph), R.SIZE + R.LEFT + R.PW
    for f, frame in enumerate(whole):
        right = slice(R.SIZE + plot.col(f / FS) + 4, end)  # past the AA line's end cap
        assert np.array_equal(frame[rows, right], whole[0][rows, right])
    left = slice(R.SIZE + R.LEFT, R.SIZE + plot.col(99) - 4)
    assert not np.array_equal(whole[-1][rows, left], whole[0][rows, left])  # a curve drawn


def test_a_contact_charts_x_spans_the_runs_configured_steps(tmp_path, monkeypatch):
    """x runs from 0 to the config's steps (200), whatever --steps renders."""
    run = _contact_run(tmp_path / "run")
    spans, ticks, xticks = [], [], R._Plot.xticks

    def record(plot, img, t):
        spans.append(plot.xs)
        ticks.append(list(t))
        return xticks(plot, img, t)

    monkeypatch.setattr(R._Plot, "xticks", record)
    video, _ = R.video(["x.mp4", str(run), "--chart", "contact", "--steps", "51-60"])
    list(video.frames(0, video.n))
    assert spans == [(0, 200)] and ticks == [[0, 100, 200]]


def test_a_succeeded_goal_shows_the_badge_from_its_first_frame(tmp_path):
    """With --goal, every frame of a goal the eval counts as success has the green badge at the
    header's top right, from the goal's first frame; a failed goal's never."""
    table = _table(6, 3, reached=[1], eval_=True)  # goal 0 reached at its second replan
    video, _ = R.video(["x.mp4", str(_video_run(tmp_path / "a", table, eval_=True, max_iter=4)),
                        "--goal"])
    m, side = R.BADGE
    badge = [(f[m : m + side, R.SIZE - m - side : R.SIZE - m] == R.GREEN).all(-1)
             for f in video.frames(0, video.n)]
    assert len(badge) == 2 * 21
    assert all(b.all() for b in badge[:21]) and not any(b.any() for b in badge[21:])


def test_candidates_go_in_ascending_score_and_unfinite_ones_are_skipped():
    pos = np.full((1, 5, 1, 2), (384, 256), np.float16)  # paths across the panel's centre
    score = np.array([[2.0, 3.0, 1.0, 0.0, -1.0]], np.float32)
    pos[0, 3], pos[0, 4] = -40, np.nan  # off the panel, away from the centre; not finite
    agent, c = np.array([128.0, 256.0]), R.SIZE // 2  # the centre's px
    a = 1 - R._layer(pos[:, :1], score[:, :1], agent)[c, c, 3]  # a path's opacity there
    layer = R._layer(pos, score, agent)
    r = R._ramp(np.array([3, 4, 5]) / 5)  # the drawn three's colours, ascending rank
    assert a > 0
    want = (r[0] * a * (1 - a) + r[1] * a) * (1 - a) + r[2] * a
    assert np.allclose(layer[c, c], [*want, (1 - a) ** 3])


def test_an_evals_latent_distance_draws_on_a_third_plot(tmp_path, monkeypatch):
    """With --chart distance, an eval's goal_latent_dist draws per state of each goal's slot
    under the distance and angle plots, log y, holding its last row's end; one without it draws
    none."""
    table = _table(6, 3, eval_=True)  # two goals of 3 replans; slot 21 at max_iter 4
    table["goal_latent_dist"] = 1 + 10.0 * np.arange(6)[:, None] + np.arange(FS + 1)  # row, state
    lines, line = [], R._Plot.line

    def record(plot, img, x, v, colour):
        lines.append((plot.y0, np.asarray(v, np.float64).tolist()))
        return line(plot, img, x, v, colour)

    monkeypatch.setattr(R._Plot, "line", record)
    y0 = R.TOP + R.PH_DIST + R.GAP + R.PH_ANGLE + R.GAP  # the third plot's
    drawn, heights = {}, {}
    for name in ("with", "without"):
        t = {k: v for k, v in table.items() if name == "with" or k != "goal_latent_dist"}
        video, _ = R.video(["x.mp4", str(_video_run(tmp_path / name, t, eval_=True, max_iter=4)),
                            "--chart", "distance"])
        lines.clear()
        list(video.frames(0, video.n))
        drawn[name] = [v for y, v in lines if y == y0]
        heights[name] = video.y_legend - video.y_chart
    rows = [[min(u // FS, 2) for u in range(21)] for _ in range(2)]  # each state's row in its goal
    want = [[1 + 10.0 * (3 * g + k) + min(u - FS * k, FS) for u, k in enumerate(rows[g])]
            for g in range(2)]
    assert np.allclose(drawn["with"], np.log10(want)) and drawn["without"] == []
    assert heights["with"] - heights["without"] == R.GAP + R.PH_LATENT


def test_scaled_frames_keep_even_sides():
    (half,) = R._scaled([np.zeros((101, 64, 3), np.uint8)], 0.5)
    assert half.shape == (50, 32, 3)  # even sides, for yuv420p
