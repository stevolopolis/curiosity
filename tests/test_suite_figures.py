"""analysis/suite_figures.py counts each checkpoint on the stage current at its step: success
from the eval row, the held-out loss of that stage's segments, and the released model's level
per stage from step 0; the agent's movement (its mean and std) and contact ratio per object
over each window of 100 loop steps, on the stage its last step plays in; a released model's dir
and an oracle dir give a level per stage, drawn alone beside a pending column, and a one-object
world leaves object 2's panel blank; a refinement (novelty_recent) draws in its parent's colour,
dashed; every curve and the legend draw 1-pt lines alone, save a stage's lone point, marked; the
released and oracle levels draw at 0.75 and 0.6 pt; a policy's seeds draw their mean in a band
from their min to their max (none for one seed), row 1's end label giving their count."""

import json
import shutil
import sys

import numpy as np
import pytest
import yaml
from matplotlib.collections import PolyCollection

from analysis import suite_figures

STEPS, HELD = (0, 200, 400), {0: (0.10, 0.50), 200: (0.20, 0.60), 400: (0.30, 0.70)}  # stage0, 1
RECORDS = ((1, 80), (81, 130), (131, 210), (211, 400))  # each target's loop steps: the last three
# cross the windows' ends 100, 200 (a checkpoint, where the world changes) and 300


def _touch(j):
    """The agent's contact counts with the square and the circle at env step j, of the windows'
    500 each: the square in 175, 50 (the 100 env steps from 450 cross a window's end), 100 and 0;
    the circle in 0, 0, 250 and 500."""
    return [2 * (j < 125 or 450 <= j < 550 or 1000 <= j < 1100), int(1000 <= j < 1250 or j >= 1500)]


def _move(j):
    """The agent's move at env step j, (dx, dy) px, of the windows' 500 env steps each: 5 in 100
    of the first (50 just before its end) and 0 in the rest; 15 in 250, then 5; 5 in all; 15 in
    250, then 5."""
    if 500 <= j < 750 or 1500 <= j < 1750:
        return (9, 12)
    return (3, 4) if j < 50 or 450 <= j < 500 or 750 <= j < 1500 or j >= 1750 else (0, 0)


def _run(path, shapes=("square", "circle"), counts=(1, 2, 3), scale=1):
    """A 400-step run whose world changes at step 200: its config, success rows (counts of 4
    successes at STEPS), held-out rows (HELD, x scale after step 0) and stream rows (the agent's
    moves x scale)."""
    (path / ".hydra").mkdir(parents=True)
    change = {"at": 0.5, "change": "grow", "object": 0, "seed": 0}
    environment = {"name": "square_growing", "setup": {"objects": [{"shape": s} for s in shapes]},
                   "curriculum": [change], "heldout": "square_growing.heldout.json"}
    cfg = {"steps": 400, "environment": environment}
    (path / ".hydra" / "config.yaml").write_text(yaml.safe_dump(cfg))
    (path / "success").mkdir()
    for step, k in zip(STEPS, counts):  # k of 4 successes, on stage 0 at step 0 alone
        row = {"step": step, "stage": int(step >= 200),
               "successes": [True] * k + [False] * (4 - k)}
        (path / "success" / f"step{step}.json").write_text(json.dumps(row))
    with open(path / "heldout.jsonl", "w") as f:
        for step, losses in HELD.items():
            loss = {f"stage{s}": {"z_visual_loss": v * (scale if step else 1)}
                    for s, v in enumerate(losses)}
            f.write(json.dumps({"step": step, "loss": loss}) + "\n")
    moves = [(0, 0)] + [_move(j) for j in range(5 * cfg["steps"])]
    xy = np.cumsum(scale * np.array(moves), axis=0).tolist()
    with open(path / "stream.jsonl", "w") as f:
        for first, last in RECORDS:
            js = range(5 * (first - 1), 5 * last)
            touch = [_touch(j)[:len(shapes)] for j in js]
            states = xy[js[0]:js[-1] + 2]  # the start state, then one per env step
            actions = [[3 * v / 100 for v in _move(j)] for j in js]  # x 100: thrice the move
            f.write(json.dumps({"steps": [first, last], "agent_contacts": touch,
                                "states": states, "actions": actions}) + "\n")
    return path


def _oracle(path):
    """oracle_eval_hanqi.py's files for square_growing: 3, then 4 of 4 goals; and an unknown-kick
    file, which the figure leaves out, of a stage of its own, so a read of it shows whatever the
    glob's order."""
    path.mkdir()
    for name, s, k in (("stage0", 0, 3), ("stage1", 1, 4), ("stage2-kicks_unknown", 2, 0)):
        row = {"environment": "square_growing", "stage": s,
               "successes": [True] * k + [False] * (4 - k)}
        (path / f"{name}.json").write_text(json.dumps(row))
    return path


def test_curves_count_each_step_on_its_stage(tmp_path, monkeypatch):
    run = _run(tmp_path / "contact-square_growing_seed0")
    points, released = suite_figures.curves(run)
    windows = ([100, 200], [300, 400])  # a point per 100 loop steps; 200 plays stage 0
    assert points == {"success": {0: ([0], [1]), 1: ([200, 400], [2, 3])},
                      "heldout": {0: ([0], [0.10]), 1: ([200, 400], [0.60, 0.70])},
                      "movement_mean": {0: (windows[0], [1.0, 10.0]), 1: (windows[1], [5.0, 10.0])},
                      "movement_std": {0: (windows[0], [2.0, 5.0]), 1: (windows[1], [0.0, 5.0])},
                      "contact1": {0: (windows[0], [0.35, 0.10]), 1: (windows[1], [0.20, 0.0])},
                      "contact2": {0: (windows[0], [0.0, 0.0]), 1: (windows[1], [0.50, 1.0])}}
    assert released == {"success": {0: 1}, "heldout": {0: 0.10, 1: 0.50}}
    started = _run(tmp_path / "prederror-square_growing_seed0")  # its step-0 held-out row alone
    shutil.rmtree(started / "success")
    (started / "stream.jsonl").write_text("")
    held = started / "heldout.jsonl"
    held.write_text(held.read_text().splitlines(keepends=True)[0])
    figs = []
    monkeypatch.setattr(suite_figures.plt, "close", figs.append)
    monkeypatch.setattr(sys, "argv", ["suite_figures.py", str(tmp_path / "suite"),
                                      f"contact:square_growing={run}",
                                      f"novelty_recent:square_growing={run}",
                                      f"prederror_cap50:square_growing={started}",
                                      f"released:square_growing={run}"])
    suite_figures.main()
    assert (tmp_path / "suite.png").exists()
    success, heldout, mean, std, contact1, contact2 = figs[-1].axes  # main closes it last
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
    colour = suite_figures.CATEGORICAL[suite_figures.ORDER.index(parent)]
    face = colour if policy == parent else suite_figures.SURFACE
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
    assert suite_figures.released(run) == {"success": {0: 1, 1: 3},  # step 400's row last
                                           "heldout": {0: 0.10, 1: 0.50}}
    oracle = _oracle(tmp_path / "oracle")
    assert suite_figures.oracle(oracle, "square_growing") == {0: [True] * 3 + [False],
                                                              1: [True] * 4}
    figs = []
    monkeypatch.setattr(suite_figures.plt, "close", figs.append)
    monkeypatch.setattr(sys, "argv", ["suite_figures.py", str(tmp_path / "step0"),
                                      f"released:square_growing={run}",
                                      f"oracle:square_growing={oracle}",
                                      "pending:square_circle_kick=pending"])
    suite_figures.main()
    assert (tmp_path / "step0.png").exists()
    success, heldout, mean, std, contact1, contact2 = figs[-1].axes[0::2]  # square_growing's
    assert [t.get_text() for t in success.get_legend().get_texts()] == ["released 1 · 3",
                                                                       "oracle 3 · 4"]
    widths = [line.get_linewidth() for line in success.get_legend().get_lines()]
    assert widths == [0.75, 0.6]  # released, oracle: half a curve's width or less
    assert [c.get_linewidth()[0] for c in success.collections] == [0.75] * 2 + [0.6] * 2
    assert contact1.axison and not contact2.axison  # one object: no object 2


def test_seeds_draw_their_mean_in_a_min_max_band(tmp_path, monkeypatch):
    seeds = [_run(tmp_path / f"contact-square_growing_seed{k}", counts=counts, scale=k + 1)
             for k, counts in enumerate(((1, 2, 4), (1, 4, 1), (1, 3, 1)))]
    one = _run(tmp_path / "novelty-square_growing_seed0")  # 1, 2, 3 successes; one seed
    figs = []
    monkeypatch.setattr(suite_figures.plt, "close", figs.append)
    monkeypatch.setattr(sys, "argv", ["suite_figures.py", str(tmp_path / "seeds")]
                        + [f"contact:square_growing={run}" for run in seeds]
                        + [f"novelty:square_growing={one}"])
    suite_figures.main()
    success, heldout, mean, std, contact1, contact2 = figs[-1].axes
    assert [t.get_text() for t in success.texts] == ["grow", "2 (n=3)", "3 (n=1)"]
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
    (seeds[2] / "success" / "step400.json").unlink()  # a seed still scoring
    with pytest.raises(AssertionError, match="seeds with other steps: success"):
        suite_figures.main()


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
