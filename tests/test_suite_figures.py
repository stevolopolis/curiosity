"""analysis/suite_figures.py counts each checkpoint on the stage current at its step: success
from the eval row, the held-out loss of that stage's segments, and the released model's level
per stage from step 0; the agent's movement (mean and std, a band) and contact ratio per object
over each checkpoint's window of env steps, on the stage its last step plays in; a released
model's dir and an oracle dir give a level per stage, drawn alone beside a pending column, and a
one-object world leaves object 2's panel blank; a refinement (novelty_recent) draws in its
parent's colour, dashed with hollow markers."""

import json
import sys

import yaml

from analysis import suite_figures

STEPS, HELD = (0, 20, 40), {0: (0.10, 0.50), 20: (0.20, 0.60), 40: (0.30, 0.70)}  # stage0, 1
RECORDS = ((1, 15), (16, 30), (31, 40))  # each target's loop steps: the second crosses step 20


def _touch(j):
    """The agent's contact counts with the square and the circle at env step j: the square in
    25 env steps of the first window and 20 across step 20's boundary, the circle from 150 on."""
    return [2 * (j < 25 or 90 <= j < 110), int(j >= 150)]


def _move(j):
    """The agent's move at env step j, (dx, dy) px: 5 in 20 env steps of the first window, 10 of
    them in the record that crosses step 20; then 15 up to env step 150 and 5 after."""
    return (3, 4) if j < 10 or 90 <= j < 100 or j >= 150 else (9, 12) if j >= 100 else (0, 0)


def _run(path, shapes=("square", "circle")):
    """A 40-step run whose world changes at step 20: its config, success, held-out and stream
    rows."""
    (path / ".hydra").mkdir(parents=True)
    change = {"at": 0.5, "change": "grow", "object": 0, "seed": 0}
    environment = {"name": "square_growing", "setup": {"objects": [{"shape": s} for s in shapes]},
                   "curriculum": [change], "heldout": "square_growing.heldout.json"}
    cfg = {"steps": 40, "environment": environment}
    (path / ".hydra" / "config.yaml").write_text(yaml.safe_dump(cfg))
    (path / "success").mkdir()
    for k, step in enumerate(STEPS):  # step k: k + 1 of 4 successes, on stage 0 at step 0 alone
        row = {"step": step, "stage": int(step >= 20),
               "successes": [True] * (k + 1) + [False] * (3 - k)}
        (path / "success" / f"step{step}.json").write_text(json.dumps(row))
    with open(path / "heldout.jsonl", "w") as f:
        for step, losses in HELD.items():
            loss = {f"stage{s}": {"z_visual_loss": v} for s, v in enumerate(losses)}
            f.write(json.dumps({"step": step, "loss": loss}) + "\n")
    with open(path / "stream.jsonl", "w") as f:
        for first, last in RECORDS:
            js = range(5 * (first - 1), 5 * last)
            touch = [_touch(j)[:len(shapes)] for j in js]
            states = [[sum(_move(i)[d] for i in range(j)) for d in (0, 1)]
                      for j in range(js[0], js[-1] + 2)]  # the start state, then one per env step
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
    assert points == {"success": {0: ([0], [1]), 1: ([20, 40], [2, 3])},
                      "heldout": {0: ([0], [0.10]), 1: ([20, 40], [0.60, 0.70])},
                      "movement": {0: ([20], [1.0], [2.0]), 1: ([40], [10.0], [5.0])},
                      "contact1": {0: ([20], [0.35]), 1: ([40], [0.10])},  # 35, 10 of 100
                      "contact2": {0: ([20], [0.0]), 1: ([40], [0.50])}}
    assert released == {"success": {0: 1}, "heldout": {0: 0.10, 1: 0.50}}
    figs = []
    monkeypatch.setattr(suite_figures.plt, "close", figs.append)
    monkeypatch.setattr(sys, "argv", ["suite_figures.py", str(tmp_path / "suite"),
                                      f"contact:square_growing={run}",
                                      f"novelty_recent:square_growing={run}",
                                      f"released:square_growing={run}"])
    suite_figures.main()
    assert (tmp_path / "suite.png").exists()
    success, heldout, movement, contact1, contact2 = figs[-1].axes  # main closes its figure last
    bands = [band.get_paths()[0].vertices[:, 1] for band in movement.collections]
    assert [(y.min(), y.max()) for y in bands] == [(0, 3), (5, 15)] * 2  # mean ± std, ≥ 0
    assert [t.get_text() for t in movement.texts] == ["grow", "10.0", "10.0"]  # each curve's end
    assert [t.get_text() for t in contact1.texts] == ["grow", "0.10", "0.10"]
    assert [t.get_text() for t in contact2.texts] == ["grow", "0.50", "0.50"]
    refined = next(line for line in success.get_lines() if line.get_label() == "novelty_recent")
    assert (refined.get_color(), refined.get_linestyle(), refined.get_markerfacecolor()) == (
        suite_figures.CATEGORICAL[suite_figures.ORDER.index("novelty")], "--",
        suite_figures.SURFACE)  # novelty's colour, dashed, hollow


def test_released_and_oracle_draw_each_stage(tmp_path, monkeypatch):
    run = _run(tmp_path / "released-square_growing", shapes=("square",))
    assert suite_figures.released(run) == {"success": {0: 1, 1: 3},  # step 40's row last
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
    success, heldout, movement, contact1, contact2 = figs[-1].axes[0::2]  # square_growing's
    assert [t.get_text() for t in success.get_legend().get_texts()] == ["released 1 · 3",
                                                                       "oracle 3 · 4"]
    assert contact1.axison and not contact2.axison  # one object: no object 2
