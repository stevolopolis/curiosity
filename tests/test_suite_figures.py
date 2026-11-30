"""analysis/suite_figures.py counts each checkpoint on the stage current at its step: success
from the eval row, the held-out loss of that stage's segments, and the released model's level
per stage from step 0; a released model's dir gives a level per stage of its own rows, and draws
alone, beside a pending panel."""

import json
import sys

import yaml

from analysis import suite_figures

STEPS, HELD = (0, 20, 40), {0: (0.10, 0.50), 20: (0.20, 0.60), 40: (0.30, 0.70)}  # stage0, 1


def _run(path):
    """A 40-step run whose world changes at step 20: its config, success and held-out rows."""
    (path / ".hydra").mkdir(parents=True)
    change = {"at": 0.5, "change": "grow", "object": 0, "seed": 0}
    cfg = {"steps": 40, "environment": {"curriculum": [change]}}
    (path / ".hydra" / "config.yaml").write_text(yaml.safe_dump(cfg))
    (path / "success").mkdir()
    for k, step in enumerate(STEPS):  # step k: k + 1 successes, on stage 0 at step 0 alone
        row = {"step": step, "stage": int(step >= 20), "successes": [True] * (k + 1) + [False]}
        (path / "success" / f"step{step}.json").write_text(json.dumps(row))
    with open(path / "heldout.jsonl", "w") as f:
        for step, losses in HELD.items():
            loss = {f"stage{s}": {"z_visual_loss": v} for s, v in enumerate(losses)}
            f.write(json.dumps({"step": step, "loss": loss}) + "\n")
    return path


def test_curves_count_each_step_on_its_stage(tmp_path, monkeypatch):
    run = _run(tmp_path / "contact-square_growing_seed0")
    points, released = suite_figures.curves(run)
    assert points == {"success": {0: ([0], [1]), 1: ([20, 40], [2, 3])},
                      "heldout": {0: ([0], [0.10]), 1: ([20, 40], [0.60, 0.70])}}
    assert released == {"success": {0: 1}, "heldout": {0: 0.10, 1: 0.50}}
    monkeypatch.setattr(sys, "argv", ["suite_figures.py", str(tmp_path / "suite"),
                                      f"contact:square_growing={run}",
                                      f"novelty_recent:square_growing={run}",  # novelty's colour
                                      f"released:square_growing={run}"])
    suite_figures.main()
    assert {p.name for p in tmp_path.glob("suite-*.png")} == {"suite-success.png",
                                                               "suite-heldout.png"}


def test_released_alone_draws_each_stage(tmp_path, monkeypatch):
    run = _run(tmp_path / "released-square_growing")
    assert suite_figures.released(run) == {"success": {0: 1, 1: 3},  # step 40's row last
                                           "heldout": {0: 0.10, 1: 0.50}}
    monkeypatch.setattr(sys, "argv", ["suite_figures.py", str(tmp_path / "step0"),
                                      f"released:square_growing={run}",
                                      "pending:square_circle_kick=pending"])
    suite_figures.main()
    assert {p.name for p in tmp_path.glob("step0-*.png")} == {"step0-success.png",
                                                               "step0-heldout.png"}
