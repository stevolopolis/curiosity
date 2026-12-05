"""migrate_logs.py writes the new files, checks them against the old, and only then moves the old
into legacy/; a rerun writes nothing again, and a failed check moves nothing:
- success: a JSON's per-goal fields land in its npz, the JSON in legacy/success/;
- oracle: the stage files' successes in success/, their config per variant, the JSONs copied;
- variants: a budget scored in two jobs is converted once, from the copy with the most steps, and
  the copies dir moves to the group's legacy/; copies that disagree move nothing.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import json

import numpy as np
import yaml

import migrate_logs

D = 7  # the state's width, one object


def _success_json(path, step, successes, gpu="NVIDIA L40S"):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(successes)
    row = {"step": step, "stage": 0, "successes": successes,
           "final_states": (np.arange(n * D).reshape(n, D) / 3).tolist(),
           "margin": [-0.5 + i / 7 for i in range(n)], "gpu": gpu, "t_eval_s": 12.5}
    path.write_text(json.dumps(row))
    return row


def test_success_moves_the_json_once_its_npz_checks(tmp_path):
    run = tmp_path / "run"
    row = _success_json(run / "success" / "step1000.json", 1000, [True, False, True])
    reports = list(migrate_logs.success([run], keep=True))
    assert [r["check"] for r in reports] == ["ok"] and (run / "success/step1000.json").exists()
    with np.load(run / "success" / "step1000.npz") as f:
        assert f["success"].tolist() == row["successes"] and f["step"] == 1000
        assert np.array_equal(f["final_state"], np.float32(row["final_states"]))
        assert np.array_equal(f["margin"], np.float32(row["margin"]))
    reports = list(migrate_logs.success([run], keep=False))  # checks the kept file, moves it
    assert reports[0]["wrote"] is False and reports[0]["moved"] == ["success/step1000.json"]
    assert json.loads((run / "legacy/success/step1000.json").read_text()) == row
    assert list(migrate_logs.success([run], keep=False)) == []  # nothing left to convert


def test_success_moves_nothing_when_the_npz_disagrees(tmp_path):
    run = tmp_path / "run"
    _success_json(run / "success" / "step0.json", 0, [True, False])
    migrate_logs._save_npz(run / "success" / "step0.npz", {"success": np.array([True, True])})
    (report,) = migrate_logs.success([run], keep=False)
    assert report["check"].startswith("mismatch") and report["moved"] == []
    assert (run / "success/step0.json").exists() and not (run / "legacy").exists()


def test_oracle_splits_success_and_config_and_copies_the_jsons(tmp_path):
    src, out = tmp_path / "oracle", tmp_path / "out"
    rows = {}
    for name, stage, kicks in (("stage0", 0, "known"), ("stage1", 1, "known"),
                               ("stage0-kicks_unknown", 0, "unknown")):
        rows[name] = {"environment": "square_circle_kick", "stage": stage,
                      "world": {"objects": [{"shape": "square", "grown": [[stage]]}]},
                      "commit": "7f82bf7", "future_kicks": kicks, "successes": [stage == 1, True],
                      "reached_replan": [3, 4], "t_eval_s": 9.0, "workers": 32, "seed": 100,
                      "planner": {"max_iter": 20}, "objective": {"mode": "staged"}}
        (src / "square_circle_kick").mkdir(parents=True, exist_ok=True)
        (src / "square_circle_kick" / f"{name}.json").write_text(json.dumps(rows[name]))
    reports = list(migrate_logs.oracle(src, out))
    assert [r["check"] for r in reports] == ["ok"] * 3
    env = out / "square_circle_kick"
    for name, npz in (("stage0", "success/stage0.npz"), ("stage1", "success/stage1.npz"),
                      ("stage0-kicks_unknown", "success/kicks-unknown/stage0.npz")):
        with np.load(env / npz) as f:
            assert list(f) == ["success"] and f["success"].tolist() == rows[name]["successes"]
        assert json.loads((env / "legacy" / f"{name}.json").read_text()) == rows[name]
        assert (src / "square_circle_kick" / f"{name}.json").exists()  # copied, not moved
    config = yaml.safe_load((env / "config.yaml").read_text())
    assert config["future_kicks"] == "known" and config["seed"] == 100
    assert config["world"] == {0: rows["stage0"]["world"], 1: rows["stage1"]["world"]}
    unknown = yaml.safe_load((env / "success/kicks-unknown/config.yaml").read_text())
    assert unknown["future_kicks"] == "unknown" and list(unknown["world"]) == [0]


def _budget(group, job, budget, steps, flip=None):
    run = group / "budgets" / job / budget / "contact-square_seed0"
    for step in steps:
        _success_json(run / "success" / f"step{step}.json", step, [True, step == flip])
    return run


def test_variants_keep_one_copy_of_a_budget_and_move_the_copies(tmp_path):
    group = tmp_path / "group"
    _budget(group, "1", "budget-s200-i10-r20", (0, 1000, 2000))
    _budget(group, "2", "budget-s200-i10-r20", (0, 2000))
    _budget(group, "2", "budget-s300-i20-r40-adajepa-base", (2500,))
    reports = list(migrate_logs.variants([group / "budgets"], keep=False))
    assert all(r["check"] == "ok" for r in reports)
    assert reports[-1]["moved"] == ["budgets"] and (group / "legacy/budgets/2").is_dir()
    out = group / "contact-square_seed0" / "success"
    assert sorted(p.name for p in (out / "budget-s200-i10-r20").iterdir()) == [
        "config.yaml", "step0.npz", "step1000.npz", "step2000.npz"]
    assert yaml.safe_load((out / "budget-s200-i10-r20" / "config.yaml").read_text()) == {
        "planner": {"sub_planner": {"num_samples": 200, "opt_steps": 10}, "max_iter": 20}}
    assert yaml.safe_load((out / "budget-s300-i20-r40-adajepa-base/config.yaml").read_text()) == {
        "planner": {"_target_": "planning.adajepa_mpc.AdaJEPAMPCPlanner", "replay_env": True,
                    "sub_planner": {"num_samples": 300, "opt_steps": 20}, "max_iter": 40},
        "checkpoint": "model_step0.pth"}


def test_variants_move_nothing_when_copies_disagree(tmp_path):
    group = tmp_path / "group"
    _budget(group, "1", "budget-s200-i10-r20", (0, 1000))
    _budget(group, "2", "budget-s200-i10-r20", (1000,), flip=1000)
    reports = list(migrate_logs.variants([group / "budgets"], keep=False))
    assert reports[-1] == {"source": str(group / "budgets"), "check": "failed", "moved": []}
    assert (group / "budgets").is_dir() and not (group / "legacy").exists()
