"""migrate_logs.py writes the new files, checks them against the old, and only then moves the old
into legacy/; a rerun writes nothing again, and a failed check moves nothing:
- trajectory: an old run of the #64 loop (legacy_runs/: prederror under the 50 px cap, contact
  play in square_circle_kick and in square_growing), replayed, holds what the loop now writes for
  the same config (conftest's runs) in every column but planned, which the old run never logged;
  every part its growing block's contacts derive lies among the stream's touched parts; a stream
  whose kick the replay does not draw moves nothing;
- heldout: each heldout.jsonl row lands in its step's file, stage s at index s, a stage with
  fewer segments NaN-padded, and the file holds no rows; a file that disagrees moves nothing;
- success: a JSON's per-goal fields land in its npz, the JSON in legacy/success/;
- oracle: the stage files' successes in success/, their config per variant, the JSONs copied;
- variants: a budget scored in two jobs is converted once per step, from the copy with the most
  steps that scored it, and the copies dir moves to the group's legacy/; copies that disagree
  move nothing.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

import migrate_logs
from online.environment import ENV_DIR, stage_world
from online.trajectory import HELDOUT, load

LEGACY = Path(__file__).parent / "legacy_runs"  # the #64 loop's runs of RUNS' configs, its files

D = 7  # the state's width, one object


def _legacy_run(name, new_run, tmp_path):
    """The old run of name in tmp_path, its files where the #64 loop wrote them; hydra.yaml from
    the new loop's run of its config."""
    run = tmp_path / name
    (run / ".hydra").mkdir(parents=True)
    shutil.copy(LEGACY / name / "config.yaml", run / ".hydra" / "config.yaml")
    shutil.copy(new_run / "hydra.yaml", run / "hydra.yaml")
    for gz in (LEGACY / name).glob("*.gz"):
        (run / gz.stem).write_bytes(gzip.decompress(gz.read_bytes()))
    return run


@pytest.mark.parametrize("name, new", [("prederror", "prederror_plain"), ("kick", "kick"),
                                       ("growing", "growing")])
def test_a_migrated_run_holds_what_the_loop_now_writes(runs, tmp_path, name, new):
    run = _legacy_run(name, runs[new][0], tmp_path)
    (report,) = migrate_logs.trajectory([run], keep=False)
    assert report["check"] == "ok" and report["moved"] == ["stream.jsonl", "updates.jsonl"]
    got, want = load(run), load(runs[new][0])
    assert sorted(got) == sorted(k for k in want if k != "planned" and not k.startswith("cem_"))
    for key, value in got.items():
        assert value.dtype == want[key].dtype, key
        assert np.array_equal(value, want[key], equal_nan=True), key
    if name == "growing":
        parts = report["parts"]
        assert parts["contact_steps"] > 0 and parts["part_not_touched"] == 0, parts
    (rerun,) = migrate_logs.trajectory([run], keep=False)  # checks the legacy files, moves none
    assert rerun["wrote"] is False and rerun["check"] == "ok" and rerun["moved"] == []


def test_a_stream_the_replay_disagrees_with_moves_nothing(runs, tmp_path):
    run = _legacy_run("kick", runs["kick"][0], tmp_path)
    tasks = [json.loads(line) for line in open(run / "stream.jsonl")]
    tasks[0]["kicks"][0]["speed"] += 1  # a kick the env did not draw
    (run / "stream.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (report,) = migrate_logs.trajectory([run], keep=False)
    assert report["check"] == "mismatch {'kicks': 1}" and report["moved"] == []
    assert (run / "stream.jsonl").exists() and not (run / "legacy").exists()


def _heldout_run(tmp_path, rows=None):
    """A run dir holding the old prederror run's heldout.jsonl (or rows), and its rows."""
    run = tmp_path / "run"
    run.mkdir(parents=True)
    if rows is None:
        lines = gzip.decompress((LEGACY / "prederror" / "heldout.jsonl.gz").read_bytes())
        rows = [json.loads(line) for line in lines.decode().splitlines()]
    (run / "heldout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run, rows


def test_heldout_converts_each_row_to_its_step_file(tmp_path):
    _, rows = _heldout_run(tmp_path / "old")
    for key in ("loss", "latent", "segment_z_loss"):  # a second stage, one segment short
        rows[0][key]["stage1"] = rows[0][key]["stage0"]
    rows[0]["segment_z_loss"]["stage1"] = rows[0]["segment_z_loss"]["stage0"][:-1]
    run, _ = _heldout_run(tmp_path, rows)
    (report,) = migrate_logs.heldout([run], keep=False)
    assert report["check"] == "ok" and report["wrote"] == [0, 4, 8]
    assert report["moved"] == ["heldout.jsonl"]
    for row in rows:
        f = load(run / "heldout" / f"step{row['step']}.npz")
        assert sorted(f) == sorted(HELDOUT)  # no rows
        for s, stage in enumerate(sorted(row["loss"])):
            for term, value in row["loss"][stage].items():
                assert f[f"stage_{term}"][s] == np.float32(value), (term, s)
            for key, value in row["latent"][stage].items():
                assert f[key][s] == np.float32(value), (key, s)
            z = np.float32(row["segment_z_loss"][stage])
            assert np.array_equal(f["segment_z_loss"][s, : len(z)], z)
            assert np.isnan(f["segment_z_loss"][s, len(z) :]).all()
    (rerun,) = migrate_logs.heldout([run], keep=False)  # checks against legacy/, moves nothing
    assert rerun["wrote"] == [] and rerun["check"] == "ok" and rerun["moved"] == []


def test_heldout_moves_nothing_when_a_file_disagrees(tmp_path):
    run, _ = _heldout_run(tmp_path)
    list(migrate_logs.heldout([run], keep=True))
    f = load(run / "heldout" / "step4.npz")
    f["stage_loss"][0] += 1e-3
    np.savez(run / "heldout" / "step4.npz", **f)
    (report,) = migrate_logs.heldout([run], keep=False)
    assert report["check"] == "mismatch ['step4 stage_loss']" and report["moved"] == []
    assert (run / "heldout.jsonl").exists() and not (run / "legacy").exists()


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
        assert f["success"].tolist() == row["successes"] and f["ckpt_step"] == 1000
        assert np.array_equal(f["final_state"], np.float32(row["final_states"]))
        assert np.array_equal(f["margin"], np.float32(row["margin"]))
    reports = list(migrate_logs.success([run], keep=False))  # checks the kept file, moves it
    assert reports[0]["wrote"] is False and reports[0]["moved"] == ["success/step1000.json"]
    assert json.loads((run / "legacy/success/step1000.json").read_text()) == row
    assert list(migrate_logs.success([run], keep=False)) == []  # nothing left to convert


def test_success_moves_nothing_when_the_npz_disagrees(tmp_path):
    run = tmp_path / "run"
    _success_json(run / "success" / "step0.json", 0, [True, False])
    migrate_logs.save_success(run / "success" / "step0.npz", [True, True], margin=[-1, -1],
                              gpu="NVIDIA L40S", t_eval_s=12.5, ckpt_step=0, ckpt_stage=0,
                              final_state=np.zeros((2, D)))
    (report,) = migrate_logs.success([run], keep=False)
    assert report["check"].startswith("mismatch") and report["moved"] == []
    assert (run / "success/step0.json").exists() and not (run / "legacy").exists()


def test_oracle_splits_success_and_config_and_copies_the_jsons(tmp_path):
    src, out = tmp_path / "oracle", tmp_path / "out"
    env_cfg = OmegaConf.load(ENV_DIR / "square_growing.yaml")
    worlds = {s: json.loads(json.dumps(stage_world(env_cfg, s))) for s in range(4)}
    rows = {}
    for name, stage, kicks in (("stage0", 0, "known"), ("stage1", 1, "known"),
                               ("stage0-kicks_unknown", 0, "unknown")):
        rows[name] = {"environment": "square_growing", "stage": stage, "world": worlds[stage],
                      "commit": "7f82bf7", "future_kicks": kicks, "successes": [stage == 1, True],
                      "reached_replan": [3, 4], "t_eval_s": 9.0, "workers": 32, "seed": 100,
                      "planner": {"max_iter": 20}, "objective": {"mode": "staged"}}
        (src / "square_growing").mkdir(parents=True, exist_ok=True)
        (src / "square_growing" / f"{name}.json").write_text(json.dumps(rows[name]))
    reports = list(migrate_logs.oracle(src, out))
    assert [r["check"] for r in reports] == ["ok"] * 3
    env = out / "square_growing"
    for name, npz in (("stage0", "success/stage0.npz"), ("stage1", "success/stage1.npz"),
                      ("stage0-kicks_unknown", "success/kicks-unknown/stage0.npz")):
        f = load(env / npz)
        assert sorted(f) == ["ckpt_stage", "success"] and f["ckpt_stage"] == rows[name]["stage"]
        assert f["success"].tolist() == rows[name]["successes"]
        assert json.loads((env / "legacy" / f"{name}.json").read_text()) == rows[name]
        assert (src / "square_growing" / f"{name}.json").exists()  # copied, not moved
    config = yaml.safe_load((env / "config.yaml").read_text())
    assert config["future_kicks"] == "known" and config["seed"] == 100
    assert config["world"] == worlds  # every stage's, as oracle_eval_hanqi.py writes it
    unknown = yaml.safe_load((env / "success/kicks-unknown/config.yaml").read_text())
    assert unknown == {**config, "future_kicks": "unknown"}


EVAL = {"seed": 100, "plan_cfg": "adajepa_plan_cem_pushobj.yaml",
        "planner": {"_target_": "planning.mpc.MPCPlanner", "replay_env": False,
                    "skip_done": True}}  # conf/online/eval.yaml as the old evals ran it


def _budget(group, job, budget, steps, flip=None):
    run = group / "budgets" / job / budget / "contact-square_seed0"
    for step in steps:
        _success_json(run / "success" / f"step{step}.json", step, [True, step == flip])
    return run


def _variants(group, tmp_path):
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump(EVAL))
    return list(migrate_logs.variants(group / "budgets", tmp_path / "eval.yaml", None, None,
                                      keep=False))


def test_variants_keep_one_copy_of_a_budget_and_move_the_copies(tmp_path):
    group = tmp_path / "group"
    _budget(group, "1", "budget-s200-i10-r20", (0, 1000, 2000))
    _budget(group, "2", "budget-s200-i10-r20", (0, 2000, 3000))  # 3000 in the smaller copy
    _budget(group, "2", "budget-s300-i20-r40-adajepa-base", (2500,))
    reports = _variants(group, tmp_path)
    assert all(r["check"] == "ok" for r in reports)
    assert reports[-1]["moved"] == ["budgets"] and (group / "legacy/budgets/2").is_dir()
    out = group / "contact-square_seed0" / "success"
    assert sorted(p.name for p in (out / "budget-s200-i10-r20").iterdir()) == [
        "config.yaml", "step0.npz", "step1000.npz", "step2000.npz", "step3000.npz"]
    assert yaml.safe_load((out / "budget-s200-i10-r20" / "config.yaml").read_text()) == {
        **EVAL, "record_trajectory": False, "planner": {
            **EVAL["planner"], "sub_planner": {"num_samples": 200, "opt_steps": 10},
            "max_iter": 20}}
    assert yaml.safe_load((out / "budget-s300-i20-r40-adajepa-base/config.yaml").read_text()) == {
        **EVAL, "record_trajectory": False, "checkpoint": "model_step0.pth", "planner": {
            **EVAL["planner"], "_target_": "planning.adajepa_mpc.AdaJEPAMPCPlanner",
            "replay_env": True, "sub_planner": {"num_samples": 300, "opt_steps": 20},
            "max_iter": 40}}


def test_variants_move_nothing_when_copies_disagree(tmp_path):
    group = tmp_path / "group"
    _budget(group, "1", "budget-s200-i10-r20", (0, 1000))
    _budget(group, "2", "budget-s200-i10-r20", (1000,), flip=1000)
    reports = _variants(group, tmp_path)
    assert reports[-1] == {"source": str(group / "budgets"), "check": "failed", "moved": []}
    assert (group / "budgets").is_dir() and not (group / "legacy").exists()
