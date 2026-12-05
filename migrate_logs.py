"""Convert old online run logs to the npz run-log format (online/trajectory.py), keeping every old
file under a legacy/ subdirectory of its folder, at its old relative path.

Each command writes the new files first, then checks them against the old ones, then moves the
old files into legacy/, unless --keep (a reader still uses them). A source whose new file exists
is not written again, so a command reruns: on files kept by an earlier run, it checks and moves.
A failed check moves nothing. Each command prints a JSON line per source: what it wrote, the
check and what it moved.

- success <run dir> ...: each success/step<k>.json (frozen-MPC success of checkpoint k) to
  success/step<k>.npz: per goal success, margin, final_state; gpu, t_eval_s, step, stage.
  Check: every field equals the JSON's, per goal.
- oracle <in dir> <out dir>: oracle_eval_hanqi.py's <env>/stage<k>.json to
  <out dir>/<env>/success/stage<k>.npz (per goal success) and <env>/config.yaml (planner,
  objective, commit, seed, workers, future_kicks; world per stage); a stage<k>-kicks_unknown.json
  to success/kicks-unknown/ with its own config.yaml. The JSONs are copied to <env>/legacy/, never
  moved: the in dir stays as it is.
- variants <copies dir> ...: an eval variant's copies of runs, <copies dir>/<job>/[<variant>/]<run>
  (the MPC budget grid's budgets/<job>/budget-s<N>-i<M>-r<R>[-adajepa][-base]/<run>, the
  released model's base/<job>/<run>: variant base), to <group>/<run>/success/<variant>/
  {config.yaml, step<k>.npz}, the group being the copies dir's parent. A variant in several jobs
  must score the same per goal at their common steps; the copy with the most steps is kept. Then
  the copies dir moves to <group>/legacy/.

usage (repo root, ts env): python migrate_logs.py <command> <args> [--keep]
"""

import argparse
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

ORACLE_CONFIG = ("planner", "objective", "commit", "seed", "workers", "future_kicks")
BUDGET = re.compile(r"budget-s(\d+)-i(\d+)-r(\d+)(-adajepa)?(-base)?$")
ADAJEPA = {"_target_": "planning.adajepa_mpc.AdaJEPAMPCPlanner", "replay_env": True}  # adajepa.sbatch
RELEASED = "model_step0.pth"  # the run's step-0 checkpoint: the released model


def _save_npz(path, arrays):
    """Save the arrays to path in one go: readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _save_yaml(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(config), path)


def _to_legacy(root, paths):
    """Move each path under root to root/legacy/<its path relative to root>; returns them."""
    moved = []
    for path in paths:
        dst = root / "legacy" / path.relative_to(root)
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        path.rename(dst)
        moved.append(str(path.relative_to(root)))
    return moved


def _success_arrays(row):
    """A success JSON's row as the npz's fields."""
    return {
        "success": np.asarray(row["successes"], bool),
        "margin": np.asarray(row["margin"], np.float32),
        "final_state": np.asarray(row["final_states"], np.float32),
        "gpu": np.asarray(row["gpu"]),
        "t_eval_s": np.float32(row["t_eval_s"]),
        "step": np.int64(row["step"]),
        "stage": np.int64(row["stage"]),
    }


def _check_success(npz, row):
    """Each field of the npz against the JSON's row: the mismatched fields (empty: equal)."""
    with np.load(npz) as f:
        got = dict(f)
    want = _success_arrays(row)
    return [k for k in want if k not in got or got[k].dtype != want[k].dtype
            or not np.array_equal(got[k], want[k])]


def _convert_success(json_path, npz_path, keep, root):
    """Write npz_path from the success JSON, check it, move the JSON to root's legacy/ (unless
    keep): the source's report."""
    row = json.loads(json_path.read_text())
    wrote = not npz_path.exists()
    if wrote:
        _save_npz(npz_path, _success_arrays(row))
    bad = _check_success(npz_path, row)
    moved = [] if keep or bad else _to_legacy(root, [json_path])
    return {"source": str(json_path), "new": str(npz_path), "wrote": wrote,
            "check": "ok" if not bad else f"mismatch {bad}", "moved": moved}


def success(run_dirs, keep):
    """The success command: each run's success/step<k>.json."""
    for run in map(Path, run_dirs):
        for path in sorted((run / "success").glob("step*.json"), key=lambda p: int(p.stem[4:])):
            yield _convert_success(path, path.with_suffix(".npz"), keep, run)


def oracle(in_dir, out_dir):
    """The oracle command: each <env>/stage<k>[-kicks_unknown].json, copied to legacy/."""
    for env_dir in sorted(p for p in Path(in_dir).iterdir() if p.is_dir()):
        out = Path(out_dir) / env_dir.name
        configs = {}  # per variant ("" or kicks-unknown)
        for path in sorted(env_dir.glob("stage*.json")):
            row = json.loads(path.read_text())
            assert row["environment"] == env_dir.name, path
            variant = "kicks-unknown" if path.stem.endswith("-kicks_unknown") else ""
            config = configs.setdefault(variant, {**{k: row[k] for k in ORACLE_CONFIG},
                                                  "world": {}})
            assert all(config[k] == row[k] for k in ORACLE_CONFIG), path  # one config a variant
            config["world"][row["stage"]] = row["world"]
            npz = out / "success" / variant / f"stage{row['stage']}.npz"
            wrote = not npz.exists()
            if wrote:
                _save_npz(npz, {"success": np.asarray(row["successes"], bool)})
            with np.load(npz) as f:
                ok = f["success"].dtype == bool and f["success"].tolist() == row["successes"]
            legacy = out / "legacy" / path.name
            if ok and not legacy.exists():
                legacy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, legacy)
            yield {"source": str(path), "new": str(npz), "wrote": wrote,
                   "check": "ok" if ok else "mismatch ['success']",
                   "copied": str(legacy) if ok else None}
        for variant, config in configs.items():
            path = out / "success" / variant / "config.yaml" if variant else out / "config.yaml"
            if not path.exists():
                _save_yaml(path, config)


def _variant_config(variant):
    """An eval variant's settings, as online_eval.py's overrides of conf/online/eval.yaml."""
    if variant == "base":
        return {"checkpoint": RELEASED}
    n, m, r, adajepa, base = BUDGET.match(variant).groups()
    planner = {"sub_planner": {"num_samples": int(n), "opt_steps": int(m)}, "max_iter": int(r)}
    config = {"planner": {**(ADAJEPA if adajepa else {}), **planner}}
    return {**config, "checkpoint": RELEASED} if base else config


def _rows(copy):
    """A copy's success rows by step."""
    rows = (json.loads(p.read_text()) for p in (copy / "success").glob("step*.json"))
    return {r["step"]: r for r in rows}


def variants(copies_dirs, keep):
    """The variants command: each copies dir's variants, kept copies converted, then the copies
    dir to its group's legacy/ once every check passed."""
    for copies in map(Path, copies_dirs):
        group = copies.parent
        found = defaultdict(list)  # (run, variant) -> its copies
        for run in sorted(copies.glob("*/*/*" if copies.name == "budgets" else "*/*")):
            variant = run.parent.name if copies.name == "budgets" else "base"
            found[(run.name, variant)].append(run)
        ok = True
        for (run, variant), runs in sorted(found.items()):
            scored = [_rows(r) for r in runs]
            kept = max(range(len(runs)), key=lambda i: len(scored[i]))
            same = all(  # the per-goal fields at the common steps
                a[s][k] == b[s][k] for a in scored for b in scored for s in set(a) & set(b)
                for k in ("successes", "margin", "final_states", "stage"))
            out = group / run / "success" / variant
            if not (out / "config.yaml").exists():
                _save_yaml(out / "config.yaml", _variant_config(variant))
            for step, row in sorted(scored[kept].items()):
                report = _convert_success(runs[kept] / "success" / f"step{step}.json",
                                          out / f"step{step}.npz", True, group)
                ok &= report["check"] == "ok" and same
                yield {**report, "variant": variant, "copies": [str(r) for r in runs],
                       "copies_equal": same}
        moved = [] if keep or not ok else _to_legacy(group, [copies])
        yield {"source": str(copies), "check": "ok" if ok else "failed", "moved": moved}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("success", "variants"):
        p = sub.add_parser(name)
        p.add_argument("dirs", nargs="+")
        p.add_argument("--keep", action="store_true", help="leave the old files where they are")
    p = sub.add_parser("oracle")
    p.add_argument("in_dir")
    p.add_argument("out_dir")
    args = parser.parse_args()
    if args.command == "success":
        reports = success(args.dirs, args.keep)
    elif args.command == "variants":
        reports = variants(args.dirs, args.keep)
    else:
        reports = oracle(args.in_dir, args.out_dir)
    failed = 0
    for report in reports:
        print(json.dumps(report), flush=True)
        failed += report["check"] != "ok"
    raise SystemExit(failed > 0)


if __name__ == "__main__":
    main()
