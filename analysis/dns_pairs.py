"""Frozen MPC successes on the paper's goal pairs, with and without DNS exploration.

Run from the checkout with the short oracle goal files:
python -m analysis.dns_pairs <original online root> <DNS root> <out.csv> [--pilot]
Use --reference-only to audit the original CEM runs before DNS results arrive.
"""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import yaml

from analysis.arm_names import arm_name

ENV = Path(__file__).resolve().parents[1] / "conf/online/environment"
ARMS = ("prederror", "novelty", "disagree")
WORLDS = ("square", "square_circle", "square_teleport")
STEPS = range(0, 10001, 1000)


def _goals(world, split):
    suffix = "" if split == "contact" else ".oracle_short"
    file = ENV / f"{world}{suffix}.goals.json"
    stage = json.loads(file.read_text())["stages"][0]
    if len(stage["eval"]) != 150:
        raise ValueError(f"{file}: expected 150 goals")
    groups = {split: np.ones(150, dtype=bool)}
    if world == "square_teleport" and split == "oracle_short":
        mask = np.array([tag["teleport"] for tag in stage["eval_tags"]], dtype=bool)
        if mask.shape != (150,) or mask.sum() != 50:
            raise ValueError(f"{file}: expected 50 tagged goals")
        groups["teleport"] = mask
    return {key: np.array([p[key] for p in stage["eval"]], np.float32)
            for key in ("start", "goal")}, groups


def _success(goal, state):
    """PushTWrapper.eval_state for a square, optionally followed by a circle.

    The square's symmetry period is pi/2. The circle's orientation is immaterial.
    Each object's positional tolerance includes the agent and that object jointly.
    """
    delta = goal.astype(float) - state
    angle = (delta[:, 4] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    ok = np.abs(angle) < np.pi / 9
    for i in range(2, delta.shape[1] - 2, 3):
        ok &= np.linalg.norm(delta[:, [0, 1, i, i + 1]], axis=1) < 20
    return ok


def _read(file, pairs, step):
    with np.load(file) as data:
        ep = data["episode"]
        last = np.flatnonzero(np.r_[np.diff(ep) != 0, True])
        if not np.array_equal(ep[last], np.arange(150)) or int(data["ckpt_step"]) != step:
            raise ValueError(f"{file}: unexpected checkpoint or goal order")
        if not np.array_equal(data["seed"], ep * 100 + 1):
            raise ValueError(f"{file}: different evaluation seeds")
        for key in pairs:
            if not np.array_equal(data[key], pairs[key][ep]):
                raise ValueError(f"{file}: different {key} states")
        if not np.isfinite(data["goal_latent_dist"]).all():
            raise ValueError(f"{file}: nonfinite goal distances")
        ok = _success(pairs["goal"], data["states"][last, -1])
        if not np.array_equal(ok, data["success"]):
            mismatch = np.flatnonzero(ok != data["success"])
            raise ValueError(f"{file}: final states disagree at {mismatch}")
        return ok, str(data["gpu"])


def _run(root, arm, world, seed):
    """The arm's run in root, a folder named after its policy: the arm's name now or its old one."""
    runs = []
    for cfg in root.glob(f"*-{world}_seed{seed}/.hydra/config.yaml"):
        run, policy = cfg.parents[1], yaml.safe_load(cfg.read_text())["policy"]
        if arm_name(policy) == arm and run.name == f"{policy['name']}-{world}_seed{seed}":
            runs.append(run)
    if len(runs) != 1:
        raise ValueError(f"{root}: {len(runs)} runs of {arm} in {world}, seed {seed}")
    return runs[0]


def _check_cfg(cem, dns):
    def read(run, name):
        return yaml.safe_load((run / name).read_text())

    a, b = (read(run, ".hydra/config.yaml") for run in (cem, dns))
    if b["policy"].pop("cem") != {"dns_k": 3} or a["policy"].pop("cem") != {}:
        raise ValueError(f"{dns}: unexpected policy overrides")
    b["wandb"]["group"] = a["wandb"]["group"]
    b["policy"]["name"] = a["policy"]["name"]  # one arm (_run), under its old name or not
    if a != b or read(dns, "cem.yaml") != dict(read(cem, "cem.yaml"), dns_k=3):
        raise ValueError(f"{dns}: training configuration differs")
    oracle = "success/oracle-short-goals/config.yaml"
    if read(cem, oracle) != read(dns, oracle):
        raise ValueError(f"{dns}: oracle configuration differs")


def _rows(args):
    arms = ARMS[:1] if args.pilot else ARMS
    for arm, world, seed in product(arms, WORLDS, range(1 if args.pilot else 3)):
        prior = seed == 0 and world != "square_teleport"
        source = "prior-work-forms" if prior else "long-plan-execution"
        cem = _run(args.original / f"online-explorers-{source}", arm, world, seed)
        if not args.reference_only:
            dns = _run(args.dns, arm, world, seed)
            _check_cfg(cem, dns)
        for split in ("contact", "oracle_short"):
            pairs, groups = _goals(world, split)
            path = Path("success") / ("" if split == "contact" else "oracle-short-goals")
            for step in STEPS:
                file = path / f"step{step}.npz"
                base, gpu = _read(cem / file, pairs, step)
                if not args.reference_only:
                    new, new_gpu = _read(dns / file, pairs, step)
                for group, mask in groups.items():
                    row = dict(arm=arm, environment=world, seed=seed, step=step, split=group,
                               goals=int(mask.sum()), cem=int(base[mask].sum()), cem_gpu=gpu)
                    if not args.reference_only:
                        row.update(dns=int(new[mask].sum()), dns_gpu=new_gpu,
                                   gained=int((new & ~base & mask).sum()),
                                   lost=int((base & ~new & mask).sum()))
                        row["delta"] = row["dns"] - row["cem"]
                    yield row
        print(f"checked {arm}-{world}_seed{seed}", flush=True)


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "dns", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    rows = list(_rows(args))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    _main()
