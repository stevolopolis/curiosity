"""Identify the report runs and recount their short-oracle successes from simulator states."""

import yaml

from analysis import dns_pairs


def _setup(world):
    return yaml.safe_load((dns_pairs.ENV / f"{world}.yaml").read_text())["setup"]


def _run(group, policy, world, seed, *, dns=False, dino=False):
    run = group / f"{policy}-{world}_seed{seed}"
    cfg = yaml.safe_load((run / ".hydra/config.yaml").read_text())
    if (cfg["policy"]["name"], cfg["environment"]["name"], cfg["seed"]) != (policy, world, seed):
        raise ValueError(f"{run}: wrong policy, environment or training seed")
    cem = {"dns_k": 3} if dns else {}
    if dino and policy in ("prederror", "disagree_ensemble_p2e_lr"):
        cem = {"fast_dino": True}
    if cfg["policy"].get("cem", {}) != cem:
        raise ValueError(f"{run}: unexpected exploration planner")
    if cfg["updater"].get("microbatch") != (4 if dino else None):
        raise ValueError(f"{run}: unexpected update microbatch")
    env = cfg["environment"]
    if env["setup"] != _setup(world) or env["curriculum"]:
        raise ValueError(f"{run}: unexpected environment setup")
    epoch = "step10000" if world == "square_circle" else "latest"
    if cfg["model_epoch"] != epoch:
        raise ValueError(f"{run}: expected starting checkpoint {epoch}")
    return run


def _oracle(run, world, step, *, dino=False):
    folder = run / "success" / ("fast-oracle" if dino else "oracle-short-goals")
    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    planner = {"_target_": "planning.mpc.MPCPlanner", "replay_env": False, "skip_done": True}
    if dino:
        planner["sub_planner"] = {"fast_dino": True}
    if (cfg["seed"] != 100 or cfg["goal_set"] != "oracle_short" or cfg["planner"] != planner
            or cfg["plan_cfg"] != "adajepa_plan_cem_pushobj.yaml" or cfg.get("objective")):
        raise ValueError(f"{folder}: unexpected oracle evaluation settings")
    pairs, _ = dns_pairs._goals(world, "oracle_short")
    ok, gpu = dns_pairs._read(folder / f"step{step}.npz", pairs, step)
    return {"solved": int(ok.sum()), "goals": len(ok), "gpu": gpu}
