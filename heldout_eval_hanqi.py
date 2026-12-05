"""Held-out losses of one checkpoint on an environment's held-out sets: online_train.py's held-out
losses (online/evals.py's heldout_losses, on probe_segments' replays), for a saved checkpoint or
the released model, on any held-out file of the environment, e.g. its own (the yaml's) and its
oracle set (online/collect_oracle_hanqi.py). The model, preprocessor and updater are built as
online_train.py builds them, from train.yaml composed with environment=<name>.

Writes, per held-out file, <out>/<file stem>.npz in a run's held-out format
(online/trajectory.py): a row per segment model step with its loss terms, and the latents'
collapse statistics per stage.

usage (worktree root, CPU or GPU):
  python heldout_eval_hanqi.py <environment name> --ckpt-base-path <release model dir>
      [--ckpt <model .pth>] [--heldout <file> ...] [--out <dir>]
"""

import argparse
import json
import time
from pathlib import Path

import gym
import hydra
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from online.environment import ENV_DIR, stage_world
from online.evals import heldout_losses
from online.stream import probe_segments
from online.trajectory import save_heldout
from plan import load_model, segments_dset
from preprocessor import Preprocessor

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("environment", help="a conf/online/environment/ name")
    parser.add_argument("--ckpt-base-path", required=True, help="the released model dir")
    parser.add_argument("--ckpt", help="a model .pth (a run's checkpoints/model_step<k>.pth); "
                        "default: the release's checkpoints/model_latest.pth")
    parser.add_argument("--heldout", nargs="+", help="held-out files beside the yaml; default: "
                        "the yaml's and <name>.oracle.heldout.json")
    parser.add_argument("--out", help="default: eval_outputs/oracle_heldout_hanqi/<name>/"
                        "<ckpt stem>")
    args = parser.parse_args()

    with initialize_config_dir(str(ROOT / "conf" / "online"), version_base=None):
        cfg = compose("train", overrides=[f"environment={args.environment}",
                                          f"ckpt_base_path={args.ckpt_base_path}"])
    env_cfg = cfg.environment
    files = args.heldout or [env_cfg.heldout, f"{args.environment}.oracle.heldout.json"]
    model_path = Path(cfg.ckpt_base_path)
    ckpt = Path(args.ckpt or model_path / "checkpoints" / f"model_{cfg.model_epoch}.pth")
    out = Path(args.out or ROOT / "eval_outputs" / "oracle_heldout_hanqi" / args.environment
               / ckpt.stem)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_cfg = OmegaConf.load(model_path / "hydra.yaml")
    wm = load_model(ckpt, model_cfg, model_cfg.num_action_repeat, device=device)
    wm.eval()
    wm.requires_grad_(False)
    dset = segments_dset(model_cfg)
    preprocessor = Preprocessor(
        action_mean=dset.action_mean, action_std=dset.action_std,
        state_mean=dset.state_mean, state_std=dset.state_std,
        proprio_mean=dset.proprio_mean, proprio_std=dset.proprio_std,
        transform=dset.transform,
    )
    env = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs).unwrapped
    worlds = [stage_world(env_cfg, s) for s in range(len(env_cfg.curriculum) + 1)]
    trainer = hydra.utils.instantiate(cfg.updater, wm=wm)

    for name in files:
        t0 = time.perf_counter()
        heldout = json.loads((ENV_DIR / name).read_text())
        probes = probe_segments(env, preprocessor, model_cfg.frameskip, heldout, worlds)
        rows, latents = heldout_losses(trainer, probes)
        stages = sorted(latents)
        path = save_heldout(out / f"{Path(name).stem}.npz", rows, *(
            [latents[s][k] for s in stages] for k in ("latent_std", "latent_erank")))
        visual = {s: np.nanmean([r["z_visual_loss"] for r in rows if r["stage"] == s])
                  for s in stages}
        print(f"{args.environment} {name}: " + " ".join(
            f"stage{s} z_visual_loss={v:.4f}" for s, v in visual.items())
            + f" -> {path} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
