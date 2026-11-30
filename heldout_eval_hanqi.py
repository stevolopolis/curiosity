"""Held-out losses of one checkpoint on an environment's held-out sets: online_train.py's held-out
losses (online/evals.py's heldout_losses, on probe_segments' replays), for a saved checkpoint or
the released model, on any held-out file of the environment, e.g. its own (the yaml's) and its
oracle set (online/collect_oracle_hanqi.py). The model, preprocessor and updater are built as
online_train.py builds them, from train.yaml composed with environment=<name>.

Writes <out> (JSON): per held-out file, per stage, each loss term's mean over the segments, the
latents' collapse statistics and z_loss per segment.

usage (worktree root, CPU or GPU):
  python heldout_eval_hanqi.py <environment name> --ckpt-base-path <release model dir>
      [--ckpt <model .pth>] [--heldout <file> ...] [--out <json>]
"""

import argparse
import json
import time
from pathlib import Path

import gym
import hydra
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from online.environment import ENV_DIR, stage_world
from online.evals import heldout_losses
from online.stream import probe_segments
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
                        "heldout_<ckpt stem>.json")
    args = parser.parse_args()

    with initialize_config_dir(str(ROOT / "conf" / "online"), version_base=None):
        cfg = compose("train", overrides=[f"environment={args.environment}",
                                          f"ckpt_base_path={args.ckpt_base_path}"])
    env_cfg = cfg.environment
    files = args.heldout or [env_cfg.heldout, f"{args.environment}.oracle.heldout.json"]
    model_path = Path(cfg.ckpt_base_path)
    ckpt = Path(args.ckpt or model_path / "checkpoints" / f"model_{cfg.model_epoch}.pth")
    out = Path(args.out or ROOT / "eval_outputs" / "oracle_heldout_hanqi" / args.environment
               / f"heldout_{ckpt.stem}.json")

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

    result = {"environment": args.environment, "ckpt": str(ckpt),
              "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
              "files": {}}
    for name in files:
        t0 = time.perf_counter()
        heldout = json.loads((ENV_DIR / name).read_text())
        probes = probe_segments(env, preprocessor, model_cfg.frameskip, heldout, worlds)
        means, z_losses, latents = heldout_losses(trainer, probes)
        result["files"][name] = {"segments": {k: len(v) for k, v in z_losses.items()},
                                 "loss": means, "latent": latents, "segment_z_loss": z_losses}
        print(f"{args.environment} {name}: " + " ".join(
            f"{k} z_visual_loss={v['z_visual_loss']:.4f} (n={len(z_losses[k])})"
            for k, v in means.items()) + f" ({time.perf_counter() - t0:.1f}s)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
