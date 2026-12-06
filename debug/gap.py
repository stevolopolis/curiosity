# Per env step: ours (CPU, float64 of the encoder's float32) vs the eval's goal_latent_dist, for goals given.
import sys, numpy as np, gym
sys.argv += []
sys.path.insert(0, "/scratch/hx2707/CVCourse/curiosity-exploration-videos")
from analysis import eval_latents as E
from omegaconf import OmegaConf
from pathlib import Path
run, ev, goals = sys.argv[1], sys.argv[2], [int(g) for g in sys.argv[3].split(",")]
table = E.load(ev); step, st = int(table["ckpt_step"]), int(table["ckpt_stage"])
run_cfg = OmegaConf.load(Path(run) / ".hydra" / "config.yaml")
wm, pre, ckpt, mc = E._model(run, step, "cpu")
sim = gym.make(mc.env.name, *mc.env.args, **mc.env.kwargs); sim.update_env(E.stage_world(run_cfg.environment, st))
alpha = E.eval_alpha(ev)
for g in goals:
    rows = E.goal_rows(table, g)
    obses, states, diff = E.replay(sim, table, rows)
    mse = E.latent_mse(wm, pre, obses, E.goal_obs(sim, table, rows), "cpu")
    d = table["goal_latent_dist"]
    theirs = np.concatenate([d[rows[0]]] + [d[r][1:] for r in rows[1:]]).astype(np.float64)
    ours = mse["visual"] + alpha * mse["proprio"]
    ab = np.abs(ours - theirs); rel = ab / np.abs(theirs)
    print(f"goal {g}: dtype {d[rows[0]].dtype}; theirs min {theirs.min():.4g} max {theirs.max():.4g}; abs max {ab.max():.3g} at {ab.argmax()}; rel max {rel.max():.3g} at {rel.argmax()} (theirs {theirs[rel.argmax()]:.4g}, ours {ours[rel.argmax()]:.4g}); rel median {np.median(rel):.2g}; n rel>1e-3: {(rel>1e-3).sum()}")
