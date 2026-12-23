"""The online phase: AdaJEPA adapts on a stream of targets and is never reset.

The environment (conf/online/environment/; online/environment.py, which checks it first) is the
world, its goals and its held-out segments. Each target is a task, a train pair of the stage
current at its start: reach the pair's goal state from its start state, the goal frame rendered
from the goal state in the stage's world. A run takes the stage's pairs in an order drawn from
`seed`. The stream runs `steps` loop steps, a chunk of one model step each, a target every
chunks_per_target and at each curriculum change, which lands at its target's start. The policy
(conf/online/policy/) picks each env step's action. Each chunk goes to the buffer
(conf/online/buffer/; online/buffer.py: the merged recent-N buffer, as AdaJEPAMPCPlanner keeps
it), and every update_every chunks the updater (conf/online/updater/; online/updaters.py) runs
finetune once on its batch. A policy with an update method trains its own models after each
update that trains the world model, on the same batch (online/explorers/curiosity.py's
disagree_ensemble).

The run's logs (online/trajectory.py's format):
- trajectory/steps<first>-<last>.npz: a row per loop step, TRAJECTORY_STEPS_PER_FILE a file: the
  states, actions, contacts, kicks and put-backs, the goal check, whether the row is a probe row
  (probe), the world model's latents of each state's frame, by the model the row ran under (CEM
  planned it with), before the step's update (z_visual, z_proprio), and, with record_trajectory
  (on by default), where CEM planned, its candidates, their scores, the plan and, on a probe
  row, the score map; an exploration CEM's (online/explorers/) also the plan's first step's
  predicted and real score and, on a probe row, the true score map, from plans run in copies of
  the env (online/env_copies.py, over the job's CPUs), and its candidates extended to
  LONG_HORIZON model steps;
- cem.yaml: the settings an exploration CEM runs with (its horizon in model steps), also in the
  wandb config under cem;
- at step 0, every eval.every steps and at the last: heldout/step<k>.npz, the loss terms on each
  stage's held-out segments, a row per segment model step, and the held-out latents' std and
  effective rank, to catch collapse; and a checkpoint in the released format, so plan.py loads
  the run dir. With eval.every null, the held-out file at step 0 alone and no checkpoints;
- wandb, against the loop step, the `step` field of every row: per update, its loss terms on
  its batch (train/*), the gradient norms and the weight drift, and the policy's own training
  (policy/*); per held-out file, each stage's means (heldout/*). The wandb run is in shared
  mode, so online_eval.py jobs log each checkpoint's success into it while it trains;
  WANDB_MODE=disabled or offline keeps that mode instead.
<run_dir>/done marks the end, just before the wandb run finishes.

`reset` picks how the world runs:
- per_task: each target restarts the env at its start state, in its stage's world; the buffer
  empties.
- never: the env starts once, at the first target's start state, and each target starts where
  the last ended. The buffer slides across targets. The agent's PD
  target is clipped into the arena, and each object pushed out through a wall is put back (an
  intervention: the chunk it falls in and the buffer are dropped). A curriculum change applies
  in place to its object: grow attaches its triangle, reshape rebuilds it as its shape. The
  object is shifted back inside the walls if its new part crosses one, and off the other objects
  if it sinks into one, and the agent is moved out if it sinks in (an intervention); the buffer
  is dropped, as the frames jump.
"""

import logging
import math
import os
import shutil
import time
from functools import partial
from pathlib import Path

import gym
import hydra
import numpy as np
import torch
import wandb
from omegaconf import OmegaConf

from online.env_copies import EnvCopies
from online.environment import clear_change, load, put_back, stage_world, to_prepare, validate
from online.explorers.base import clip_to_arena
from online.explorers.curiosity import _ScoreCEM, _ScorePolicy
from online.prediction_eval import heldout_losses
from online.stream import model_segment, probe_segments, stream_targets
from online.trajectory import (
    LOG_Z_LOSS,
    TRAJECTORY_STEPS_PER_FILE,
    CEMRecorder,
    heldout_means,
    latent_columns,
    probe_row,
    save_heldout,
    save_trajectory,
)
from online.trajectory import load as load_log
from plan import ALL_MODEL_KEYS, load_model, segments_dset
from preprocessor import Preprocessor
from utils import aggregate_dct, move_to_device, seed

log = logging.getLogger(__name__)


def _grad_norm(params):
    norms = [p.grad.norm() for p in params if p.grad is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def _save_checkpoint(wm, path, step):
    """Save in the released format: the full modules plus 'epoch'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: getattr(wm, k) for k in ALL_MODEL_KEYS if getattr(wm, k) is not None}
    payload["epoch"] = step
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)  # readers never see a partial file


def _observe(env):
    """The env's observation and state as they stand, as env.step returns them."""
    state = env._get_obs()
    proprio = np.concatenate((state[:2], state[-2:])) if env.with_velocity else state[:2]
    return {"visual": env._render_frame("rgb_array"), "proprio": proprio}, state


@torch.no_grad()
def _encode(wm, preprocessor, obs, device):
    """The world model's encoding of each frame of obs (the env's, stacked: visual (n, H, W, C),
    proprio (n, P)), each frame alone, as CEM encodes its start and goal frames: transform_obs,
    the model as it is (eval mode), without grad."""
    frames = {k: obs[k][:, None] for k in ("visual", "proprio")}
    return wm.encode_obs(move_to_device(preprocessor.transform_obs(frames), device))


def _change(env, change, obj):
    """Make the curriculum change to its object in place (PushTEnv.grow or reshape; obj: the
    object in the new stage's world), then clear_change's moves: the object's shift and the
    agent's new position, each None if it did not move."""
    i = change.object
    if change.change == "grow":
        env.grow(i, obj["grown"][-1])
    else:
        env.reshape(i, obj["shape"])
    shift, agent = clear_change(env, change)
    if shift is not None:
        env.blocks[i].position += tuple(shift)  # back inside the walls, off the other objects
        env.space.reindex_shapes_for_body(env.blocks[i])
    if agent is not None:
        env.agent.position = tuple(agent)  # the agent out of the objects
        env.space.reindex_shapes_for_body(env.agent)
    return shift, agent


@hydra.main(config_path="conf/online", config_name="train")
def main(cfg: OmegaConf):
    run_dir = Path(os.getcwd())
    log.info(f"Online run dir: {run_dir}")
    for name in ("trajectory", "heldout"):  # a rerun into a used run dir fails here
        (run_dir / name).mkdir()
    if cfg.reset not in ("per_task", "never"):
        raise ValueError(f"reset is per_task or never; got {cfg.reset!r}")
    per_task = cfg.reset == "per_task"
    validate(cfg.environment, cfg.steps, cfg.chunks_per_target)
    worlds = [stage_world(cfg.environment, s) for s in range(len(cfg.environment.curriculum) + 1)]
    seed(cfg.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model_path = Path(cfg.ckpt_base_path)
    model_cfg = OmegaConf.load(model_path / "hydra.yaml")
    wm = load_model(
        model_path / "checkpoints" / f"model_{cfg.model_epoch}.pth",
        model_cfg,
        model_cfg.num_action_repeat,
        device=device,
    )
    wm.eval()  # as BasePlanner leaves it; finetune() switches the adapted modules in and out
    wm.requires_grad_(False)  # likewise; finetune() enables the adapted parameters
    shutil.copy(model_path / "hydra.yaml", run_dir / "hydra.yaml")  # plan.py reads it beside
    frameskip = model_cfg.frameskip
    dset = segments_dset(model_cfg)
    preprocessor = Preprocessor(
        action_mean=dset.action_mean,
        action_std=dset.action_std,
        state_mean=dset.state_mean,
        state_std=dset.state_std,
        proprio_mean=dset.proprio_mean,
        proprio_std=dset.proprio_std,
        transform=dset.transform,
    )
    env = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs).unwrapped
    goal_env = gym.make(  # renders the targets' goal states off the stream env
        model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs
    ).unwrapped

    buffer = hydra.utils.instantiate(cfg.buffer)
    trainer = hydra.utils.instantiate(cfg.updater, wm=wm)

    goals = load(cfg.environment, "goals")
    targets = stream_targets(
        goals, cfg.environment.curriculum, cfg.steps, cfg.chunks_per_target, cfg.seed
    )
    log.info(f"{len(targets)} targets; train pairs per stage: "
             f"{[len(s['train']) for s in goals['stages']]}")
    t0 = time.perf_counter()
    probes = probe_segments(env, preprocessor, frameskip, load(cfg.environment, "heldout"), worlds)
    log.info(f"Replayed held-out segments in {time.perf_counter() - t0:.1f}s")
    policy = hydra.utils.instantiate(
        cfg.policy,
        wm=wm,
        preprocessor=preprocessor,
        frameskip=frameskip,
        action_dim=dset.action_dim * frameskip,
        seed=cfg.seed,
        arena_clip=not per_task,  # the loop clips each action into the arena (clip_to_arena)
        max_action=cfg.max_action,  # px: the planning policies' cap (cap_projection)
    )
    for key in ("cem", "execute_steps"):  # an explorer's keys, which others would drop
        if key in cfg.policy and not isinstance(getattr(policy, "cem", None), _ScoreCEM):
            raise ValueError(f"policy.{key}: {cfg.policy.name} has no exploration CEM")

    def where():
        """The loop step in progress and the agent's proprio as the env runs from it, at a CEM
        call: its row's states[0]."""
        return step + 1, obs["proprio"][None]

    probe = partial(probe_row, every=cfg.probe.every, rows=cfg.probe.rows)
    recorder, copies, rows = None, None, []  # the CEM calls; the env copies; the unsaved rows
    real = isinstance(policy, _ScorePolicy) and cfg.record_trajectory  # log real scores
    if real:  # the true map runs its plans in copies of env
        copies = EnvCopies((model_cfg.env.name, list(model_cfg.env.args),
                            OmegaConf.to_container(model_cfg.env.kwargs)))
    if hasattr(policy, "cem"):  # a policy without CEM plans no row
        recorder = CEMRecorder(env, preprocessor, frameskip, where, clip=not per_task,
                               fields=cfg.record_trajectory, probe=probe, copies=copies)
        policy.cem.recorder = recorder

    config = OmegaConf.to_container(cfg, resolve=True)
    if isinstance(getattr(policy, "cem", None), _ScoreCEM):  # the settings it runs with
        cem = policy.cem
        config["cem"] = {"horizon": cem.horizon, "var_scale": cem.var_scale,
                         "num_samples": cem.num_samples, "topk": cem.topk,
                         "opt_steps": cem.opt_steps, "reuse_actions": policy.reuse_actions}
        if cem.dns_k is not None:
            config["cem"]["dns_k"] = cem.dns_k
        OmegaConf.save(OmegaConf.create(config["cem"]), run_dir / "cem.yaml")
    for key in ("policy", "environment"):  # name columns; the full blocks under <key>_cfg
        config[f"{key}_cfg"] = config[key]
        config[key] = config[key]["name"]
    config["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        group=cfg.wandb.group,
        name=run_dir.name,
        config=config,
        dir=str(run_dir),
        settings=(  # let eval jobs write too; honour WANDB_MODE, which mode= overrides
            None
            if os.environ.get("WANDB_MODE") in ("disabled", "offline")
            else wandb.Settings(mode="shared", x_primary=True, x_label="train")
        ),
    )
    wandb.define_metric("step")
    wandb.define_metric("*", step_metric="step")  # plot on the logged step; shared drops step=

    def evaluate(step):
        """Held-out losses and a checkpoint at step 0, every eval.every steps and the last; with
        eval.every null, the held-out losses at step 0 alone."""
        every = cfg.eval.every
        if step == 0 or (every is not None and (step % every == 0 or step == cfg.steps)):
            t0 = time.perf_counter()
            held, latents = heldout_losses(trainer, probes)
            stages = sorted(latents)
            stats = {k: [latents[s][k] for s in stages] for k in ("latent_std", "latent_erank")}
            path = save_heldout(run_dir / "heldout" / f"step{step}.npz", held, **stats)
            means = heldout_means(load_log(path))  # per stage, as the readouts take them
            wandb.log({"step": step, **{f"heldout/stage{s}/{t}": v for t, per in means.items()
                                        for s, v in per.items()},
                       **{f"heldout/stage{s}/{k}": v for s in stages
                          for k, v in latents[s].items()}})
            log.info(f"heldout step={step} z_loss "
                     + " ".join(f"stage{s}={means['z_loss'][s]:.5f}" for s in stages)
                     + f" ({time.perf_counter() - t0:.1f}s)")
            if every is not None:
                path = run_dir / "checkpoints" / f"model_step{step}.pth"
                _save_checkpoint(wm, path, step)
                log.info(f"Saved {path}")

    def adapt_once():
        """One update on the buffer's batch: its wandb fields; none without a batch or a step."""
        batch = buffer.batch()
        if batch is None:  # empty after an intervention: no update
            return {}
        obs_seqs, act_seqs = batch
        steps = trainer.finetune(obs_seqs, act_seqs, merge=True)
        if not steps:  # no full window yet (updater=full), or a frozen model: no update
            return {}
        last = steps[-1]
        terms = last if isinstance(last, dict) else {"loss": last}  # AdaJEPATrainer's: the loss
        row = {f"train/{k}": v for k, v in terms.items()}
        row.update(
            {
                "train/grad_norm/predictor": _grad_norm(wm.predictor.parameters()),
                "train/grad_norm/encoder": _grad_norm(wm.encoder.parameters()),
                "train/weight_drift": trainer.drift(),
            }
        )
        if hasattr(policy, "update"):  # its models train in the same update
            row.update(policy.update(trainer, obs_seqs, act_seqs))
        return row

    def save_rows(n):
        """Save the first n rows to their trajectory file and forget them."""
        path = save_trajectory(run_dir, rows[:n])
        log.info(f"Saved {path} ({n} steps)")
        del rows[:n]

    step, env_step = 0, 0
    evaluate(step)
    for target_idx, (stage, pair_idx, pair, n_chunks) in enumerate(targets):
        t_target = time.perf_counter()
        goal = np.asarray(pair["goal"], dtype=np.float32)
        goal_env.update_env(worlds[stage])
        obs_g, _ = goal_env.prepare(cfg.seed, to_prepare(goal, goal_env.sim_hz))  # its frame
        obs_g = {k: v[None, None] for k, v in obs_g.items()}
        changed = target_idx > 0 and stage != targets[target_idx - 1][0]
        if changed:  # a curriculum change lands at this target's start
            log.info(f"stage {stage} from step {step + 1}: {cfg.environment.curriculum[stage - 1]}")
        if per_task or target_idx == 0:  # a never-reset world starts once, at the first target
            env.update_env(worlds[stage])  # built at prepare
            start = np.asarray(pair["start"], dtype=np.float32)
            obs, state = env.prepare(cfg.seed, start)
            buffer.clear()  # emptied per target, as per sample in AdaJEPA
        else:
            if changed:  # the object changes in place
                change = cfg.environment.curriculum[stage - 1]
                shift, agent = _change(env, change, worlds[stage]["objects"][change.object])
                obs, state = _observe(env)
                buffer.clear()  # the frames jump: contiguity breaks
                log.info(f"{change.change} of object {change.object} at env step {env_step}: "
                         f"shift {shift}, agent moved to {agent}")
            start = state  # the last target's end
        jumped = per_task or target_idx == 0 or changed  # the frames jump; the buffer emptied
        policy.set_task({"obs_g": obs_g, "jumped": jumped})
        for chunk in range(n_chunks):
            frames, states, env_actions, infos, shifts, jumped = [obs], [state], [], [], [], False
            for _ in range(frameskip):
                env_action = policy.act(env, obs)
                if not per_task:
                    env_action = clip_to_arena(env, env_action)
                obs, _, _, info = env.step(env_action)
                state = info["state"]
                env_step += 1
                shifts.append([] if per_task else put_back(env))
                for i, shift in shifts[-1]:
                    log.info(f"intervention at env step {env_step}: object {i} moved {shift}")
                if shifts[-1]:
                    obs, state = _observe(env)
                    jumped = True
                frames.append(obs)
                states.append(state)
                env_actions.append(env_action)
                infos.append(info)
            chunk_obs = aggregate_dct(frames)
            latents = latent_columns(_encode(wm, preprocessor, chunk_obs, device))  # pre-update
            first_true = None  # the executed plan step's real score, before observe and the update
            if real:
                first_true = policy.real_first(obs)  # None where CEM did not plan
                if first_true is not None and jumped:  # the frame is the put-back's
                    first_true = math.nan
            if jumped:  # the frames jump inside this chunk: it and the buffer are dropped
                buffer.clear()
            else:
                buffer.add(
                    *model_segment(preprocessor, chunk_obs, np.stack(env_actions), frameskip)
                )
            stats = {}
            if hasattr(policy, "observe"):  # takes the chunk just executed; may return stats
                stats = policy.observe(*buffer.chunks()) or {}
            estimate = stats.pop(LOG_Z_LOSS, None)  # prederror's, of the last row's transition

            step += 1
            logged = {"step": step, **stats}
            if step % cfg.update_every == 0:
                logged.update(adapt_once())
            if len(logged) > 1:
                wandb.log(logged)
            evaluate(step)

            calls = recorder.pop() if recorder is not None else []
            assert len(calls) <= 1 and all(c["step"] == step for c in calls), calls
            row = {
                "episode": target_idx,
                "step": step,
                "stage": stage,
                "goal": goal,
                "start": start,
                "seed": cfg.seed,
                "pair": pair_idx,
                "states": np.stack(states),
                "actions": np.stack(env_actions),
                "reached": bool(env.eval_state(goal, state)["success"]),
                "planned": any(c["planned"] for c in calls),
                "mapped": probe(step),
                **latents,
                **{k: v for c in calls for k, v in c.items() if k.startswith("cem_")},
            }
            if first_true is not None:
                row["cem_score_first_true"] = np.float32(first_true)
            if "cem_pos" in row:  # the recorded call's objective
                row["cem_objective"] = f"policy/{cfg.policy.name}"
            if "contacts" in info:  # PushTEnv's; other envs lack them
                kicks = np.stack([i["kicks"] for i in infos]).astype(np.float32)
                put_backs = np.zeros_like(kicks)  # per env step, the shift of each object moved
                for e, moved in enumerate(shifts):
                    for i, shift in moved:
                        put_backs[e, i] += shift
                row.update(contacts=np.stack([i["contacts"] for i in infos]), kicks=kicks,
                           put_backs=put_backs)
            if estimate is not None:  # it lands on the last row; this row's comes next step
                row[LOG_Z_LOSS] = np.float32(np.nan)
                if rows:
                    rows[-1][LOG_Z_LOSS] = np.float32(estimate)
            rows.append(row)
            if len(rows) > TRAJECTORY_STEPS_PER_FILE:  # keep the newest for its estimate
                save_rows(TRAJECTORY_STEPS_PER_FILE)
        shapes = ", ".join(o["shape"] for o in worlds[stage]["objects"])
        log.info(f"target {target_idx + 1}/{len(targets)} {shapes} step={step} "
                 f"({time.perf_counter() - t_target:.1f}s)")
    if rows:  # the last file
        save_rows(len(rows))
    if copies is not None:
        copies.close()
    (run_dir / "done").touch()  # mark the end before finishing: evals finish the run from here
    wandb.finish()


if __name__ == "__main__":
    main()
