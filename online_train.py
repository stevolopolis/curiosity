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
finetune once on its batch. Logged against the loop step, the `step` field of every wandb row:
the model's own loss terms on the buffer's batch, and the env steps with a contact
(explore/contact_steps). At step 0, every eval.every steps and at the last: the loss terms on
each stage's held-out segments and the held-out latents' std and effective rank, to catch
collapse, and a checkpoint in the released format, so plan.py loads the run dir. With eval.every
null, the held-out terms at step 0 alone and no checkpoints. Every video.every env steps,
the frames so far, with the task's goal drawn in, go to video/env_step<k>.mp4 and to wandb
(video/stream). The wandb run is in shared mode, so online_eval.py jobs log each checkpoint's
success into it while it trains; WANDB_MODE=disabled or offline keeps that mode instead.
<run_dir>/done marks the end, just before the wandb run finishes. A policy with an update method
trains its own models after each update that trains the world model, on the same batch
(online/curiosity.py's disagree_ensemble); the row logs what it returns. With record_trajectory
(on by default), each loop step's row goes to trajectory/steps<first>-<last>.npz,
TRAJECTORY_STEPS_PER_FILE steps a file (online/trajectory.py: the states, actions, contacts and
kicks, the goal check and, where CEM planned, its candidates, their scores and the plan).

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

import json
import logging
import os
import shutil
import time
from pathlib import Path

import gym
import hydra
import imageio
import numpy as np
import torch
import wandb
from omegaconf import OmegaConf

from online.environment import clear_change, load, stage_world, to_prepare, validate
from online.evals import buffer_losses, heldout_losses
from online.policies import clip_to_arena, put_back
from online.stream import model_segment, probe_segments, stream_targets
from online.trajectory import CEMRecorder, stack
from online.video import StreamVideo
from plan import ALL_MODEL_KEYS, load_model, segments_dset
from preprocessor import Preprocessor
from utils import aggregate_dct, seed

log = logging.getLogger(__name__)
TRAJECTORY_STEPS_PER_FILE = 500  # record_trajectory: loop steps per file, ~24 MB with CEM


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


def _change(env, change, obj, env_step):
    """Make the curriculum change to its object in place (PushTEnv.grow or reshape; obj: the
    object in the new stage's world), then clear_change's moves: the change's stream record."""
    i, before = change.object, env._get_obs()
    if change.change == "grow":
        env.grow(i, obj["grown"][-1])
        made = {"triangle": obj["grown"][-1]}
    else:
        env.reshape(i, obj["shape"])
        made = {"shape": obj["shape"]}
    shift, agent = clear_change(env, change)
    if shift is not None:
        env.blocks[i].position += tuple(shift)  # back inside the walls, off the other objects
        env.space.reindex_shapes_for_body(env.blocks[i])
    if agent is not None:
        env.agent.position = tuple(agent)  # the agent out of the objects
        env.space.reindex_shapes_for_body(env.agent)
    return {
        "env_step": env_step,
        "change": change.change,
        "object": i,
        **made,
        "shift": None if shift is None else shift.tolist(),
        "agent": None if agent is None else agent.tolist(),
        "before": before.tolist(),
        "after": env._get_obs().tolist(),
    }


def _save_npz(path, arrays):
    """Save the arrays to path in one go: readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _write(f, row):
    f.write(json.dumps(row) + "\n")
    f.flush()


@hydra.main(config_path="conf/online", config_name="train")
def main(cfg: OmegaConf):
    run_dir = Path(os.getcwd())
    log.info(f"Online run dir: {run_dir}")
    files = {  # a rerun into a used run dir fails here
        name: open(run_dir / f"{name}.jsonl", "x") for name in ("updates", "heldout", "stream")
    }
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
    video = StreamVideo(cfg.video.every, cfg.policy.name, cfg.environment.name)

    def where():
        """The loop step in progress and the agent's proprio as the env runs from it, at a CEM
        call: its row's states[0]."""
        return step + 1, obs["proprio"][None]

    recorder, rows = None, []  # record_trajectory: the CEM calls; the rows not yet saved
    if cfg.record_trajectory and hasattr(policy, "cem"):  # a policy without CEM: no cem_*
        recorder = CEMRecorder(env, preprocessor, frameskip, where, clip=not per_task)
        policy.cem.recorder = recorder

    config = OmegaConf.to_container(cfg, resolve=True)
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

    def evaluate(step, target):
        """Held-out losses and a checkpoint at step 0, every eval.every steps and the last; with
        eval.every null, the held-out losses at step 0 alone."""
        every = cfg.eval.every
        if step == 0 or (every is not None and (step % every == 0 or step == cfg.steps)):
            t0 = time.perf_counter()
            means, z_losses, latents = heldout_losses(trainer, probes)
            row = {
                "step": step,
                "target": target,
                "loss": means,
                "latent": latents,
                "segment_z_loss": z_losses,
            }
            _write(files["heldout"], row)
            wandb.log(
                {
                    "step": step,
                    **{
                        f"heldout/{g}/{k}": v
                        for terms in (means, latents)
                        for g, d in terms.items()
                        for k, v in d.items()
                    },
                }
            )
            log.info(
                f"heldout step={step} z_loss "
                + " ".join(f"{g}={d['z_loss']:.5f}" for g, d in means.items())
                + f" ({time.perf_counter() - t0:.1f}s)"
            )
            if every is not None:
                path = run_dir / "checkpoints" / f"model_step{step}.pth"
                _save_checkpoint(wm, path, step)
                log.info(f"Saved {path}")

    def adapt_once():
        """One update on the buffer's batch: its row's train/* fields; none without a batch."""
        batch = buffer.batch()
        if batch is None:  # empty after an intervention: no update
            return {}
        obs_seqs, act_seqs = batch
        row = {f"train/{k}": v for k, v in buffer_losses(trainer, obs_seqs, act_seqs).items()}
        step_losses = trainer.finetune(obs_seqs, act_seqs, merge=True)
        if trainer.steps > 0 and not step_losses:  # no full window yet (updater=full): no update
            return row
        row.update(
            {
                "train/adajepa_loss": step_losses[-1] if step_losses else 0.0,
                "train/grad_norm/predictor": _grad_norm(wm.predictor.parameters()),
                "train/grad_norm/encoder": _grad_norm(wm.encoder.parameters()),
                "train/weight_drift": trainer.drift(),
            }
        )
        if step_losses and hasattr(policy, "update"):  # its models train in the same update
            row.update(policy.update(trainer, obs_seqs, act_seqs))
        return row

    def save_trajectory():
        """Save the rows so far, named by their first and last loop steps, and forget them."""
        path = run_dir / "trajectory" / f"steps{rows[0]['step']}-{rows[-1]['step']}.npz"
        _save_npz(path, stack(rows))
        log.info(f"Saved {path} ({len(rows)} steps)")
        rows.clear()

    def save_video(clip, step):
        t0 = time.perf_counter()
        path = run_dir / "video" / f"env_step{video.env_step}.mp4"
        path.parent.mkdir(exist_ok=True)
        fps = env.metadata["video.frames_per_second"]  # the env's control rate: real time
        imageio.mimwrite(path, clip, fps=fps, codec="libx264", quality=8, macro_block_size=2)
        wandb.log({"step": step, "video/stream": wandb.Video(str(path), format="mp4")})
        log.info(f"Saved {path} ({time.perf_counter() - t0:.1f}s)")

    step, updates, env_step, n_interventions, n_contact_steps, loss = 0, 0, 0, 0, 0, None
    evaluate(step, 0)
    for target_idx, (stage, pair_idx, pair, n_chunks) in enumerate(targets):
        t_target, first_step = time.perf_counter(), step + 1
        goal = np.asarray(pair["goal"], dtype=np.float32)
        goal_env.update_env(worlds[stage])
        obs_g, _ = goal_env.prepare(cfg.seed, to_prepare(goal, goal_env.sim_hz))  # its frame
        obs_g = {k: v[None, None] for k, v in obs_g.items()}
        changed, record = target_idx > 0 and stage != targets[target_idx - 1][0], None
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
                record = _change(env, change, worlds[stage]["objects"][change.object], env_step)
                n_interventions += record["shift"] is not None or record["agent"] is not None
                obs, state = _observe(env)
                buffer.clear()  # the frames jump: contiguity breaks
                log.info(f"{change.change} of object {change.object} at env step {env_step}: "
                         f"shift {record['shift']}, agent moved to {record['agent']}")
            start = state  # the last target's end
        jumped = per_task or target_idx == 0 or changed  # the frames jump; the buffer emptied
        policy.set_task({"obs_g": obs_g, "jumped": jumped})
        video.set_task(target_idx, len(targets), goal, worlds[stage])
        states, executed, chunk_losses, interventions = [state], [], [], []  # the stream record
        contacts, agent_contacts, block_contacts, touched, kicks = [], [], [], [], []
        for chunk in range(n_chunks):
            frames, env_actions, infos, jumped = [obs], [], [], False
            for _ in range(frameskip):
                env_action = policy.act(env, obs)
                if not per_task:
                    env_action = clip_to_arena(env, env_action)
                obs, _, _, info = env.step(env_action)
                state = info["state"]
                infos.append(info)
                contacts.append(info.get("n_contacts"))  # PushTEnv's; other envs lack it
                agent_contacts.append(info.get("agent_contacts"))
                block_contacts.append(info.get("block_contacts"))
                parts = info.get("touched")  # PushTEnv's: per block part, touched this step
                touched.append(None if parts is None else np.flatnonzero(parts).tolist())
                env_step += 1
                kicks += [{"env_step": env_step, "object": i, "direction": d, "speed": v}
                          for i, (d, v) in enumerate(np.asarray(info.get("kicks", [])).tolist())
                          if v > 0]  # PushTEnv's; other envs lack it
                shifts = [] if per_task else put_back(env)
                if shifts:
                    before, (obs, state) = state, _observe(env)
                    for i, shift in shifts:
                        interventions.append(
                            {
                                "env_step": env_step,
                                "object": i,
                                "shift": shift.tolist(),
                                "before": before.tolist(),
                                "after": state.tolist(),
                            }
                        )
                        log.info(f"intervention at env step {env_step}: object {i} moved {shift}")
                    n_interventions += len(shifts)
                    jumped = True
                frames.append(obs)
                env_actions.append(env_action)
                states.append(state)
                clip = video.add(obs["visual"], updates, loss)
                if clip:
                    save_video(clip, step)
            if jumped:  # the frames jump inside this chunk: it and the buffer are dropped
                buffer.clear()
            else:
                buffer.add(
                    *model_segment(
                        preprocessor, aggregate_dct(frames), np.stack(env_actions), frameskip
                    )
                )
            stats = {}
            if hasattr(policy, "observe"):  # takes the chunk just executed; may return stats
                stats = policy.observe(*buffer.chunks()) or {}

            step += 1
            chunk_contacts = sum((n or 0) > 0 for n in contacts[-frameskip:])
            n_contact_steps += chunk_contacts
            row = {"step": step, "stage": stage, "target": target_idx, "chunk": chunk, **stats}
            if step % cfg.update_every == 0:
                row.update(adapt_once())
                updates += trainer.steps > 0 and "train/adajepa_loss" in row  # none if frozen
            row["updates"] = updates
            row["explore/contact_steps"] = chunk_contacts  # env steps with a contact
            row["explore/contact_steps_total"] = n_contact_steps
            if not per_task:
                row["stream/interventions"] = n_interventions  # cumulative
            _write(files["updates"], row)
            wandb.log(row)
            executed += env_actions
            chunk_losses.append(row.get("train/adajepa_loss"))  # None without an update
            if step % cfg.update_every == 0:  # a skipped step keeps the video's last loss
                loss = chunk_losses[-1]
            evaluate(step, target_idx)
            if cfg.record_trajectory:  # the step's row, with its CEM call's fields if it planned
                calls = recorder.pop() if recorder is not None else []
                assert len(calls) <= 1 and all(c["step"] == step for c in calls), calls
                traj_row = {
                    "episode": target_idx,
                    "step": step,
                    "stage": stage,
                    "goal": goal,
                    "start": start,
                    "seed": cfg.seed,
                    "states": np.stack(states[-frameskip - 1 :]),
                    "actions": np.stack(env_actions),
                    "reached": bool(env.eval_state(goal, states[-1])["success"]),
                    "planned": bool(calls),
                    **{k: v for c in calls for k, v in c.items() if k.startswith("cem_")},
                }
                if "agent_contacts" in infos[0]:  # PushTEnv's; other envs lack them
                    traj_row.update(
                        contacts=np.asarray([i["agent_contacts"] for i in infos], np.int32),
                        kicks=np.asarray([i["kicks"] for i in infos], np.float32),
                    )
                rows.append(traj_row)
                if len(rows) == TRAJECTORY_STEPS_PER_FILE:
                    save_trajectory()
        stream_row = {  # replaying the float32 actions from init_state re-renders the frames
            "target": target_idx,
            "shape": ", ".join(o["shape"] for o in worlds[stage]["objects"]),  # its label
            "stage": stage,
            "pair": pair_idx,  # its index in the stage's train pairs
            ("init_state" if per_task else "start_state"): start.tolist(),
            "goal_state": goal.tolist(),
            "actions": np.stack(executed).tolist(),
            "states": np.stack(states).tolist(),
            "chunk_starts": list(range(0, len(executed), frameskip)),
            "adajepa_loss": chunk_losses,
            "n_contacts": contacts,  # per env step; None in an env without the count
            "agent_contacts": agent_contacts,  # per env step, the agent's with each object
            "block_contacts": block_contacts,  # per env step, between objects
            "touched": touched,  # per env step, the parts touched, numbered over the objects
            "kicks": kicks,  # each kick's env step, object, direction (rad) and speed (px/s)
            "steps": [first_step, step],
        }
        if not per_task:  # the run replays from the first start_state, each shift re-applied to
            stream_row["interventions"] = interventions  # its object (reindexed) after its env_step
        if record is not None:  # replayed after its env_step: the change, its shift and agent
            stream_row["change"] = record
        _write(files["stream"], stream_row)
        log.info(
            f"target {target_idx + 1}/{len(targets)} {stream_row['shape']} step={step} "
            f"({time.perf_counter() - t_target:.1f}s)"
        )
    clip = video.flush()  # the last, partial segment
    if clip:
        save_video(clip, step)
    if rows:  # the last, partial file
        save_trajectory()
    for f in files.values():
        f.close()
    (run_dir / "done").touch()  # mark the end before finishing: evals finish the run from here
    wandb.finish()


if __name__ == "__main__":
    main()
