"""The online stream's targets, and the segments replayed in the env."""

import os
import pickle
import random

import numpy as np
import torch
from einops import rearrange


def stream_targets(data_root, blocks, goals, heldout, seed):
    """Draw each block's targets, as (index in its shape's segment list, segment), from the union
    of its shapes' pools: blocks in order, from one RNG. Also returns the pool size per shape."""
    shapes = dict.fromkeys(s for block in blocks for s in block.shapes)
    pools = {shape: pool(data_root, shape, goals, heldout) for shape in shapes}
    rng = random.Random(seed)
    targets = []
    for block in blocks:
        targets += rng.sample([x for s in block.shapes for x in pools[s]], block.n_targets)
    return targets, {shape: len(pool) for shape, pool in pools.items()}


def replay(env, segment, seed):
    """Replay a segment's actions in the env from its start state, as plan.py's
    prepare_targets_from_segments does: the start state, the env actions, frames and states."""
    init_state = _pad_state(segment["states"][0])
    env_actions = np.asarray(segment["actions"], dtype=np.float32) / env.action_scale  # px -> env
    env.update_env({"shape": segment["shape"]})
    obses, states = env.rollout(seed, init_state, env_actions)
    return init_state, env_actions, obses, states


def model_segment(preprocessor, obses, env_actions, frameskip):
    """Env frames and actions -> a model-stride segment: T+1 frames, T actions of dim
    frameskip * 2, normalized like planner actions."""
    obs = preprocessor.transform_obs({k: v[None, ::frameskip] for k, v in obses.items()})
    act = preprocessor.normalize_actions(torch.as_tensor(env_actions, dtype=torch.float32))
    return obs, rearrange(act, "(t f) d -> 1 t (f d)", f=frameskip)


def probe_segments(env, preprocessor, frameskip, data_root, shapes, n, seed):
    """Per shape, draw n segments and replay them: their model-stride (obs, act) lists."""
    probes = {}
    for shape in shapes:
        obs_seqs, act_seqs = [], []
        for segment in random.Random(seed).sample(_segments(data_root, shape), n):
            _, env_actions, obses, _ = replay(env, segment, seed)
            obs, act = model_segment(preprocessor, obses, env_actions, frameskip)
            obs_seqs.append(obs)
            act_seqs.append(act)
        probes[shape] = (obs_seqs, act_seqs)
    return probes


def pool(data_root, shape, goals, heldout):
    """The shape's segments, as (index in its segment list, segment), from episodes that neither
    the eval goals nor the held-out segments come from."""
    segments = _segments(data_root, shape)
    held_out = random.Random(goals.seed).sample(segments, goals.n_goals)
    held_out += random.Random(heldout.seed).sample(segments, heldout.n_segments)
    episodes = {s["ep_idx"] for s in held_out}
    return [(i, s) for i, s in enumerate(segments) if s["ep_idx"] not in episodes]


def _pad_state(state):
    """Pad a 5-dim segment state with zero velocities, as plan.py does."""
    init_state = np.zeros(7, dtype=np.float32)
    init_state[: len(state)] = state
    return init_state


def _segments(data_root, shape):
    with open(os.path.join(data_root, f"val_{shape}", "plan_targets.pkl"), "rb") as f:
        return pickle.load(f)["segments"]
