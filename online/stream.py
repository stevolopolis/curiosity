"""The online stream's targets, and the held-out segments replayed in the env."""

import random

import numpy as np
import torch
from einops import rearrange

from online.environment import EPISODE_SEED, stage, target_starts


def stream_targets(goals, curriculum, steps, chunks_per_target, seed):
    """The run's targets in order, as (stage, index in its train pairs, pair, its loop steps). A
    target starts every chunks_per_target steps and at each curriculum change (target_starts),
    and is the next train pair of the stage current then, in an order drawn per stage, stages in
    order, from one RNG: a run takes the first of each. A stage whose order runs out draws a new
    one from the same RNG, so a run with no more targets than pairs draws as before."""
    rng = random.Random(seed)
    firsts = [rng.sample(range(len(s["train"])), len(s["train"])) for s in goals["stages"]]
    orders = [_reshuffled(order, rng) for order in firsts]
    starts = target_starts(curriculum, steps, chunks_per_target)
    targets = []
    for first, end in zip(starts, starts[1:] + [steps]):
        s = stage(curriculum, first, steps)
        i = next(orders[s])
        targets.append((s, i, goals["stages"][s]["train"][i], end - first))
    return targets


def _reshuffled(order, rng):
    """The indices of order, then each new order of them that rng draws, for as long as asked."""
    while True:
        yield from order
        order = rng.sample(order, len(order))


def model_segment(preprocessor, obses, env_actions, frameskip):
    """Env frames and actions -> a model-stride segment: T+1 frames, T actions of dim
    frameskip * 2, normalized like planner actions."""
    obs = preprocessor.transform_obs({k: v[None, ::frameskip] for k, v in obses.items()})
    act = preprocessor.normalize_actions(torch.as_tensor(env_actions, dtype=torch.float32))
    return obs, rearrange(act, "(t f) d -> 1 t (f d)", f=frameskip)


def probe_segments(env, preprocessor, frameskip, heldout, worlds):
    """Per stage (stage<k>), its held-out segments replayed from their start states in its world
    (worlds[k], stage_world's; the env keeps the last), with the seed collect.py played them
    with, so their kicks replay as collected: their model-stride (obs, act) lists, and per
    segment its states, (model steps, frameskip + 1, D), and env actions, (model steps,
    frameskip, 2), by model step."""
    probes = {}
    for s, held in enumerate(heldout["stages"]):
        env.update_env(worlds[s])
        obs_seqs, act_seqs, states, actions = [], [], [], []
        for segment in held["segments"]:
            env_actions = np.asarray(segment["actions"], dtype=np.float32)
            start = np.asarray(segment["start"], np.float32)
            obses, seg_states = env.rollout(EPISODE_SEED, start, env_actions)
            obs, act = model_segment(preprocessor, obses, env_actions, frameskip)
            obs_seqs.append(obs)
            act_seqs.append(act)
            steps = range(len(env_actions) // frameskip)
            states.append(np.stack([seg_states[j * frameskip : (j + 1) * frameskip + 1]
                                    for j in steps]))
            actions.append(env_actions.reshape(-1, frameskip, env_actions.shape[-1]))
        probes[f"stage{s}"] = (obs_seqs, act_seqs, states, actions)
    return probes
