"""Copies of the stream's env that run plans from where it stands, in worker processes, off the
stream: the true score map's real paths (online/trajectory.py's cem_score_map_true).

Each worker holds an env of the stream env's settings (gym.make of the model's env). For a plan,
it becomes a copy of the stream env as it stands (PushTEnv._snapshot, _restore: the world, the
goal pose, each body's pose and velocities, the kick RNG's state; not pymunk's contact cache,
which pymunk's own Space.copy drops too: in an ongoing push a copy drifts from the stream env by
up to ~0.1 px over 25 env steps), runs the plan's env actions through the env's physics
(PushTEnv._simulate; in a never-reset world each clipped into the arena first, as the loop clips
it), and renders the frame and reads the proprio at each model step's end, as env.step returns
them. The stream env is only read; the copies draw from no RNG of the stream's (the kicks from
the copied kick RNG's state, the copy dropped after).
The frames go through a shared-memory block, a model step's frame per plan; the proprio comes
back with each batch of plans. Plans run in batches of BATCH, spread over the workers, and come
back in order as each finishes, so the caller encodes a batch while the workers render the next.
"""

import multiprocessing as mp
import os
from multiprocessing import shared_memory

import gym
import numpy as np

from online.explorers.base import clip_to_arena

BATCH = 25  # plans per worker task
TIMEOUT = 600  # s a batch may take: a worker that died lost its task, so fail, not wait

_env, _blocks = None, {}  # a worker's env; the shared blocks it attached, by name


class EnvCopies:
    """Worker processes (spawned, so the stream's CUDA and threads stay out), each with an env
    built as gym.make(*env_spec[:1], *env_spec[1], **env_spec[2]) builds the stream's. workers:
    the processes, at least 1 (default: the job's CPUs but one). Started at the first run."""

    def __init__(self, env_spec, workers=None):
        self.env_spec = env_spec
        self.workers = workers or max(len(os.sched_getaffinity(0)) - 1, 1)
        self._pool, self._block = None, None

    def run(self, env, env_actions, frameskip, clip):
        """Run each plan's env actions (plans, T * frameskip, 2) float32 from env as it stands,
        in a copy of it; yield, per batch of BATCH plans in order, its slice of the plans, their
        frames at each model step's end, (batch, T, h, w, 3) uint8, and their proprio there,
        (batch, T, proprio dim) float32, as env.step returns them. The frames are a view of the
        shared block, valid until the next run; clip: clip each action into the arena first. A
        batch not back within TIMEOUT s raises multiprocessing.TimeoutError."""
        plans, steps = env_actions.shape[:2]
        shape = (plans, steps // frameskip, env.render_size, env.render_size, 3)
        frames = self._frames(shape)
        snapshot = env._snapshot()
        tasks = [(snapshot, env_actions[i : i + BATCH], frameskip, clip, self._block.name,
                  shape, i) for i in range(0, plans, BATCH)]
        results = self._start().imap(_run, tasks)
        for i in range(0, plans, BATCH):
            proprio = results.next(timeout=TIMEOUT)  # multiprocessing.TimeoutError past it
            batch = slice(i, i + len(proprio))
            yield batch, frames[batch], proprio

    def close(self):
        """Stop the workers and free the shared block."""
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
        if self._block is not None:
            self._block.close()
            self._block.unlink()
        self._pool, self._block = None, None

    def _start(self):
        """The pool, started at the first call."""
        if self._pool is None:
            self._pool = mp.get_context("spawn").Pool(
                self.workers, initializer=_init, initargs=(self.env_spec,)
            )
        return self._pool

    def _frames(self, shape):
        """The shared block as an array of shape, the block made anew if it is too small."""
        size = int(np.prod(shape))
        if self._block is None or self._block.size < size:
            if self._block is not None:
                self._block.close()
                self._block.unlink()
            self._block = shared_memory.SharedMemory(create=True, size=size)
        return np.ndarray(shape, np.uint8, buffer=self._block.buf)


def _init(env_spec):
    """A worker's env, as the stream's is built (online.environment's import registers it)."""
    global _env
    name, args, kwargs = env_spec
    _env = gym.make(name, *args, **kwargs).unwrapped


def _run(task):
    """Run a batch of plans from the snapshot, each in a copy: write its frames into the shared
    block at its plans' rows; return their proprio, (batch, T, proprio dim) float32."""
    snapshot, env_actions, frameskip, clip, name, shape, first = task
    if name not in _blocks:  # the caller made a new block: drop the old
        for block in _blocks.values():
            block.close()
        _blocks.clear()
        _blocks[name] = shared_memory.SharedMemory(name=name)
    frames = np.ndarray(shape, np.uint8, buffer=_blocks[name].buf)
    proprio = []
    for j, actions in enumerate(env_actions):
        _env._restore(snapshot)
        proprio.append([])
        for e, action in enumerate(actions):
            _env._simulate(clip_to_arena(_env, action) if clip else action)
            if (e + 1) % frameskip == 0:  # a model step's end: its frame and proprio
                frames[first + j, e // frameskip] = _env._render_frame("rgb_array")
                state = _env._get_obs()  # as online_train.py's _observe reads it
                agent = np.concatenate((state[:2], state[-2:])) if _env.with_velocity else state[:2]
                proprio[-1].append(agent)
    return np.asarray(proprio, np.float32)
