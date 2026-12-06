"""Data-collection policies for the online phase (online/explorers/): how each env step's action
is chosen. This module holds their base, _ChunkPolicy, and the arena's action side.

A policy gets each target as its task (set_task: the goal frame obs_g) and returns one env
action (env units, float32) per env step (act). online_train.py instantiates the class in
conf/online/policy/ with the runtime objects as keyword arguments (wm, preprocessor, frameskip,
action_dim, seed, arena_clip, max_action); each policy takes the ones it needs and drops the rest
through **kwargs.

In a world that never resets, the online loop also keeps the agent and the objects in the arena:
clip_to_arena clips any policy's action, and online/environment.py's put_back moves each escaped
object back.
There (arena_clip), a planning policy plans only actions the env executes: arena_projection
maps each sampled plan to the one the clip turns it into, so the clip leaves its actions alone.
With max_action (px), a planning policy's plans are capped first: cap_projection scales each
env action whose PD-target displacement is longer than max_action onto that circle.
"""

import numpy as np
import torch
from einops import rearrange

from online.environment import ARENA

ARENA_MARGIN = 1e-3  # px a projected target keeps inside ARENA, so float32 round-off stays in


class _ChunkPolicy:
    """Executes one model step (frameskip env actions) per chunk and returns its env actions in
    turn. At each chunk start it builds self._project, the chunk start's projection to the
    actions the env executes (with max_action, cap_projection; with arena_clip,
    arena_projection; with both, the cap first), runs _start_chunk(obs), what the policy learns
    there, then takes its plan's next model step, planning anew when none is left. Subclasses
    implement _plan(obs) -> (1, T, frameskip * action dim), normalized, the model steps to
    execute: one, or with execute_full_plan a CEM plan's all (_executed). A CEM policy records
    its score map at every chunk start (_score_map): in _plan, or alone at a chunk without a
    plan. The projection takes a whole plan along the agent's path from where it stands, which
    no contact changes (the agent is kinematic), so the loop's clip leaves a plan's later steps
    alone too, up to float32 round-off past ARENA_MARGIN. A jump (set_task) or a put-back
    (observe) drops the steps left: the next chunk plans anew."""

    def __init__(
        self, preprocessor, frameskip, arena_clip=False, max_action=None, execute_full_plan=False
    ):
        self.preprocessor = preprocessor
        self.frameskip = frameskip
        self.arena_clip = arena_clip
        self.max_action = max_action
        self.execute_full_plan = execute_full_plan
        self._queue = []  # the chunk's env actions left
        self._steps = []  # the plan's model steps left, each (1, 1, frameskip * action dim)
        self._project = None

    def set_task(self, task):
        self._queue = []
        if task.get("jumped", True):  # the env restarts or the world changes: the plan is stale
            self._steps = []

    def observe(self, obs_buffer, act_buffer):
        """After each chunk: an empty buffer means that the loop put an object back in the
        chunk just executed, so its frames jump: drop the plan's steps left."""
        if not obs_buffer:
            self._steps = []

    def act(self, env, obs):
        if not self._queue:
            step = self._next_step(env, obs)
            planned = rearrange(step, "b t (f d) -> (b t f) d", f=self.frameskip)
            self._queue = list(self.preprocessor.denormalize_actions(planned).numpy())
        return self._queue.pop(0).astype(np.float32)  # one dtype: saved actions replay

    def _next_step(self, env, obs):
        """At a chunk start: the projection, _start_chunk, then the plan's next model step, (1, 1,
        frameskip * action dim), from a new plan if none is left, else after the chunk start's
        score map."""
        self._project = self._projection(env)
        self._start_chunk(obs)
        if self._steps:
            self._score_map(obs)  # no CEM call here: its map alone
        else:
            self._steps = list(self._plan(obs).split(1, dim=1))
        return self._steps.pop(0)

    def _start_chunk(self, obs):
        """What the policy learns at each chunk start, from its frame obs: nothing here."""

    def _score_map(self, obs):
        """For an exploration CEM policy (cem): record the score map from the chunk start's frame
        obs toward itself (CEMPlanner.record_score_map), the objective's state set as _plan sets
        it. Returns obs as CEM takes it, (1, 1, ...) per key."""
        obs_0 = {k: v[None, None] for k, v in obs.items()}
        self.cem.record_score_map(obs_0, obs_0, self._project)  # record the chunk start's map
        return obs_0

    def _executed(self, actions):
        """For a CEM policy (reuse_actions, _memo): the model steps of CEM's plan actions (1, H,
        frameskip * action dim) to execute, on the CPU, the first or, with execute_full_plan, all
        H. With reuse_actions the rest warm-starts the next plan (_memo); after a whole plan
        nothing is left, so the next starts from CEM's prior (mu 0, sigma var_scale)."""
        n = actions.shape[1] if self.execute_full_plan else 1
        self._memo = actions.detach()[:, n:] if self.reuse_actions else None
        return actions.detach()[:, :n].cpu()

    def _projection(self, env):
        """The cap, then the arena clip, each if set; None for neither. The clip keeps a capped
        action within the cap while the agent stands inside ARENA; from outside, its pull back
        toward ARENA can lengthen it."""
        cap = arena = None
        if self.max_action is not None:
            cap = cap_projection(env, self.preprocessor, self.frameskip, self.max_action)
        if self.arena_clip:
            arena = arena_projection(env, self.preprocessor, self.frameskip)
        if cap is None or arena is None:
            return cap or arena
        return lambda action: arena(cap(action))


def clip_to_arena(env, env_action):
    """The env action with its PD target (agent position + action x action_scale) clipped into
    ARENA, so the kinematic agent, which passes through the walls, stays inside them."""
    agent = np.array(env.agent.position)
    target = agent + env_action * env.action_scale
    inside = np.clip(target, *ARENA)
    if np.array_equal(inside, target):
        return env_action
    return ((inside - agent) / env.action_scale).astype(np.float32)


def arena_projection(env, preprocessor, frameskip):
    """The map from normalized model actions (..., T, frameskip * 2) to the ones the env executes
    from its agent's current state, the loop clipping each into ARENA (_agent_path). An env
    step whose target stays inside keeps its action."""
    mean, std = (torch.as_tensor(x, dtype=torch.float64) for x in
                 (preprocessor.action_mean, preprocessor.action_std))

    def project(action):
        a = rearrange(action, "... t (f d) -> ... (t f) d", f=frameskip)
        m, s = mean.to(a.device), std.to(a.device)
        env_a = a.double() * s + m  # denormalized, in float64
        executed, _ = _agent_path(env, env_a)
        out = torch.where(executed == env_a, a, ((executed - m) / s).to(a.dtype))
        return rearrange(out, "... (t f) d -> ... t (f d)", f=frameskip)

    return project


def cap_projection(env, preprocessor, frameskip, max_action):
    """The map from normalized model actions (..., T, frameskip * 2) to the same with each env
    action's PD-target displacement (action x action_scale) capped at max_action px: a longer one
    is scaled onto that circle, keeping its direction; a shorter one keeps its action."""
    mean, std = (torch.as_tensor(x, dtype=torch.float64) for x in
                 (preprocessor.action_mean, preprocessor.action_std))

    def project(action):
        a = rearrange(action, "... t (f d) -> ... (t f) d", f=frameskip)
        m, s = mean.to(a.device), std.to(a.device)
        env_a = a.double() * s + m  # denormalized, in float64
        px = env_a.norm(dim=-1, keepdim=True) * env.action_scale
        capped = env_a * (max_action / px).clamp(max=1.0)
        out = torch.where(px > max_action, ((capped - m) / s).to(a.dtype), a)
        return rearrange(out, "... (t f) d -> ... t (f d)", f=frameskip)

    return project


def _agent_path(env, env_actions, start=None, clip=True):
    """The env actions (..., n, 2) after the arena clip, and the agent's position after each,
    from its current position and velocity, or from start's (position, velocity), each
    broadcastable to (..., 2). The agent is kinematic, so its path does not depend on the block:
    per env step its PD target is clipped into ARENA less ARENA_MARGIN (not with clip false, as
    the eval's MPC runs), then PushTEnv.step's sim_hz // control_hz PD substeps run. They are
    linear in (position - target, velocity): one 2x2 matrix power per env step."""
    kw = {"dtype": torch.float64, "device": env_actions.device}
    if start is None:  # the agent as it stands
        start = tuple(env.agent.position), tuple(env.agent.velocity)
    p = torch.as_tensor(start[0], **kw).expand_as(env_actions[..., 0, :])
    v = torch.as_tensor(start[1], **kw).expand_as(p)
    dt, k_p, k_v = 1.0 / env.sim_hz, env.k_p, env.k_v
    m = torch.tensor([[1 - k_p * dt**2, dt - k_v * dt**2], [-k_p * dt, 1 - k_v * dt]], **kw)
    m = torch.linalg.matrix_power(m, env.sim_hz // env.control_hz)
    lo, hi = ARENA[0] + ARENA_MARGIN, ARENA[1] - ARENA_MARGIN
    executed, path = [], []
    for a in env_actions.unbind(-2):
        target = p + a * env.action_scale
        inside = target.clamp(lo, hi) if clip else target
        executed.append(torch.where(inside == target, a, (inside - p) / env.action_scale))
        x = m @ torch.stack([p - inside, v], dim=-2)  # rows (position - target, velocity)
        p, v = inside + x[..., 0, :], x[..., 1, :]
        path.append(p)
    return torch.stack(executed, -2), torch.stack(path, -2)
