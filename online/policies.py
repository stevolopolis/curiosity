"""Data-collection policies for the online phase: how each env step's action is chosen.

A policy gets each target as its task (set_task: the goal frame obs_g) and returns one env
action (env units, float32) per env step (act). online_train.py instantiates the class in
conf/online/policy/ with the runtime objects as keyword arguments (wm, preprocessor, frameskip,
action_dim, seed, arena_clip, max_action); each policy takes the ones it needs and drops the rest
through **kwargs.

In a world that never resets, the online loop also keeps the agent and the objects in the arena:
clip_to_arena clips any policy's action, and put_back moves each escaped object back
(escape_shift).
There (arena_clip), a planning policy plans only actions the env executes: arena_projection
maps each sampled plan to the one the clip turns it into, so the clip leaves its actions alone.
With max_action (px), a planning policy's plans and random draws are capped first: cap_projection
scales each env action whose PD-target displacement is longer than max_action onto that circle.
"""

from pathlib import Path

import hydra
import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf
from shapely.geometry import LineString, Point

from env.pusht.pusht_env import pymunk_to_shapely
from plan import DummyWandbRun

WALLS = (7.0, 504.0)  # inner faces of the arena walls, px
WALL_WIDTH = 4.0  # the walls' thickness: segments at 5 and 506 px, of radius 2
ARENA = (25.0, 487.0)  # agent-centre bounds: the walls less the agent's radius (15) and 3 px
ARENA_MARGIN = 1e-3  # px a projected target keeps inside ARENA, so float32 round-off stays in
MAX_PHASE_STEPS = 30  # give up an approach or a push after this many env steps


class _ChunkPolicy:
    """Picks one model step (frameskip env actions) at each chunk start and returns them in
    turn. Subclasses implement _plan(obs) -> (1, 1, frameskip * action dim), normalized. While
    _plan runs, self._project is the chunk start's map to the actions the env executes: with
    max_action, cap_projection; with arena_clip, arena_projection; with both, the cap first."""

    def __init__(self, preprocessor, frameskip, arena_clip=False, max_action=None):
        self.preprocessor = preprocessor
        self.frameskip = frameskip
        self.arena_clip = arena_clip
        self.max_action = max_action
        self._queue = []
        self._project = None

    def set_task(self, task):
        self._queue = []

    def act(self, env, obs):
        if not self._queue:
            self._project = self._projection(env)
            planned = rearrange(self._plan(obs), "b t (f d) -> (b t f) d", f=self.frameskip)
            self._queue = list(self.preprocessor.denormalize_actions(planned).numpy())
        return self._queue.pop(0).astype(np.float32)  # one dtype: saved actions replay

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


def score_sub_planner(plan_cfg, frameskip, cem=None):
    """An exploration policy's CEM settings: plan_cfg's (under conf/) planner.sub_planner, its
    target dropped, with the policy's cem settings over them, and its horizons from env steps
    to model steps; and the planner's reuse_actions. cem's keys (off by default; env steps):
    horizon, every iteration's; horizon_schedule, the iterations' (the last repeats; it starts
    at horizon and never grows); dns_k, DNS search's k (planning/cem.py)."""
    path = Path(__file__).resolve().parents[1] / "conf" / plan_cfg
    plan = OmegaConf.load(path).planner
    sub = OmegaConf.to_container(plan.sub_planner)
    del sub["target"]
    cem = {k: v for k, v in (cem or {}).items() if v is not None}  # null: the sub_planner's
    unknown = set(cem) - {"horizon", "horizon_schedule", "dns_k"}
    if unknown:
        raise ValueError(f"unknown policy.cem settings {sorted(unknown)}")
    sub.update(cem)
    steps = [sub["horizon"], *(sub.get("horizon_schedule") or [])]
    if cem and any(h % frameskip for h in steps):
        raise ValueError(f"policy.cem horizons {steps} must be multiples of frameskip {frameskip}")
    sub["horizon"] //= frameskip  # env steps -> model steps, as GoalPolicy gets it
    if sub.get("horizon_schedule") is not None:
        sub["horizon_schedule"] = [h // frameskip for h in sub["horizon_schedule"]]
    return sub, plan.reuse_actions


class GoalPolicy(_ChunkPolicy):
    """CEM toward the target's goal frame, replanned from the current frame at each chunk start
    and warm-started from the unexecuted tail, as MPCPlanner does. The CEM is the plan config's
    sub_planner, with its horizon in model steps."""

    def __init__(
        self, wm, preprocessor, frameskip, action_dim, plan_cfg, arena_clip=False,
        max_action=None, **kwargs
    ):
        super().__init__(preprocessor, frameskip, arena_clip, max_action)
        path = Path(__file__).resolve().parents[1] / "conf" / plan_cfg
        plan = OmegaConf.to_container(OmegaConf.load(path))
        sub = plan["planner"]["sub_planner"]
        sub["_target_"] = sub.pop("target")
        sub["horizon"] //= frameskip  # env steps -> model steps, as MPCPlanner gets it
        self.cem = hydra.utils.instantiate(
            sub,
            wm=wm,
            action_dim=action_dim,
            objective_fn=hydra.utils.call(plan["objective"]),
            preprocessor=preprocessor,
            evaluator=None,
            wandb_run=DummyWandbRun(),
            log_filename=None,
        )
        self.reuse_actions = plan["planner"]["reuse_actions"]

    def set_task(self, task):
        super().set_task(task)
        self._obs_g = task["obs_g"]
        self._memo = None
        self._chunk = 0

    def _plan(self, obs):
        actions, _ = self.cem.plan(
            obs_0={k: v[None, None] for k, v in obs.items()},
            obs_g=self._obs_g,
            actions=self._memo,
            step=self._chunk,
            project=self._project,
        )
        self._memo = actions.detach()[:, 1:] if self.reuse_actions else None
        self._chunk += 1
        return actions.detach()[:, :1].cpu()


class RandomPolicy(_ChunkPolicy):
    """N(0, 1) model actions in normalized space, one draw per chunk."""

    def __init__(self, preprocessor, frameskip, action_dim, seed, **kwargs):
        _no_cem(kwargs, "random")
        super().__init__(preprocessor, frameskip)
        self.action_dim = action_dim
        self.generator = torch.Generator().manual_seed(seed)

    def _plan(self, obs):
        return torch.randn(1, 1, self.action_dim, generator=self.generator)


class ContactPolicy:
    """Scripted contact play: pick a push, go behind the block, push it, repeat. In a world of
    several objects (env.blocks), each push first picks its block, uniformly; with one, it draws
    nothing for it.

    Closed loop on the env state at every env step. The push geometry is in pixels, the unit of
    the segments' actions. A push keeps the block's end wall_margin px from the walls where it
    can, so the block does not wedge in a corner, where the agent cannot get behind it.

    Targets do not steer it: a new target in a world that did not change keeps the current
    push. Only a jump (task["jumped"]: the env restarts, or a curriculum change lands in
    place) drops it, since its start and direction were drawn for the old world. A task
    without the key, as collect.py's episodes pass, counts as a jump."""

    def __init__(
        self, seed, approach_speed, push_speed, push_len, lateral, wall_margin, **kwargs
    ):
        _no_cem(kwargs, "contact")
        self.rng = np.random.default_rng(seed)
        self.approach_speed = approach_speed
        self.push_speed = push_speed
        self.push_len = push_len
        self.lateral = lateral
        self.wall_margin = wall_margin
        self._push = None

    def set_task(self, task):
        if task.get("jumped", True):  # drop the push only if the world restarted or changed
            self._push = None

    def act(self, env, obs):
        return (self._displacement(env) / env.action_scale).astype(np.float32)  # px -> env

    def _displacement(self, env):
        """The displacement of the agent's PD target, px."""
        agent = np.array(env.agent.position)
        if self._push is None or self._push["steps"] >= MAX_PHASE_STEPS:
            self._push = self._new_push(env)
        push = self._push
        push["steps"] += 1
        start, d = push["start"], push["d"]
        if not push["pushing"]:
            if np.linalg.norm(start - agent) > 5:
                return _approach(env, agent, start, self.approach_speed)
            push["pushing"], push["steps"] = True, 0
        progress = (agent - start) @ d
        if progress > push["length"] or _against_wall(env, push["block"], d):
            self._push = None
            return self._displacement(env)
        target = np.clip(start + (progress + self.push_speed) * d, *ARENA)  # next point on the line
        return _clip_norm(target - agent, self.push_speed)

    def _new_push(self, env):
        """Draw a push: its block, its direction d, its start behind the block and its length.
        The block is one of env.blocks, uniformly, drawn only if there are several. A draw whose
        start lies outside ARENA, or whose block would end within wall_margin of a wall, is
        redrawn, up to 20 draws: the block ends at c + (length - 5) d, contact coming after the
        5 px gap (rotation ignored). Then the draw starting inside ARENA whose block ends
        farthest from the walls is taken, or the last draw if none starts inside. Near a wall,
        the first 10 draws head toward the arena centre."""
        obj = int(self.rng.integers(len(env.blocks))) if len(env.blocks) > 1 else 0
        block = env.blocks[obj]
        c, verts = _block_centre(block), _block_vertices(block)
        to_centre = np.arctan2(env.window_size / 2 - c[1], env.window_size / 2 - c[0])
        near_wall = min(c.min(), env.window_size - c.max()) < self.wall_margin
        agent_r = _agent_radius(env)
        best, best_room = None, -np.inf
        for i in range(20):  # redraw pushes that start outside the arena or end near a wall
            if near_wall and i < 10:
                ang = to_centre + self.rng.uniform(-np.pi / 3, np.pi / 3)
            else:
                ang = self.rng.uniform(-np.pi, np.pi)
            d = np.array([np.cos(ang), np.sin(ang)])
            back = np.max((c - verts) @ d)  # block's extent behind its centre along -d
            offset = self.rng.uniform(-self.lateral, self.lateral) * np.array([-d[1], d[0]])
            start = c + offset - (back + agent_r + 5) * d
            length = self.rng.uniform(*self.push_len) + agent_r + 5  # standoff, then the push
            push = {"block": obj, "start": start, "d": d, "length": length, "pushing": False,
                    "steps": 0}
            if not np.all((start >= ARENA[0]) & (start <= ARENA[1])):
                continue
            end = c + (length - 5) * d  # the block's centre at the push's end
            room = min(end.min(), env.window_size - end.max())
            if room >= self.wall_margin:
                return push
            if room > best_room:
                best, best_room = push, room
        return push if best is None else best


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


def put_back(env):
    """Move each object (env.blocks) that escape_shift finds outside the walls back inside,
    keeping its angle, and by the same shift each object it would land in (deeper than
    WALL_WIDTH), so the moved ones keep their layout and the physics pushes none apart. Returns
    [(object index, shift)], empty if none escaped."""
    shifts = []
    for i, block in enumerate(env.blocks):
        shift = escape_shift(block)
        moving = [] if shift is None else [i]
        while moving:  # move the object, then each one it lands in
            j = moving.pop()
            env.blocks[j].position += tuple(shift)
            env.space.reindex_shapes_for_body(env.blocks[j])  # reindex: frames show the new pose
            shifts.append((j, shift))
            moving += _landed_in(env, j, [k for k, _ in shifts] + moving)
    return shifts


def _landed_in(env, j, moved):
    """The objects not in moved that object j overlaps by more than WALL_WIDTH px."""
    footprints = [pymunk_to_shapely(b, b.shapes) for b in env.blocks]
    inner = footprints[j].buffer(-WALL_WIDTH)
    return [k for k, f in enumerate(footprints) if k not in moved and inner.intersects(f)]


def escape_shift(block):
    """If a vertex of the block (a body) is outside the walls (past an outer face), the smallest
    translation that puts every vertex back inside the inner faces; else None. A resting contact
    sits about 0.1 px inside a wall (pymunk's collision slop), and hard pushes go deeper and
    recover."""
    shift = wall_shift(_block_vertices(block))
    return shift if np.abs(shift).max() > WALL_WIDTH else None


def wall_shift(verts):
    """The smallest translation that puts every vertex (n, 2) inside the walls' inner faces: zero
    when they all are."""
    return np.maximum(WALLS[0] - verts.min(0), 0) + np.minimum(WALLS[1] - verts.max(0), 0)


def _obstacles(env):
    """The blocks' geometry _approach routes around, as they stand now: the agent's radius, each
    block's footprint grown by it, its centre and its outline points."""
    agent_r = _agent_radius(env)
    return {"agent_r": agent_r,
            "footprints": [pymunk_to_shapely(b, b.shapes).buffer(agent_r) for b in env.blocks],
            "centres": [_block_centre(b) for b in env.blocks],
            "vertices": [_block_vertices(b) for b in env.blocks]}


def _approach(env, agent, start, speed, obstacles=None):
    """The agent's PD-target displacement (px) toward start, at most speed px, orbiting the
    block where the straight line would touch it. Of several in the way (the pushed one or
    another), the nearest, with every block the agent cannot pass between: footprints closer
    than its diameter. obstacles: _obstacles(env), taken once by a caller whose blocks stay put
    over many calls; None takes it now."""
    o = obstacles if obstacles is not None else _obstacles(env)
    agent_r, footprints = o["agent_r"], o["footprints"]
    line = LineString([agent, start])
    in_way = [i for i, f in enumerate(footprints) if line.intersects(f)]
    target = start
    if in_way:  # orbit the nearest block in the way, with its neighbours, toward the start
        nearest = min(in_way, key=lambda i: footprints[i].distance(Point(agent)))
        group = _touching(footprints, nearest)
        c = np.mean([o["centres"][i] for i in group], axis=0)
        verts = np.concatenate([o["vertices"][i] for i in group])
        radius = np.max(np.linalg.norm(verts - c, axis=1)) + agent_r + 5
        ang = np.arctan2(agent[1] - c[1], agent[0] - c[0])
        to_start = np.arctan2(start[1] - c[1], start[0] - c[0]) - ang
        to_start = (to_start + np.pi) % (2 * np.pi) - np.pi
        ang += np.sign(to_start) * min(abs(to_start), speed / radius)
        target = c + radius * np.array([np.cos(ang), np.sin(ang)])
    return _clip_norm(np.clip(target, *ARENA) - agent, speed)


def _clip_norm(v, max_norm):
    norm = np.linalg.norm(v)
    return v if norm <= max_norm else v * max_norm / norm


def _against_wall(env, i, d):
    """Block i, or a block it pushes on (touching it, or one that does), reaches a wall it is
    pushed toward; the kinematic agent would push it through."""
    footprints = [pymunk_to_shapely(b, b.shapes).buffer(0.5) for b in env.blocks]  # 1 px: touch
    verts = np.concatenate([_block_vertices(env.blocks[j]) for j in _touching(footprints, i)])
    near_low, near_high = verts < WALLS[0] + 5, verts > WALLS[1] - 5
    return bool(np.any(near_low & (d < 0)) or np.any(near_high & (d > 0)))


def _touching(footprints, i):
    """The indices of the footprints connected to footprint i through overlaps, i first."""
    group = [i]
    for j in group:  # a breadth-first walk: the loop reaches what it appends
        group += [k for k, f in enumerate(footprints)
                  if k not in group and f.intersects(footprints[j])]
    return group


def _block_centre(block):
    return np.array(block.local_to_world(block.center_of_gravity))


def _block_vertices(block):
    """The block's outline points, px: a polygon's vertices, as pymunk holds them; a circle's,
    its footprint's 64."""
    geom = pymunk_to_shapely(block, block.shapes)
    return np.array([xy for g in geom.geoms for xy in g.exterior.coords[:-1]])  # open rings


def _agent_radius(env):
    return next(iter(env.agent.shapes)).radius


def _no_cem(kwargs, name):
    """Refuse CEM settings for a policy that plans with no CEM."""
    if any(v is not None for v in (kwargs.get("cem") or {}).values()):
        raise ValueError(f"policy.cem does not apply: {name} plays without CEM")
