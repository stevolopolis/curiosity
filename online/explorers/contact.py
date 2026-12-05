"""ContactPolicy: scripted contact play, the warm-up of the explorers and the environments'
collector."""

import numpy as np
from shapely.geometry import LineString, Point

from env.pusht.pusht_env import pymunk_to_shapely
from online.environment import ARENA, WALLS, _block_vertices

MAX_PHASE_STEPS = 30  # give up an approach or a push after this many env steps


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


def _approach(env, agent, start, speed):
    """The agent's PD-target displacement (px) toward start, at most speed px, orbiting the
    block where the straight line would touch it. Of several in the way (the pushed one or
    another), the nearest, with every block the agent cannot pass between: footprints closer
    than its diameter."""
    agent_r = _agent_radius(env)
    footprints = [pymunk_to_shapely(b, b.shapes).buffer(agent_r) for b in env.blocks]
    line = LineString([agent, start])
    in_way = [i for i, f in enumerate(footprints) if line.intersects(f)]
    target = start
    if in_way:  # orbit the nearest block in the way, with its neighbours, toward the start
        nearest = min(in_way, key=lambda i: footprints[i].distance(Point(agent)))
        group = [env.blocks[i] for i in _touching(footprints, nearest)]
        c = np.mean([_block_centre(b) for b in group], axis=0)
        verts = np.concatenate([_block_vertices(b) for b in group])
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


def _agent_radius(env):
    return next(iter(env.agent.shapes)).radius
