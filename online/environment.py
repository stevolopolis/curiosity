"""The environment standard: a world is one yaml, conf/online/environment/<name>.yaml, with its
goal and held-out files beside it, in JSON. Its five parts:
- setup: the world at step 0; objects: one {shape} per block, a shape of PushTEnv.add_shape
  (square, circle, T, ...);
- curriculum: changes to the world, each {at: <fraction of the run's steps>, change: <type>,
  object: <its index in setup.objects>, ...}; grow, the one type, attaches an equilateral
  triangle outward on a boundary edge of the object, the edge drawn by its `seed` (stage_world);
- collector: the heuristic policy (conf/online/policy/<name>.yaml) that collects its goal pairs
  and held-out segments (online/collect.py);
- goals: per stage, (start, goal) state pairs, split train (the stream's targets) and eval
  (online_eval.py's goals); no episode in both; no start that already meets its goal;
- heldout: per stage, segments, a start state and env actions (the held-out losses).
A stage is the world between two curriculum changes. A state is the agent's xy, then x, y and
angle per object, then the agent's velocity, as the env's state; a grown object's pose is its
body frame's, the setup object's own.

validate() checks a world before a run uses it: online_train.py and online_eval.py call it."""

import itertools
import json
import math
import random
from pathlib import Path

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union

from env.pusht.pusht_env import pymunk_to_shapely
from env.pusht.pusht_wrapper import PushTWrapper
from online.policies import ARENA, WALL_WIDTH, WALLS, wall_shift
from online.video import block_polygons

ENV_DIR = Path(__file__).resolve().parents[1] / "conf" / "online" / "environment"
PARTS = ("name", "setup", "curriculum", "collector", "goals", "heldout")
CHANGES = ("grow",)  # the curriculum's change types
MIN_EVAL = 150  # eval pairs per stage: the n that separated arms in the October noise study
MIN_HELDOUT = 100  # held-out segments per stage
CONTACT_PX = 5.0  # px the agent, or an object, may sink into an object: contact under pushes
AGENT_RADIUS = 15  # px, as PushTEnv._setup builds the agent


def load(env_cfg, part):
    """The world's goals or heldout file, read from beside its yaml (or an absolute path)."""
    return json.loads((ENV_DIR / env_cfg[part]).read_text())


def write(path, data):
    """Write a goals or heldout file, {"stages": [{<split>: [<item>, ...]}, ...]}, one pair or
    segment per line."""
    stages = []
    for stage in data["stages"]:
        splits = []
        for split, items in stage.items():
            rows = ",\n".join(f"        {json.dumps(_float32(x))}" for x in items)
            splits.append(f'      "{split}": [\n{rows}\n      ]')
        stages.append("    {\n" + ",\n".join(splits) + "\n    }")
    Path(path).write_text('{\n  "stages": [\n' + ",\n".join(stages) + "\n  ]\n}\n")


def _float32(x):
    """x with each number as the shortest decimal that reads back as the same float32."""
    if isinstance(x, dict):
        return {k: _float32(v) for k, v in x.items()}
    if np.ndim(x):
        return [_float32(v) for v in x]
    return float(str(np.float32(x)))


def to_prepare(states, sim_hz):
    """The states to env.prepare for a frame that shows `states` themselves, as the frame of a
    rollout that reaches them does: prepare steps physics once (1 / sim_hz s), which moves the
    kinematic agent by its velocity (the layout's last two numbers), so it starts that far back."""
    states = np.array(states, dtype=np.float32)
    states[..., :2] -= states[..., -2:] / sim_hz
    return states


def stage(curriculum, step, steps):
    """The stage a loop step falls in: the number of curriculum changes at or before it."""
    return sum(change.at * steps <= step for change in curriculum)


def target_starts(curriculum, steps, chunks_per_target):
    """Each target's first loop step: every chunks_per_target steps, and at each curriculum
    change, so a target lies in one stage."""
    changes = {math.ceil(change.at * steps) for change in curriculum}
    return sorted(set(range(0, steps, chunks_per_target)) | changes)


def stage_world(env_cfg, s):
    """The world of stage s as the env's update_env takes it, {"objects": [{shape, grown}, ...]}:
    the setup's objects, changed by the curriculum's first s changes. A grow adds a triangle
    [a, apex, b], in its object's body frame, px, to the object's grown."""
    objects = [{"shape": o.shape, "grown": []} for o in env_cfg.setup.objects]
    outlines = [_outline(o["shape"]) for o in objects]
    for change in env_cfg.curriculum[:s]:
        i = change.object
        outlines[i], triangle = _grow(outlines[i], change.seed)
        objects[i]["grown"].append(triangle)
    return {"objects": objects}


def _outline(shape):
    """The object's boundary in its body frame, px: counterclockwise from its vertex of least
    (y, x), so the edges' order does not depend on shapely's."""
    body = unary_union([Polygon(p) for p in block_polygons({"shape": shape})])
    ring = orient(body.simplify(0), 1.0).exterior.coords[:-1]
    first = min(range(len(ring)), key=lambda i: ring[i][::-1])
    return np.array(ring[first:] + ring[:first])


def _grow(outline, seed):
    """Attach an equilateral triangle outward on an edge of the boundary, the edge drawn by
    random.Random(seed) among those whose triangle leaves the boundary simple (it overlaps and
    touches the object nowhere else): (the new boundary, the triangle [a, apex, b])."""
    options = []
    for i, (a, b) in enumerate(zip(outline, np.roll(outline, -1, 0))):
        apex = (a + b) / 2 + np.sqrt(3) / 2 * np.array([b[1] - a[1], a[0] - b[0]])  # outward
        grown = np.insert(outline, i + 1, apex, 0)
        if Polygon(grown).is_valid:
            options.append((grown, [a, apex, b]))
    grown, triangle = random.Random(seed).choice(options)
    return grown, np.array(triangle).tolist()


def clear_growth(env, i, triangle):
    """After object i grew by the triangle, the moves that leave a state the standard accepts,
    as the put-back makes them: (shift, agent), each None when not needed. shift: the object's
    translation that brings the triangle's apex inside the walls' inner faces (the rest of the
    triangle is the old object's edge); agent: if the agent then sinks more than CONTACT_PX into
    the object, its nearest position in ARENA 1 px clear of it."""
    block = env.blocks[i]
    apex = np.array(block.local_to_world(triangle[1]))
    shift = wall_shift(apex[None])
    block = unary_union(pymunk_to_shapely(block, block.shapes).geoms)
    block = translate(block, *shift)
    agent = Point(env.agent.position)
    if _depth(block, agent) <= CONTACT_PX:
        return (shift if shift.any() else None), None
    arena = box(ARENA[0], ARENA[0], ARENA[1], ARENA[1])
    free = block.buffer(AGENT_RADIUS + 1).exterior.intersection(arena)
    return (shift if shift.any() else None), np.array(nearest_points(free, agent)[0].coords[0])


def _depth(block, agent):
    """How far (px) the agent's disk, centred at the point `agent`, sinks into the block (a
    shapely polygon): negative when clear of it."""
    gap = block.boundary.distance(agent)
    return AGENT_RADIUS + (gap if block.contains(agent) else -gap)


def validate(env_cfg, steps, chunks_per_target):
    """Check that the world meets the standard for a run of `steps` loop steps, a target every
    chunks_per_target and at each change (target_starts); raise ValueError naming the part that
    does not."""
    name = env_cfg.get("name")
    missing = [p for p in PARTS if env_cfg.get(p) is None]
    if missing:
        raise ValueError(f"environment {name}: missing {', '.join(missing)}")
    at = [0.0]  # each stage's first fraction of the steps
    for change in env_cfg.curriculum:
        if not isinstance(change.get("at"), (int, float)) or not at[-1] < change.at < 1:
            raise ValueError(f"{name} curriculum: fractions lie in (0, 1), sorted; got {change}")
        if change.get("change") not in CHANGES:
            raise ValueError(f"{name} curriculum: unknown change {change.get('change')!r}")
        if change.change == "grow" and not isinstance(change.get("seed"), int):
            raise ValueError(f"{name} curriculum: grow draws its edge from an integer seed; "
                             f"got {change}")
        i = change.get("object")
        if not isinstance(i, int) or not 0 <= i < len(env_cfg.setup.objects):
            raise ValueError(f"{name} curriculum: a change names its object, an index into "
                             f"setup.objects; got {change}")
        at.append(change.at)
    first = [math.ceil(a * steps) for a in at] + [steps]  # each stage's first loop step
    if any(a >= b for a, b in zip(first, first[1:])):
        raise ValueError(f"{name} curriculum: a stage has no steps in a run of {steps}; the "
                         f"stages start at steps {first[:-1]}")
    collector = ENV_DIR.parent / "policy" / f"{env_cfg.collector}.yaml"
    if not collector.exists():
        raise ValueError(f"{name} collector: no {collector}")
    goals, heldout = load(env_cfg, "goals"), load(env_cfg, "heldout")
    for part, data, splits in (("goals", goals, ("train", "eval")),
                               ("heldout", heldout, ("segments",))):
        if len(data["stages"]) != len(at):
            raise ValueError(f"{name} {part}: {len(data['stages'])} stages; the curriculum "
                             f"gives {len(at)}")
        for s, held in enumerate(data["stages"]):
            if any(split not in held for split in splits):
                raise ValueError(f"{name} {part} stage {s}: needs {', '.join(splits)}")
    starts = target_starts(env_cfg.curriculum, steps, chunks_per_target)
    world = PushTWrapper(with_velocity=True)
    for s, (g, h) in enumerate(zip(goals["stages"], heldout["stages"])):
        world.update_env(stage_world(env_cfg, s))
        train = {tuple(pair[key]) for pair in g["train"] for key in ("start", "goal")}
        for i, pair in enumerate(g["eval"]):
            if tuple(pair["start"]) in train or tuple(pair["goal"]) in train:
                raise ValueError(f"{name} goals stage {s}: eval {i} shares a state with train")
        for i, segment in enumerate(h["segments"]):
            actions = np.asarray(segment["actions"], np.float64)
            shaped = actions.ndim == 2 and actions.size and actions.shape[1] == 2
            if not shaped or not np.isfinite(actions).all():
                raise ValueError(f"{name} heldout stage {s} segment {i}: actions are "
                                 f"{actions.shape}; need finite (T > 0, 2) env actions")
        least = {
            ("goals", "train"): sum(first[s] <= t < first[s + 1] for t in starts),  # its targets
            ("goals", "eval"): MIN_EVAL,
            ("heldout", "segments"): MIN_HELDOUT,
        }
        for (part, split), n in least.items():
            have = len((g if part == "goals" else h)[split])
            if have < n:
                raise ValueError(f"{name} {part} stage {s}: {have} {split}, fewer than {n}")
        states = [(f"goals stage {s} {split} {i} {key}", pair[key])
                  for split in ("eval", "train") for i, pair in enumerate(g[split])
                  for key in ("start", "goal")]
        states += [(f"heldout stage {s} segment {i} start", segment["start"])
                   for i, segment in enumerate(h["segments"])]
        for where, state in states:
            check_state(world, env_cfg, f"{name} {where}", state)
        for split in ("eval", "train"):
            for i, pair in enumerate(g[split]):
                start, goal = np.asarray(pair["start"]), np.asarray(pair["goal"])
                if world.eval_state(goal, start)["success"]:  # the success eval's own check
                    raise ValueError(f"{name} goals stage {s} {split} {i}: the start already "
                                     f"meets the goal (eval_state), a trivial goal")


def check_state(world, env_cfg, where, state):
    """The state has the setup's layout, loads into the env (world, built in its stage's world),
    and each object lies inside the walls (at most WALL_WIDTH past an inner face, as escape_shift
    allows), no object reaches more than CONTACT_PX into another, and the agent at most
    CONTACT_PX into any, by the env's own geometry."""
    n = 2 + 3 * len(env_cfg.setup.objects) + 2
    state = np.asarray(state, np.float64)
    if state.shape != (n,) or not np.isfinite(state).all():
        raise ValueError(f"{where}: {state.size} numbers; the layout is agent xy, x y angle per "
                         f"object, agent velocity: {n} finite numbers")
    world.prepare(0, state.astype(np.float32))  # load it; this steps physics once
    footprints = []
    for i, block in enumerate(world.blocks):
        block.angle = float(state[4 + 3 * i])  # back to the state's own pose, as _set_state sets
        block.position = tuple(state[2 + 3 * i : 4 + 3 * i])
        footprints.append(unary_union(pymunk_to_shapely(block, block.shapes).geoms))  # its parts
    for i, block in enumerate(footprints):
        x0, y0, x1, y1 = block.bounds
        past = max(WALLS[0] - x0, WALLS[0] - y0, x1 - WALLS[1], y1 - WALLS[1])
        if past > WALL_WIDTH:
            raise ValueError(f"{where}: object {i} lies {past:.1f} px past a wall's inner face, "
                             f"outside the walls")
    for (i, a), (j, b) in itertools.combinations(enumerate(footprints), 2):
        if a.buffer(-CONTACT_PX).intersects(b) or b.buffer(-CONTACT_PX).intersects(a):
            raise ValueError(f"{where}: objects {i} and {j} overlap by more than {CONTACT_PX} px")
    agent = Point(*state[:2])
    for i, block in enumerate(footprints):
        into = _depth(block, agent)
        if into > CONTACT_PX:
            raise ValueError(f"{where}: the agent overlaps object {i} by {into:.1f} px")
