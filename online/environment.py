"""The environment standard: a world is one yaml, conf/online/environment/<name>.yaml, with its
goal and held-out files beside it, in JSON. Its five parts, and a sixth, oracle_long_goals:
- setup: the world at step 0; objects: one {shape} per block, a shape of PushTEnv.add_shape
  (square, circle, T, ...), with an optional kick, {p, distance}: at the start of each env step
  after one in which the agent touched the block, with probability p, the env moves the block
  distance px in a uniformly random direction over that env step; an optional teleport,
  {marker: [x, y], to: [x, y]} px: at the start of each env step, a block whose footprint
  overlaps the marker's 30 x 30 px square moves to `to`, and the agent by the same vector; an
  optional rotated control, {x: px, amplitude: deg}: while the agent's x exceeds x at an env
  step's start, the step's relative action turns by amplitude x sin(4 phi), phi the first
  block's angle, its PD target clipped into ARENA; nothing is drawn;
- curriculum: changes to the world, each {at: <fraction of the run's steps>, change: <type>,
  object: <its index in setup.objects>, ...} (stage_world): grow attaches an equilateral triangle
  outward on a boundary edge of the object, the edge drawn by its `seed`; reshape rebuilds the
  object as its `shape` (a shape of PushTEnv.add_shape), at angle 0;
- collector: the heuristic policy (conf/online/policy/<name>.yaml) that collects its goal pairs
  and held-out segments (online/collect.py);
- goals: per stage, (start, goal) state pairs, split train (the stream's targets) and eval
  (online_eval.py's goals); no episode in both; no start that already meets its goal;
- heldout: per stage, segments, a start state and env actions (the held-out losses);
- oracle_long_goals: per stage, eval (start, goal) pairs no policy collected, drawn at random and
  kept when the oracle reaches them (online/collect_oracle_goals.py), each with its tag, {moved:
  [the objects whose goal pose is not their start pose], teleport: whether the oracle reached it
  with the world's teleport and, on 3 CEM seeds, never without[, half: in a world with a
  rotated control, the side of x the pair lies in, left or right]} (eval_tags), the pairs split
  over the sets of objects they move as oracle_split says; online_eval.py's goals under
  goal_set=oracle_long. Every world made from 2026-12-07 on has it; the older worlds may
  lack it.
A stage is the world between two curriculum changes. A state is the agent's xy, then x, y and
angle per object, then the agent's velocity, as the env's state; a grown object's pose is its
body frame's, the setup object's own.

validate() checks a world before a run uses it: online_train.py and online_eval.py call it.
In a world that never resets, the online loop keeps the objects inside the walls (WALLS): put_back
moves each escaped object back (escape_shift)."""

import itertools
import json
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from shapely.affinity import translate
from shapely.geometry import MultiPoint, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union

from env.pusht.pusht_env import ARENA, block_polygons, marker_box, pymunk_to_shapely
from env.pusht.pusht_wrapper import PushTWrapper

ENV_DIR = Path(__file__).resolve().parents[1] / "conf" / "online" / "environment"
PARTS = ("name", "setup", "curriculum", "collector", "goals", "heldout")
CHANGES = ("grow", "reshape")  # the curriculum's change types
MIN_EVAL = 150  # eval pairs per stage: the n that separated arms in the October noise study
MIN_HELDOUT = 100  # held-out segments per stage
ALL_MOVE = 25  # oracle eval pairs per stage that move every object, of two or more objects
ORACLE_PARTS = {"oracle_long_goals": True, "oracle_short_goals": False}  # an oracle goals part:
# whether its pairs include the kind that moves every object (oracle_split's all_move)
CONTACT_PX = 5.0  # px the agent, or an object, may sink into an object: contact under pushes
AGENT_RADIUS = 15  # px, as PushTEnv._setup builds the agent
EPISODE_SEED = 0  # the env seed collect.py plays each episode with, and its replays: kicks replay
OBJECT_FIELDS = {"shape", "kick"}
TELEPORT_FIELDS = {"marker", "to"}
ROTATED_CONTROL_FIELDS = {"x", "amplitude"}
WALLS = (7.0, 504.0)  # inner faces of the arena walls, px
WALL_WIDTH = 4.0  # the walls' thickness: segments at 5 and 506 px, of radius 2


def load(env_cfg, part):
    """The world's goals or heldout file, read from beside its yaml (or an absolute path)."""
    return json.loads((ENV_DIR / env_cfg[part]).read_text())


def write(path, data):
    """Write a goals, heldout or oracle goals file, {"stages": [{<split>: [<item>, ...]}, ...]},
    one pair, segment or tag per line."""
    stages = []
    for stage in data["stages"]:
        splits = []
        for split, items in stage.items():
            rows = ",\n".join(f"        {json.dumps(_float32(x))}" for x in items)
            splits.append(f'      "{split}": [\n{rows}\n      ]')
        stages.append("    {\n" + ",\n".join(splits) + "\n    }")
    Path(path).write_text('{\n  "stages": [\n' + ",\n".join(stages) + "\n  ]\n}\n")


def _float32(x):
    """x with each number as the shortest decimal that reads back as the same float32; a bool, an
    int or a str (a tag's) as it is."""
    if isinstance(x, dict):
        return {k: _float32(v) for k, v in x.items()}
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, str):  # a half tag
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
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
    """The world of stage s as the env's update_env takes it, {"objects": [{shape[, kick],
    grown}, ...][, "teleport": {marker, to}][, "rotated_control": {x, amplitude}]}, plain: the
    setup's objects, changed by the curriculum's first s changes, and the setup's teleport and
    rotated control, if it has them. A grow adds a triangle
    [a, apex, b], in its object's body frame, px, to the object's grown; a reshape makes the
    object its shape alone, as PushTEnv.reshape does."""
    world = {}
    if env_cfg.setup.get("teleport") is not None:
        world["teleport"] = OmegaConf.to_container(env_cfg.setup.teleport)
    if env_cfg.setup.get("rotated_control") is not None:
        world["rotated_control"] = OmegaConf.to_container(env_cfg.setup.rotated_control)
    objects = [{**OmegaConf.to_container(o), "grown": []} for o in env_cfg.setup.objects]
    outlines = [_outline(o["shape"]) for o in objects]
    for change in env_cfg.curriculum[:s]:
        i = change.object
        if change.change == "grow":
            outlines[i], triangle = _grow(outlines[i], change.seed)
            objects[i]["grown"].append(triangle)
        else:
            objects[i], outlines[i] = {"shape": change.shape, "grown": []}, _outline(change.shape)
    return {"objects": objects, **world}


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


def clear_change(env, change):
    """After a curriculum change to its object (PushTEnv.grow or reshape), the moves that leave a
    state the standard accepts, as the put-back makes them: (shift, agent), each None when not
    needed. shift: the object's translation that brings its new points inside the walls' inner
    faces (a growth's apex, the rest of its triangle being the old object's edge; a new shape's
    outline); if the object then sinks more than CONTACT_PX into another (check_state's rule),
    the smallest translation that keeps it inside and clears every other object by 1 px. agent:
    if the agent then sinks more than CONTACT_PX into the object, its nearest position in ARENA
    1 px clear of every object."""
    i, block = change.object, env.blocks[change.object]
    footprints = [unary_union(pymunk_to_shapely(b, b.shapes).geoms) for b in env.blocks]
    if change.change == "grow":
        points = np.array([block.local_to_world(env.objects[i]["grown"][-1][1])])  # the apex
    else:
        points = np.array(footprints[i].exterior.coords)
    others = footprints[:i] + footprints[i + 1:]
    shift = wall_shift(points)
    if any(_overlap(translate(footprints[i], *shift), o) for o in others):  # into another
        corners = np.array(footprints[i].exterior.coords)
        lo, hi = WALLS[0] - corners.min(0), WALLS[1] - corners.max(0)  # the object kept inside
        reach = unary_union([_reach(block, b) for j, b in enumerate(env.blocks) if j != i])
        free = box(*lo, *hi).difference(reach.buffer(1))
        shift = np.array(nearest_points(free, Point(0, 0))[0].coords[0])
    moved, agent = translate(footprints[i], *shift), Point(env.agent.position)
    shift = shift if shift.any() else None
    if _depth(moved, agent) <= CONTACT_PX:
        return shift, None
    arena = box(ARENA[0], ARENA[0], ARENA[1], ARENA[1])
    free = moved.buffer(AGENT_RADIUS + 1).exterior.intersection(arena)
    if others:  # and clear of the other objects
        free = free.difference(unary_union(others).buffer(AGENT_RADIUS + 1))
    return shift, np.array(nearest_points(free, agent)[0].coords[0])


def _reach(block, other):
    """The translations of `block` (a body) that make it meet `other` (a body): the union, over
    their convex parts p and q, of the Minkowski difference q - p, the hull of the vertex
    differences."""
    hulls = []
    for p in pymunk_to_shapely(block, block.shapes).geoms:
        for q in pymunk_to_shapely(other, other.shapes).geoms:
            d = np.array(q.exterior.coords)[:, None] - np.array(p.exterior.coords)[None]
            hulls.append(MultiPoint(d.reshape(-1, 2)).convex_hull)
    return unary_union(hulls)


def _overlap(a, b):
    """Two objects' footprints (shapely) reach more than CONTACT_PX into each other."""
    return a.buffer(-CONTACT_PX).intersects(b) or b.buffer(-CONTACT_PX).intersects(a)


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
        if change.change == "reshape" and not _is_shape(change.get("shape")):
            raise ValueError(f"{name} curriculum: reshape takes a shape of PushTEnv.add_shape; "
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
    for i, obj in enumerate(env_cfg.setup.objects):
        if set(obj) - OBJECT_FIELDS:
            raise ValueError(f"{name} setup object {i}: unknown fields "
                             f"{sorted(set(obj) - OBJECT_FIELDS)}; known: {sorted(OBJECT_FIELDS)}")
        kick = obj.get("kick")
        if kick is None:
            continue
        ok = isinstance(kick, Mapping) and set(kick) == {"p", "distance"}
        ok = ok and all(isinstance(kick[k], (int, float)) and not isinstance(kick[k], bool)
                        and math.isfinite(kick[k]) for k in ("p", "distance"))
        if not (ok and 0 < kick["p"] <= 1 and kick["distance"] > 0):
            raise ValueError(f"{name} setup object {i}: a kick is {{p in (0, 1], distance > 0 "
                             f"px, finite numbers}}; got {kick}")
    if env_cfg.setup.get("teleport") is not None:
        _check_teleport(name, env_cfg)
    if env_cfg.setup.get("rotated_control") is not None:
        _check_rotated_control(name, env_cfg)
    goals, heldout = load(env_cfg, "goals"), load(env_cfg, "heldout")
    parts = [("goals", goals, ("train", "eval")), ("heldout", heldout, ("segments",))]
    for part in ORACLE_PARTS:  # the optional sixth and seventh parts
        if env_cfg.get(part) is not None:
            parts.append((part, load(env_cfg, part), ("eval", "eval_tags")))
    for part, data, splits in parts:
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
        files = {part: data["stages"][s] for part, data, _ in parts}
        pairs = [(part, split) for part in ("goals", *ORACLE_PARTS) if part in files
                 for split in ("eval", "train") if split in files[part]]
        train = {tuple(pair[key]) for pair in g["train"] for key in ("start", "goal")}
        for part in (p for p, split in pairs if split == "eval"):
            for i, pair in enumerate(files[part]["eval"]):
                if tuple(pair["start"]) in train or tuple(pair["goal"]) in train:
                    raise ValueError(f"{name} {part} stage {s}: eval {i} shares a state with "
                                     f"train")
        for part in ORACLE_PARTS:
            if part in files:
                _check_tags(name, env_cfg, s, part, files[part])
        for i, segment in enumerate(h["segments"]):
            actions = np.asarray(segment["actions"], np.float64)
            shaped = actions.ndim == 2 and actions.size and actions.shape[1] == 2
            if not shaped or not np.isfinite(actions).all():
                raise ValueError(f"{name} heldout stage {s} segment {i}: actions are "
                                 f"{actions.shape}; need finite (T > 0, 2) env actions")
        least = {
            ("goals", "train"): min(1, sum(first[s] <= t < first[s + 1] for t in starts)),  # a
            # stage with targets needs a pair; past its pairs the draw repeats them (stream.py)
            ("goals", "eval"): MIN_EVAL,
            ("heldout", "segments"): MIN_HELDOUT,
            ("oracle_long_goals", "eval"): MIN_EVAL,
            ("oracle_short_goals", "eval"): MIN_EVAL,
        }
        for (part, split), n in least.items():
            have = len(files[part][split]) if part in files else n
            if have < n:
                raise ValueError(f"{name} {part} stage {s}: {have} {split}, fewer than {n}")
        states = [(f"{part} stage {s} {split} {i} {key}", pair[key])
                  for part, split in pairs for i, pair in enumerate(files[part][split])
                  for key in ("start", "goal")]
        states += [(f"heldout stage {s} segment {i} start", segment["start"])
                   for i, segment in enumerate(h["segments"])]
        for where, state in states:
            check_state(world, env_cfg, f"{name} {where}", state)
        for part, split in pairs:
            for i, pair in enumerate(files[part][split]):
                start, goal = np.asarray(pair["start"]), np.asarray(pair["goal"])
                if world.eval_state(goal, start)["success"]:  # the success eval's own check
                    raise ValueError(f"{name} {part} stage {s} {split} {i}: the start already "
                                     f"meets the goal (eval_state), a trivial goal")
        for part in ORACLE_PARTS:
            if part in files:
                _check_split(name, env_cfg, s, part, files[part])


def oracle_split(n_objects, n, all_move=True):
    """The oracle goals' split of n eval pairs over the sets of objects a pair moves, [(moved,
    count)]. all_move False (the short set): each pair moves one object, the pairs split evenly
    over the objects (square_circle's 150: 75 the square, 75 the circle), no pair moves two.
    Else: One object: every pair moves it. Two or more: ALL_MOVE pairs move every object (the
    oracle reaches about 2% of square_circle's such pairs within its 80 env steps) and the
    others split evenly over the other nonempty sets, the earlier sets taking the remainder:
    square_circle's 150 are 63 the square alone, 62 the circle alone, 25 both."""
    sets = [list(c) for k in range(1, n_objects + 1)
            for c in itertools.combinations(range(n_objects), k)]
    if n_objects == 1:
        return [(sets[0], n)]
    if not all_move:  # the short set: one object a pair, no pair moves two or more
        some = sets[:n_objects]
        return [(m, n // len(some) + (j < n % len(some))) for j, m in enumerate(some)]
    some, rest = sets[:-1], n - ALL_MOVE
    return [(m, rest // len(some) + (j < rest % len(some))) for j, m in enumerate(some)] \
        + [(sets[-1], ALL_MOVE)]


def _check_split(name, env_cfg, s, part, oracle):
    """An oracle goals stage's eval pairs move the sets of objects the standard's split of its
    part names (oracle_split), each set as many pairs."""
    have = Counter(tuple(tag["moved"]) for tag in oracle["eval_tags"])
    split = oracle_split(len(env_cfg.setup.objects), len(oracle["eval"]), ORACLE_PARTS[part])
    want = {tuple(m): n for m, n in split}
    if have != want:
        raise ValueError(f"{name} {part} stage {s}: its eval pairs move {dict(have)}; "
                         f"the standard's split is {want}")


def _check_tags(name, env_cfg, s, part, oracle):
    """An oracle goals stage's tags match its eval pairs: one each, {moved: the objects whose goal
    pose is not their start pose, in index order; teleport: a bool, true only in a world with a
    teleport; and in a world with a rotated control alone, half: the side of its x the whole
    pair lies in (_half), left or right}."""
    if len(oracle["eval_tags"]) != len(oracle["eval"]):
        raise ValueError(f"{name} {part} stage {s}: {len(oracle['eval_tags'])} "
                         f"eval_tags for {len(oracle['eval'])} eval pairs")
    n, rule = len(env_cfg.setup.objects), env_cfg.setup.get("rotated_control")
    fields = {"moved", "teleport"} | ({"half"} if rule is not None else set())
    for i, (pair, tag) in enumerate(zip(oracle["eval"], oracle["eval_tags"])):
        start, goal = pair["start"], pair["goal"]
        moved = [k for k in range(n) if start[2 + 3 * k : 5 + 3 * k] != goal[2 + 3 * k : 5 + 3 * k]]
        teleport = tag.get("teleport")
        half = None if rule is None else _half(start, goal, moved, rule.x)
        ok = set(tag) == fields and tag["moved"] == moved and tag.get("half") == half
        ok = ok and (rule is None or half is not None)  # a rotated control's pair in one half
        if not (ok and isinstance(teleport, bool)
                and (not teleport or env_cfg.setup.get("teleport") is not None)):
            raise ValueError(f"{name} {part} stage {s} eval_tags {i}: {tag}; the pair "
                             f"moves objects {moved}, a teleport tag needs a teleport, and a "
                             f"half tag a rotated control, the pair's side of it ({half})")


def _half(start, goal, moved, x):
    """The side of the midline x a pair lies in, at both ends the agent and each object it
    moves (their x): "left" all below x, "right" all above, None neither."""
    xs = np.array([state[k] for state in (start, goal) for k in (0, *(2 + 3 * i for i in moved))])
    return "left" if (xs < x).all() else "right" if (xs > x).all() else None


def _check_rotated_control(name, env_cfg):
    """The setup's rotated control is {x: px, amplitude: deg}, finite numbers, x between the
    walls' inner faces and amplitude in (0, 180]; and the setup has no teleport, whose pairs
    the oracle goals' sampler draws by a recipe that ignores the halves."""
    rule = env_cfg.setup.rotated_control
    if env_cfg.setup.get("teleport") is not None:  # no world holds both: no half teleport pairs
        raise ValueError(f"{name} setup: a rotated control and a teleport; a world has one")
    ok = isinstance(rule, Mapping) and set(rule) == ROTATED_CONTROL_FIELDS and all(
        isinstance(rule[k], (int, float)) and not isinstance(rule[k], bool)
        and math.isfinite(rule[k]) for k in ROTATED_CONTROL_FIELDS)
    if not (ok and WALLS[0] < rule.x < WALLS[1] and 0 < rule.amplitude <= 180):
        raise ValueError(f"{name} setup rotated_control: {{x: px between the walls' inner faces, "
                         f"amplitude: deg in (0, 180]}}, finite; got {rule}")


def _check_teleport(name, env_cfg):
    """The setup's teleport is {marker: [x, y], to: [x, y]} in finite px, its marker's square
    lies inside the walls' inner faces, and every object of every stage landing at `to`, at any
    angle, lies inside them and clear of the marker, so no landing teleports again."""
    teleport = env_cfg.setup.teleport
    ok = isinstance(teleport, Mapping) and set(teleport) == TELEPORT_FIELDS
    for point in [teleport[k] for k in TELEPORT_FIELDS] if ok else []:
        ok = ok and isinstance(point, Sequence) and len(point) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in point)
    if not ok:
        raise ValueError(f"{name} setup teleport: {{marker: [x, y], to: [x, y]}}, finite px; "
                         f"got {teleport}")
    marker = marker_box(teleport.marker)
    x0, y0, x1, y1 = marker.bounds
    if min(x0, y0) < WALLS[0] or max(x1, y1) > WALLS[1]:
        raise ValueError(f"{name} setup teleport: the marker's square {marker.bounds} lies past "
                         f"a wall's inner face")
    objects = [o for s in range(len(env_cfg.curriculum) + 1)
               for o in stage_world(env_cfg, s)["objects"]]
    reach = max(np.linalg.norm(p, axis=1).max()  # an object's farthest point from its position
                for o in objects for p in block_polygons(o))
    to = np.array(teleport.to, np.float64)
    inside = (to - reach >= WALLS[0]).all() and (to + reach <= WALLS[1]).all()
    if not inside or marker.distance(Point(to)) <= reach:
        raise ValueError(f"{name} setup teleport: an object landing at to {list(teleport.to)} "
                         f"must lie inside the walls and clear of the marker at any angle: "
                         f"{reach:.1f} px from both")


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
        if _overlap(a, b):
            raise ValueError(f"{where}: objects {i} and {j} overlap by more than {CONTACT_PX} px")
    agent = Point(*state[:2])
    for i, block in enumerate(footprints):
        into = _depth(block, agent)
        if into > CONTACT_PX:
            raise ValueError(f"{where}: the agent overlaps object {i} by {into:.1f} px")


def _is_shape(shape):
    """PushTEnv.add_shape builds the shape."""
    try:
        block_polygons({"shape": shape})
    except ValueError:
        return False
    return True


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


def _block_vertices(block):
    """The block's outline points, px: a polygon's vertices, as pymunk holds them; a circle's,
    its footprint's 64."""
    geom = pymunk_to_shapely(block, block.shapes)
    return np.array([xy for g in geom.geoms for xy in g.exterior.coords[:-1]])  # open rings
