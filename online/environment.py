"""The environment standard: a world is one yaml, conf/online/environment/<name>.yaml, with its
goal and held-out files beside it, in JSON. Its five parts:
- setup: the world at step 0; objects: one {shape} per block, a shape of PushTEnv.add_shape
  (square, circle, T, ...), with an optional kick, {p, distance}: at each contact onset (the
  agent's first contact after an env step without one), with probability p, the env moves the
  block distance px in a uniformly random direction over one env step;
- curriculum: changes to the world, each {at: <fraction of the run's steps>, change: <type>};
  none yet;
- collector: the heuristic policy (conf/online/policy/<name>.yaml) that collects its held-out
  segments (online/collect.py);
- goals: per stage, (start, goal) state pairs, split train (the stream's targets) and eval
  (online_eval.py's goals); no episode in both; no start that already meets its goal;
- heldout: per stage, segments, a start state and env actions (the held-out losses).
A stage is the world between two curriculum changes. A state is the agent's xy, then x, y and
angle per object, then the agent's velocity, as the env's state.

validate() checks a world before a run uses it: online_train.py and online_eval.py call it."""

import itertools
import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from env.pusht.pusht_env import pymunk_to_shapely
from env.pusht.pusht_wrapper import PushTWrapper
from online.policies import WALL_WIDTH, WALLS

ENV_DIR = Path(__file__).resolve().parents[1] / "conf" / "online" / "environment"
PARTS = ("name", "setup", "curriculum", "collector", "goals", "heldout")
CHANGES = ()  # the curriculum's change types: none yet
MIN_EVAL = 150  # eval pairs per stage: the n that separated arms in the October noise study
MIN_HELDOUT = 100  # held-out segments per stage
CONTACT_PX = 5.0  # px the agent, or an object, may sink into an object: contact under pushes
AGENT_RADIUS = 15  # px, as PushTEnv._setup builds the agent
EPISODE_SEED = 0  # the env seed collect.py plays each episode with, and its replays: kicks replay
OBJECT_FIELDS = {"shape", "kick"}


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


def validate(env_cfg, steps, chunks_per_target):
    """Check that the world meets the standard for a run of `steps` loop steps, a target every
    chunks_per_target; raise ValueError naming the part that does not."""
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
        at.append(change.at)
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
    goals, heldout = load(env_cfg, "goals"), load(env_cfg, "heldout")
    for part, data, splits in (("goals", goals, ("train", "eval")),
                               ("heldout", heldout, ("segments",))):
        if len(data["stages"]) != len(at):
            raise ValueError(f"{name} {part}: {len(data['stages'])} stages; the curriculum "
                             f"gives {len(at)}")
        for s, held in enumerate(data["stages"]):
            if any(split not in held for split in splits):
                raise ValueError(f"{name} {part} stage {s}: needs {', '.join(splits)}")
    first = [math.ceil(a * steps) for a in at] + [steps]  # each stage's first loop step
    world = PushTWrapper(with_velocity=True)
    world.update_env({"objects": env_cfg.setup.objects})
    for s, (g, h) in enumerate(zip(goals["stages"], heldout["stages"])):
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
            ("goals", "train"): math.ceil((first[s + 1] - first[s]) / chunks_per_target),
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
    """The state has the setup's layout, loads into the env (world, built with the setup's
    objects), and each object lies inside the walls (at most WALL_WIDTH past an inner face, as
    escape_shift allows), no object reaches more than CONTACT_PX into another, and the agent at
    most CONTACT_PX into any, by the env's own geometry."""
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
        footprints.append(pymunk_to_shapely(block, block.shapes))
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
        gap = block.boundary.distance(agent)
        into = AGENT_RADIUS + (gap if block.contains(agent) else -gap)
        if into > CONTACT_PX:
            raise ValueError(f"{where}: the agent overlaps object {i} by {into:.1f} px")
