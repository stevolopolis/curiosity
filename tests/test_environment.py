"""validate() on every environment yaml with conf/online/train.yaml's steps and
chunks_per_target; and per check, a copy of square broken in that one part, which must fail it
(of square_circle, for the check between objects; of square_circle_kick, for the kick's; of
square with a teleport, for the teleport's; of square_rotated_control, for its rule's and its
half tags').

usage (repo root, ts env, CPU): python -m pytest tests
"""

import json

import numpy as np
import pytest
from omegaconf import OmegaConf
from shapely.geometry import Polygon
from shapely.ops import unary_union

from online import collect_oracle_goals
from online.environment import (
    ENV_DIR, MIN_EVAL, block_polygons, load, oracle_split, stage_world, validate,
)

RUN = OmegaConf.load(ENV_DIR.parent / "train.yaml")
SQUARE = ENV_DIR / "square.yaml"
SQUARE_CIRCLE = ENV_DIR / "square_circle.yaml"
SQUARE_CIRCLE_KICK = ENV_DIR / "square_circle_kick.yaml"
SQUARE_ROTATED_CONTROL = ENV_DIR / "square_rotated_control.yaml"


@pytest.mark.parametrize("path", sorted(ENV_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_environment_meets_the_standard(path):
    validate(OmegaConf.load(path), RUN.steps, RUN.chunks_per_target)


def _drop_collector(cfg, goals, heldout):
    del cfg.collector


def _fraction_past_one(cfg, goals, heldout):
    cfg.curriculum = [{"at": 1.5, "change": "grow"}]


def _unknown_change(cfg, goals, heldout):
    cfg.curriculum = [{"at": 0.5, "change": "shrink"}]


def _grow_without_seed(cfg, goals, heldout):
    cfg.curriculum = [{"at": 0.5, "change": "grow"}]


def _reshape_to_no_shape(cfg, goals, heldout):
    cfg.curriculum = [{"at": 0.5, "change": "reshape", "object": 0, "shape": "hexagon"}]


def _change_without_object(cfg, goals, heldout):
    cfg.curriculum = [{"at": 0.5, "change": "grow", "seed": 0}]


def _stage_without_steps(cfg, goals, heldout):
    cfg.curriculum = [{"at": 0.4999, "change": "grow", "object": 0, "seed": 0},  # both at 1000
                      {"at": 0.5, "change": "grow", "object": 0, "seed": 1}]


def _two_stage_goals(cfg, goals, heldout):
    goals["stages"].append(goals["stages"][0])


def _no_eval_split(cfg, goals, heldout):
    del goals["stages"][0]["eval"]


def _eval_pair_in_train(cfg, goals, heldout):
    goals["stages"][0]["train"].append(goals["stages"][0]["eval"][0])


def _trivial_goal(cfg, goals, heldout):
    pair = goals["stages"][0]["eval"][0]
    pair["goal"] = list(pair["start"])


def _nan_action(cfg, goals, heldout):
    heldout["stages"][0]["segments"][0]["actions"][0][0] = float("nan")


def _too_few_train(cfg, goals, heldout):
    goals["stages"][0]["train"] = []


def _too_few_eval(cfg, goals, heldout):
    goals["stages"][0]["eval"].pop()


def _too_few_heldout(cfg, goals, heldout):
    heldout["stages"][0]["segments"].pop()


def _wrong_layout(cfg, goals, heldout):
    goals["stages"][0]["eval"][0]["start"] = goals["stages"][0]["eval"][0]["start"][:5]


def _object_outside(cfg, goals, heldout):
    goals["stages"][0]["eval"][0]["goal"][2] = 600.0  # the block's x, past the right wall


def _agent_in_object(cfg, goals, heldout):
    start = goals["stages"][0]["eval"][0]["start"]
    start[:2] = start[2:4]  # the agent's centre on the block's


@pytest.mark.parametrize(
    "break_it, error",
    [
        (_drop_collector, "missing collector"),
        (_fraction_past_one, r"fractions lie in \(0, 1\)"),
        (_unknown_change, "unknown change 'shrink'"),
        (_grow_without_seed, "grow draws its edge from an integer seed"),
        (_reshape_to_no_shape, "reshape takes a shape of PushTEnv.add_shape"),
        (_change_without_object, "a change names its object, an index into setup.objects"),
        (_stage_without_steps, r"a stage has no steps in a run of 2000; .* \[0, 1000, 1000\]"),
        (_two_stage_goals, "goals: 2 stages; the curriculum gives 1"),
        (_no_eval_split, "goals stage 0: needs train, eval"),
        (_eval_pair_in_train, "goals stage 0: eval 0 shares a state with train"),
        (_trivial_goal, "goals stage 0 eval 0: the start already meets the goal"),
        (_nan_action, r"heldout stage 0 segment 0: actions are \(25, 2\); need finite"),
        (_too_few_train, "goals stage 0: 0 train, fewer than 1"),
        (_too_few_eval, "goals stage 0: 149 eval, fewer than 150"),
        (_too_few_heldout, "heldout stage 0: 99 segments, fewer than 100"),
        (_wrong_layout, "eval 0 start: 5 numbers"),
        (_object_outside, "eval 0 goal: object 0 lies .* outside the walls"),
        (_agent_in_object, "eval 0 start: the agent overlaps object 0"),
    ],
    ids=lambda x: x.__name__.lstrip("_") if callable(x) else None,
)
def test_broken_square_fails(tmp_path, break_it, error):
    _fails(tmp_path, SQUARE, break_it, error)


def _objects_overlap(cfg, goals, heldout):
    start = goals["stages"][0]["eval"][0]["start"]
    start[5:7] = start[2:4]  # the circle's centre on the square's


def test_overlapping_objects_fail(tmp_path):
    _fails(tmp_path, SQUARE_CIRCLE, _objects_overlap, "eval 0 start: objects 0 and 1 overlap")


def _kick_p_past_one(cfg, goals, heldout):
    cfg.setup.objects[1].kick.p = 1.5


def _kick_without_distance(cfg, goals, heldout):
    del cfg.setup.objects[1].kick.distance


def _kick_infinite_distance(cfg, goals, heldout):
    cfg.setup.objects[1].kick.distance = float("inf")


def _kick_not_a_mapping(cfg, goals, heldout):
    cfg.setup.objects[1].kick = 0.5


def _object_unknown_field(cfg, goals, heldout):
    cfg.setup.objects[1].kik = cfg.setup.objects[1].pop("kick")  # a typo: no kick


@pytest.mark.parametrize(
    "break_it, error",
    [
        (_kick_p_past_one, r"object 1: a kick is \{p in \(0, 1\], distance > 0 px, finite"),
        (_kick_without_distance, r"setup object 1: a kick is \{p in \(0, 1\]"),
        (_kick_infinite_distance, r"setup object 1: a kick is \{p in \(0, 1\]"),
        (_kick_not_a_mapping, r"setup object 1: a kick is \{p in \(0, 1\]"),
        (_object_unknown_field, r"setup object 1: unknown fields \['kik'\]"),
    ],
    ids=lambda x: x.__name__.lstrip("_") if callable(x) else None,
)
def test_broken_kick_fails(tmp_path, break_it, error):
    _fails(tmp_path, SQUARE_CIRCLE_KICK, break_it, error)


def _tag(pair):
    """The tag of a square_circle pair: the objects whose goal pose is not their start's."""
    moved = [i for i in (0, 1) if pair["start"][2 + 3 * i : 5 + 3 * i]
             != pair["goal"][2 + 3 * i : 5 + 3 * i]]
    return {"moved": moved, "teleport": False}


def _untagged_object(oracle, goals):
    oracle["stages"][0]["eval_tags"][0]["moved"] = []


def _teleport_tag(oracle, goals):
    oracle["stages"][0]["eval_tags"][0]["teleport"] = True


def _tag_unknown_field(oracle, goals):
    oracle["stages"][0]["eval_tags"][0]["kind"] = "both"


def _tag_missing(oracle, goals):
    oracle["stages"][0]["eval_tags"].pop()


def _no_eval_tags(oracle, goals):
    del oracle["stages"][0]["eval_tags"]


def _two_stage_oracle(oracle, goals):
    oracle["stages"].append(oracle["stages"][0])


def _too_few_oracle(oracle, goals):
    for split in ("eval", "eval_tags"):
        oracle["stages"][0][split].pop()


def _oracle_shares_train(oracle, goals):
    pair = goals["stages"][0]["train"][0]
    oracle["stages"][0]["eval"].append(pair)
    oracle["stages"][0]["eval_tags"].append(_tag(pair))


def _oracle_outside(oracle, goals):
    pair = oracle["stages"][0]["eval"][0]
    pair["goal"][2] = 600.0  # the square's x, past the right wall
    oracle["stages"][0]["eval_tags"][0] = _tag(pair)


def _oracle_trivial(oracle, goals):
    pair = oracle["stages"][0]["eval"][0]
    pair["goal"] = list(pair["start"])
    oracle["stages"][0]["eval_tags"][0] = _tag(pair)


def _oracle_off_split(oracle, goals):
    stage = oracle["stages"][0]
    for split in ("eval", "eval_tags"):  # put a both-move pair in a square-alone pair's place
        stage[split][0] = stage[split][-1]


@pytest.mark.parametrize(
    "break_it, error",
    [
        (_untagged_object, r"oracle_long_goals stage 0 eval_tags 0: .* the pair moves objects \[0"),
        (_teleport_tag, "oracle_long_goals stage 0 eval_tags 0: .* teleport tag needs a teleport"),
        (_tag_unknown_field, "oracle_long_goals stage 0 eval_tags 0: "),
        (_tag_missing, "oracle_long_goals stage 0: 149 eval_tags for 150 eval pairs"),
        (_no_eval_tags, "oracle_long_goals stage 0: needs eval, eval_tags"),
        (_two_stage_oracle, "oracle_long_goals: 2 stages; the curriculum gives 1"),
        (_too_few_oracle, "oracle_long_goals stage 0: 149 eval, fewer than 150"),
        (_oracle_shares_train, "oracle_long_goals stage 0: eval 150 shares a state with train"),
        (_oracle_outside, "oracle_long_goals stage 0 eval 0 goal: object 0 lies .* outside the"),
        (_oracle_trivial, "oracle_long_goals stage 0 eval 0: the start already meets the goal"),
        (_oracle_off_split, r"oracle_long_goals stage 0: its eval pairs move .*\(0, 1\): 26.*"),
        (None, None),  # the part whole passes
    ],
    ids=lambda x: x.__name__.lstrip("_") if callable(x) else None,
)
def test_broken_oracle_goals_fail(tmp_path, break_it, error):
    """validate checks an oracle_long_goals part, here pairs the sampler draws in square_circle by
    the standard's split (63 the square alone, 62 the circle alone, 25 both; no oracle plays
    them: validate asks none), tagged, broken in one way each."""
    cfg = OmegaConf.load(SQUARE_CIRCLE)
    goals = load(cfg, "goals")
    world, rng = stage_world(cfg, 0), np.random.default_rng(0)
    bodies = [unary_union([Polygon(p) for p in block_polygons(o)]) for o in world["objects"]]
    pairs = [collect_oracle_goals._pair(rng, bodies, world["objects"], moved, [])
             for moved, n in oracle_split(len(bodies), MIN_EVAL) for _ in range(n)]
    pairs = [{"start": start.tolist(), "goal": goal.tolist()} for start, goal in pairs]
    oracle = {"stages": [{"eval": pairs, "eval_tags": [_tag(p) for p in pairs]}]}
    path = tmp_path / "oracle.json"
    cfg.oracle_long_goals = str(path)  # absolute: read in place of a file beside the yaml
    if break_it is None:
        path.write_text(json.dumps(oracle))
        validate(cfg, RUN.steps, RUN.chunks_per_target)
        return
    break_it(oracle, goals)
    path.write_text(json.dumps(oracle))
    with pytest.raises(ValueError, match=error):
        validate(cfg, RUN.steps, RUN.chunks_per_target)


def _teleport_without_to(cfg, goals, heldout):
    cfg.setup.teleport = {"marker": [429, 423]}


def _marker_not_a_point(cfg, goals, heldout):
    cfg.setup.teleport = {"marker": [429], "to": [150, 160]}


def _marker_past_a_wall(cfg, goals, heldout):
    cfg.setup.teleport = {"marker": [495, 256], "to": [150, 160]}  # its square 6 px past


def _to_on_the_marker(cfg, goals, heldout):
    cfg.setup.teleport = {"marker": [429, 423], "to": [429, 423]}


def _to_against_a_wall(cfg, goals, heldout):
    cfg.setup.teleport = {"marker": [429, 423], "to": [256, 60]}  # the square reaches 57 px


@pytest.mark.parametrize(
    "break_it, error",
    [
        (_teleport_without_to, r"setup teleport: \{marker: \[x, y\], to: \[x, y\]\}, finite"),
        (_marker_not_a_point, r"setup teleport: \{marker: \[x, y\], to: \[x, y\]\}, finite"),
        (_marker_past_a_wall, "setup teleport: the marker's square .* lies past a wall"),
        (_to_on_the_marker, "setup teleport: an object landing at to .* clear of the marker"),
        (_to_against_a_wall, "setup teleport: an object landing at to .* inside the walls"),
    ],
    ids=lambda x: x.__name__.lstrip("_") if callable(x) else None,
)
def test_broken_teleport_fails(tmp_path, break_it, error):
    _fails(tmp_path, SQUARE, break_it, error)


def test_square_with_a_teleport_meets_the_standard():
    cfg = OmegaConf.load(SQUARE)
    cfg.setup.teleport = {"marker": [429, 423], "to": [150, 160]}
    validate(cfg, RUN.steps, RUN.chunks_per_target)


def _rule_without_amplitude(cfg, goals, heldout):
    del cfg.setup.rotated_control.amplitude


def _rule_unknown_field(cfg, goals, heldout):
    cfg.setup.rotated_control.y = 255.5


def _rule_not_a_number(cfg, goals, heldout):
    cfg.setup.rotated_control.x = "midline"


def _rule_past_a_wall(cfg, goals, heldout):
    cfg.setup.rotated_control.x = 504.0  # the right wall's inner face


def _rule_no_turn(cfg, goals, heldout):
    cfg.setup.rotated_control.amplitude = 0


def _rule_past_a_half_turn(cfg, goals, heldout):
    cfg.setup.rotated_control.amplitude = 181


@pytest.mark.parametrize(
    "break_it",
    [_rule_without_amplitude, _rule_unknown_field, _rule_not_a_number, _rule_past_a_wall,
     _rule_no_turn, _rule_past_a_half_turn],
    ids=lambda x: x.__name__.lstrip("_"),
)
def test_broken_rotated_control_fails(tmp_path, break_it):
    _fails(tmp_path, SQUARE_ROTATED_CONTROL, break_it,
           r"setup rotated_control: \{x: px between the walls' inner faces, amplitude: deg in "
           r"\(0, 180\]\}, finite")


def test_a_rotated_control_with_a_teleport_fails(tmp_path):
    """validate refuses a world with both a rotated control and a teleport: the oracle goals'
    sampler draws teleport pairs by a recipe that ignores the halves."""
    teleport = OmegaConf.load(ENV_DIR / "square_teleport.yaml").setup.teleport

    def _add_teleport(cfg, goals, heldout):
        cfg.setup.teleport = teleport

    _fails(tmp_path, SQUARE_ROTATED_CONTROL, _add_teleport,
           r"setup: a rotated control and a teleport; a world has one")


def _half_dropped(cfg, oracle):
    del oracle["stages"][0]["eval_tags"][0]["half"]


def _half_flipped(cfg, oracle):
    tag = oracle["stages"][0]["eval_tags"][0]
    tag["half"] = {"left": "right", "right": "left"}[tag["half"]]


def _half_straddling(cfg, oracle):
    pair, tag = oracle["stages"][0]["eval"][0], oracle["stages"][0]["eval_tags"][0]
    pair["goal"][0] = 256.0 if tag["half"] == "left" else 255.0  # the goal's agent across x


def _half_none_straddling(cfg, oracle):
    _half_straddling(cfg, oracle)
    oracle["stages"][0]["eval_tags"][0]["half"] = None


def _half_without_the_rule(cfg, oracle):
    del cfg.setup.rotated_control


@pytest.mark.parametrize(
    "break_it",
    [_half_dropped, _half_flipped, _half_straddling, _half_none_straddling,
     _half_without_the_rule, None],  # None: the file whole passes
    ids=lambda x: x.__name__.lstrip("_") if callable(x) else "whole",
)
def test_broken_half_tags_fail(tmp_path, break_it):
    """validate asks each tag of square_rotated_control's short oracle goals for its pair's
    half, the side of the control's x the agent and the block lie on at both ends, left or
    right; a world without the rule, for no half."""
    cfg = OmegaConf.load(SQUARE_ROTATED_CONTROL)
    oracle = load(cfg, "oracle_short_goals")
    assert {tag["half"] for tag in oracle["stages"][0]["eval_tags"]} == {"left", "right"}
    path = tmp_path / "oracle.json"
    cfg.oracle_short_goals = str(path)  # absolute: read in place of the file beside the yaml
    if break_it is None:
        path.write_text(json.dumps(oracle))
        validate(cfg, RUN.steps, RUN.chunks_per_target)
        return
    break_it(cfg, oracle)
    path.write_text(json.dumps(oracle))
    with pytest.raises(ValueError, match="oracle_short_goals stage 0 eval_tags 0: .* half tag"):
        validate(cfg, RUN.steps, RUN.chunks_per_target)


def _fails(tmp_path, yaml, break_it, error):
    """validate fails with `error` on a copy of the environment broken by break_it."""
    cfg = OmegaConf.load(yaml)
    goals, heldout = load(cfg, "goals"), load(cfg, "heldout")
    break_it(cfg, goals, heldout)
    for part, data in (("goals", goals), ("heldout", heldout)):
        path = tmp_path / f"{part}.json"
        path.write_text(json.dumps(data))
        cfg[part] = str(path)  # absolute: read in place of the file beside the yaml
    with pytest.raises(ValueError, match=error):
        validate(cfg, RUN.steps, RUN.chunks_per_target)
