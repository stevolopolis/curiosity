"""validate() on every environment yaml with conf/online/train.yaml's steps and
chunks_per_target; and per check, a copy of square broken in that one part, which must fail it.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import json

import pytest
from omegaconf import OmegaConf

from online.environment import ENV_DIR, load, validate

RUN = OmegaConf.load(ENV_DIR.parent / "train.yaml")
SQUARE = ENV_DIR / "square.yaml"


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


def _stage_without_steps(cfg, goals, heldout):
    cfg.curriculum = [{"at": 0.4999, "change": "grow", "seed": 0},  # both at step 1000
                      {"at": 0.5, "change": "grow", "seed": 1}]


def _two_object_world(cfg, goals, heldout):
    cfg.setup.objects = [{"shape": "square"}, {"shape": "T"}]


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
    goals["stages"][0]["train"] = goals["stages"][0]["train"][:99]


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
        (_stage_without_steps, r"a stage has no steps in a run of 2000; .* \[0, 1000, 1000\]"),
        (_two_object_world, "the env builds one object"),
        (_two_stage_goals, "goals: 2 stages; the curriculum gives 1"),
        (_no_eval_split, "goals stage 0: needs train, eval"),
        (_eval_pair_in_train, "goals stage 0: eval 0 shares a state with train"),
        (_trivial_goal, "goals stage 0 eval 0: the start already meets the goal"),
        (_nan_action, r"heldout stage 0 segment 0: actions are \(25, 2\); need finite"),
        (_too_few_train, "goals stage 0: 99 train, fewer than 100"),
        (_too_few_eval, "goals stage 0: 149 eval, fewer than 150"),
        (_too_few_heldout, "heldout stage 0: 99 segments, fewer than 100"),
        (_wrong_layout, "eval 0 start: 5 numbers"),
        (_object_outside, "eval 0 goal: the object lies .* outside the walls"),
        (_agent_in_object, "eval 0 start: the agent overlaps the object"),
    ],
    ids=lambda x: x.__name__.lstrip("_") if callable(x) else None,
)
def test_broken_square_fails(tmp_path, break_it, error):
    cfg = OmegaConf.load(SQUARE)
    goals, heldout = load(cfg, "goals"), load(cfg, "heldout")
    break_it(cfg, goals, heldout)
    for part, data in (("goals", goals), ("heldout", heldout)):
        path = tmp_path / f"{part}.json"
        path.write_text(json.dumps(data))
        cfg[part] = str(path)  # absolute: read in place of the file beside the yaml
    with pytest.raises(ValueError, match=error):
        validate(cfg, RUN.steps, RUN.chunks_per_target)
