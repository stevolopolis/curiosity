"""stream_targets past a stage's train pairs: the draw repeats them, each pass a new order, and a
run with no more targets than pairs draws as it did before repeats were allowed.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import random

from omegaconf import OmegaConf

from online.stream import stream_targets

PAIRS = 5


def _goals(stages):
    return {"stages": [{"train": [{"start": [s, i], "goal": [s, i]} for i in range(PAIRS)]}
                       for s in range(stages)]}


def _indices(goals, curriculum, steps):
    return [(s, i) for s, i, _, _ in stream_targets(goals, curriculum, steps, 20, 0)]


def test_no_repeats_draw_as_before():
    rng = random.Random(0)  # the draw before repeats: one order per stage, taken in turn
    order = rng.sample(range(PAIRS), PAIRS)
    assert [i for _, i in _indices(_goals(1), [], 20 * PAIRS)] == order


def test_each_pass_is_a_new_order_of_every_pair():
    drawn = [i for _, i in _indices(_goals(1), [], 20 * PAIRS * 3)]
    passes = [drawn[k:k + PAIRS] for k in range(0, len(drawn), PAIRS)]
    assert all(sorted(p) == list(range(PAIRS)) for p in passes)
    assert len({tuple(p) for p in passes}) > 1


def test_stages_repeat_their_own_pairs():
    curriculum = OmegaConf.create([{"at": 0.5}])
    drawn = _indices(_goals(2), curriculum, 20 * PAIRS * 4)  # 2 passes per stage
    for s in (0, 1):
        own = [i for t, i in drawn if t == s]
        assert len(own) == 2 * PAIRS and sorted(own) == sorted(list(range(PAIRS)) * 2)
