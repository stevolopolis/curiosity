"""policy.cem overrides the plan config's sub_planner keys for an explorer's exploration CEM alone
(_score_cem): its horizon, in env steps, becomes horizon / frameskip model steps, and var_scale
reaches the CEM; with no override, each CEM is the plan config's. A key the sub_planner lacks, or
a horizon off the frameskip grid, is refused. Each explorer is built from its yaml as
online_train.py composes and instantiates it, on test_prederror_stats' tiny world model on the
CPU.

usage (repo root, ts env, CPU): python -m pytest tests
"""

from pathlib import Path

import hydra
import pytest
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir

from online.explorers.curiosity import _ScoreCEM, _score_cem
from tests.test_contact_warmup import _preprocessor
from tests.test_prederror_stats import FRAMESKIP, _wm

CONF = Path(__file__).resolve().parents[1] / "conf"
EXPLORERS = ["prederror", "disagree_wm_lr", "novelty_kth", "empowerment"]


def _explorer(name, *overrides):
    """The explorer name, from conf/online/policy/<name>.yaml under the overrides, as
    online_train.py builds it."""
    with initialize_config_dir(str(CONF / "online"), version_base=None):
        cfg = compose("train", [f"policy={name}", *overrides])
    wm = _wm()
    wm.predictor.pos_embedding = nn.Parameter(torch.zeros(1))  # give _random_init the one it draws
    return hydra.utils.instantiate(cfg.policy, wm=wm, preprocessor=_preprocessor(),
                                   frameskip=FRAMESKIP, action_dim=2 * FRAMESKIP, seed=0)


@pytest.mark.parametrize("name", EXPLORERS)
def test_the_override_reaches_each_explorers_cem(name):
    plain = _explorer(name).cem
    cem = _explorer(name, "+policy.cem.horizon=100", "+policy.cem.var_scale=4").cem
    assert (plain.horizon, plain.var_scale) == (5, 1)  # keep the plan config's: 25 env steps
    assert (cem.horizon, cem.var_scale) == (20, 4)
    rest = ("num_samples", "topk", "opt_steps")
    assert [getattr(cem, k) for k in rest] == [getattr(plain, k) for k in rest] == [200, 30, 10]


@pytest.mark.parametrize("cem, error", [({"horizon": 102}, ValueError),
                                        ({"horizons": 100}, KeyError)])
def test_an_unknown_key_or_an_off_grid_horizon_is_refused(cem, error):
    with pytest.raises(error, match="policy.cem"):
        _score_cem(_ScoreCEM, _wm(), _preprocessor(), FRAMESKIP, 2 * FRAMESKIP,
                   "adajepa_plan_cem_pushobj.yaml", cem, 1, score_fn=None)
