"""The fixtures test modules share."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from tests.test_trajectory import MODEL_CFG, ROOT, RUNS

SCRIPT = Path(__file__).parent / "test_trajectory.py"  # online_train.py with the tiny model


@pytest.fixture(scope="session")
def runs(tmp_path_factory):
    """Each of test_trajectory.py's RUNS in turn, on the CPU (the tiny model ignores the device),
    once a session: its run dir and its probe."""
    tmp = tmp_path_factory.mktemp("runs")
    (tmp / "model").mkdir()
    OmegaConf.save(OmegaConf.create(MODEL_CFG), tmp / "model" / "hydra.yaml")
    out = {}
    for name, overrides in RUNS.items():
        env = {**os.environ, "WANDB_MODE": "disabled", "PYTHONPATH": str(ROOT),
               "CUDA_VISIBLE_DEVICES": "", "PROBE": str(tmp / f"{name}.probe.json")}
        with open(tmp / f"{name}.log", "w") as log:
            rc = subprocess.run(
                [sys.executable, SCRIPT, f"ckpt_base_path={tmp / 'model'}",
                 f"hydra.run.dir={tmp / name}", *overrides],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            ).returncode
        assert rc == 0, (tmp / f"{name}.log").read_text()[-3000:]
        out[name] = (tmp / name, json.loads((tmp / f"{name}.probe.json").read_text()))
    return out
