"""The trajectory (record_trajectory, online/trajectory.py) leaves the run alone, holds what CEM
scored and returned and what the env did, and replays bit for bit.
- Training: online_train.py on the CPU with a tiny world model (this file run as a script):
  - prederror in a never-reset square world under the sweep's 50 px cap, recorded or not: the
    stream, update and held-out rows are equal; each planned row's plan path starts from its
    states[0], and its first model step is the path the agent took;
  - contact play in square_circle_kick (kicks; never reset, and per task) and in square_growing
    (three grows): the loader's stream.jsonl conversion equals the rows written.
- The CEM log: the scores are minus the losses CEM ranked, the plan the one it returned, and each
  candidate's positions its own agent's, per goal, with the goals split over two rollout batches
  and one goal not planned, as the eval replans.
- The eval: a recorded eval scores every goal as the unrecorded one does, bit for bit; each
  goal's rows stop at its success replan, where reached agrees with its success; each row's plan
  path starts from its states[0], the first replan's after prepare's physics step (the starts
  move).
- Each training run and the eval replay from their starts, prepare(seed, start), bit for bit.
The world model is a tiny VWorldModel on the CPU (a linear encoder of the frame pooled to 8 x 8,
a frame-causal linear predictor), in eval mode as the loop runs it.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import gym
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

import plan
from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD
from env.pusht.pusht_wrapper import PushTWrapper
from env.venv import SubprocVectorEnv
from models.proprio import ProprioceptiveEmbedding
from models.visual_world_model import VWorldModel
from online.environment import stage_world
from online.policies import _agent_path, put_back
from online.success import make_workspace, success_eval
from online.trajectory import CEMRecorder, _from_stream, load, stack
from online_train import _change
from planning.cem import CEMPlanner
from preprocessor import Preprocessor

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "conf"
FRAMESKIP, SIDE, EMB = 5, 8, 8  # env steps per chunk; pooled frame side, px; visual token dims
MAX_ITER = 6  # the eval's replans
WORLD = {"objects": [{"shape": "square"}]}
TOL = 1e-3  # px: float32 round-off of the env's states
MODEL_CFG = {  # the released model's hydra.yaml, the part online_train.py reads
    "frameskip": FRAMESKIP,
    "num_action_repeat": 1,
    "env": {
        "name": "pushobj",
        "args": [],
        "kwargs": {"with_velocity": True, "with_target": True},
        "dataset": {"transform": {"_target_": "datasets.img_transforms.default_transform",
                                  "img_size": 224}},
    },
}
PREDERROR = ["policy=prederror", "environment=square", "steps=8", "chunks_per_target=4",
             "policy.min_replay=3", "policy.hidden=16", "max_action=50"]
CONTACT = ["policy=contact", "steps=40", "chunks_per_target=10"]
RUNS = {  # online_train.py's overrides, past ckpt_base_path, the run dir and eval/video off
    "prederror": PREDERROR,
    "prederror_plain": PREDERROR + ["record_trajectory=false"],
    "kick": CONTACT + ["environment=square_circle_kick"],
    "kick_per_task": CONTACT + ["environment=square_circle_kick", "reset=per_task"],
    "growing": CONTACT + ["environment=square_growing"],
}


class _Encoder(nn.Module):
    """One visual token per frame, linear in its pixels pooled to SIDE x SIDE."""

    name, emb_dim = "linear", EMB

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3 * SIDE * SIDE, EMB)  # heldout_losses hooks it

    def forward(self, x):
        return self.projection(F.adaptive_avg_pool2d(x, SIDE).flatten(1))[:, None]


class _Predictor(nn.Module):
    """Frame-causal, as ViTPredictor's mask makes it with one token per frame: each output reads
    the mean of the tokens up to its own."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Linear(dim, dim)

    def forward(self, x):
        return self.net(x.cumsum(dim=1) / torch.arange(1, x.shape[1] + 1)[:, None])


def _wm(*args, **kwargs):
    """A VWorldModel as online_train.py leaves it: eval mode, no gradients."""
    wm = VWorldModel(
        image_size=SIDE, num_hist=3, num_pred=1, encoder=_Encoder(),
        proprio_encoder=ProprioceptiveEmbedding(num_frames=1, in_chans=4, emb_dim=10),
        action_encoder=ProprioceptiveEmbedding(num_frames=1, in_chans=2 * FRAMESKIP, emb_dim=10),
        decoder=None, predictor=_Predictor(EMB + 20), proprio_dim=10, action_dim=10,
        concat_dim=1, num_action_repeat=1, num_proprio_repeat=1,
    )
    wm.eval()
    return wm.requires_grad_(False)


def _preprocessor():
    return Preprocessor(ACTION_MEAN, ACTION_STD, None, None, PROPRIO_MEAN, PROPRIO_STD,
                        lambda x: x)


def _plan_path(env, plan_, state, clip):
    """The plan's agent path from the agent in state, as CEMRecorder computes it."""
    a = torch.from_numpy(plan_).reshape(-1, 2).double() * ACTION_STD.double() + ACTION_MEAN
    start = torch.from_numpy(state[:2]).double(), torch.from_numpy(state[-2:]).double()
    return _agent_path(env, a, start=start, clip=clip)[1].numpy().astype(np.float32)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Each of RUNS, in parallel: its run dir."""
    tmp = tmp_path_factory.mktemp("runs")
    (tmp / "model").mkdir()
    OmegaConf.save(OmegaConf.create(MODEL_CFG), tmp / "model" / "hydra.yaml")
    env = {**os.environ, "WANDB_MODE": "disabled", "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}
    procs = {}
    for name, overrides in RUNS.items():
        with open(tmp / f"{name}.log", "w") as log:
            procs[name] = subprocess.Popen(
                [sys.executable, __file__, f"ckpt_base_path={tmp / 'model'}",
                 f"hydra.run.dir={tmp / name}", "eval.every=null", "video.every=100000",
                 *overrides],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
    for name, proc in procs.items():
        assert proc.wait() == 0, (tmp / f"{name}.log").read_text()[-3000:]
    return {name: tmp / name for name in RUNS}


def _eval(pairs, record):
    """success_eval over the pairs in the square world: frozen MPC, MAX_ITER replans, CEM's draws
    from seed 100, as online_eval.py builds it."""
    plan_ = OmegaConf.merge(OmegaConf.load(CONF / "adajepa_plan_cem_pushobj.yaml"),
                            {"planner": OmegaConf.load(CONF / "online" / "eval.yaml").planner},
                            {"planner": {"max_iter": MAX_ITER}})
    plan_dict = OmegaConf.to_container(plan_)
    for key in ("defaults", "hydra"):
        plan_dict.pop(key)
    torch.manual_seed(0)  # the world model's init
    dset = SimpleNamespace(action_dim=2, action_mean=ACTION_MEAN, action_std=ACTION_STD,
                           state_mean=None, state_std=None, proprio_mean=PROPRIO_MEAN,
                           proprio_std=PROPRIO_STD, transform=lambda x: x)
    model_cfg = SimpleNamespace(env=SimpleNamespace(name="pusht"), frameskip=FRAMESKIP)
    envs = SubprocVectorEnv([lambda: PushTWrapper(with_velocity=True) for _ in pairs])
    try:
        ws = make_workspace(plan_dict, _wm(), dset, envs, model_cfg, pairs, WORLD, seed=100)
        return success_eval(ws, 100, record)
    finally:
        envs.close()


@pytest.fixture(scope="module")
def evals():
    """8 moving starts around one goal, the block where it stands: the pairs, then the
    recorded eval's (result, rows) and the unrecorded one's."""
    goal = [120.0, 120.0, 256.0, 256.0, 0.0, 0.0, 0.0]
    pairs = [{"start": [120 + d * np.cos(a), 120 + d * np.sin(a), 256, 256, 0, 60, -40],
              "goal": goal} for d in (21, 30) for a in np.arange(4) * np.pi / 2]
    return pairs, _eval(pairs, True), _eval(pairs, False)


def _replay(rows, env, worlds, per_task, curriculum=()):
    """Replay the rows in env: prepare(seed, start) at the first row and, per task, at each
    episode's; each row's actions, with put_back after each env step in a never-reset world; a
    curriculum change at its stage's first row (online_train._change). Checks every state."""
    for k, stage in enumerate(rows["stage"].tolist()):
        new = k == 0 or rows["episode"][k] != rows["episode"][k - 1]
        if new and (per_task or k == 0):
            env.update_env(worlds[stage])
            env.prepare(int(rows["seed"][k]), rows["start"][k])
        elif new and stage != rows["stage"][k - 1]:  # the change lands at its task's start
            change = curriculum[stage - 1]
            _change(env, change, worlds[stage]["objects"][change.object], 0)
        assert np.array_equal(env._get_obs(), rows["states"][k, 0]), k
        for action, state in zip(rows["actions"][k], rows["states"][k, 1:]):
            env.step(action)
            if not per_task:
                put_back(env)
            assert np.array_equal(env._get_obs(), state), k


def test_recording_leaves_training_alone(runs):
    rec, plain = runs["prederror"], runs["prederror_plain"]
    for name in ("stream.jsonl", "updates.jsonl", "heldout.jsonl"):
        assert (rec / name).read_text() == (plain / name).read_text(), name
    assert not (plain / "trajectory").exists()
    log = load(rec)
    assert log["step"].tolist() == list(range(1, 9))
    assert log["planned"].tolist() == [False] * 3 + [True] * 5  # min_replay draws, then CEM
    assert log["cem_pos"].shape == (5, 10, 200, 5, 2)
    env = PushTWrapper()
    for j, k in enumerate(np.flatnonzero(log["planned"])):
        path = log["cem_plan_path"][j]
        assert np.array_equal(path, _plan_path(env, log["cem_plan"][j], log["states"][k, 0], True))
        assert np.abs(path[:FRAMESKIP] - log["states"][k, 1:, :2]).max() < TOL  # as executed


class _WM(nn.Module):
    """The frames as their latents."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def encode_obs(self, obs):
        return obs


class _ScoringCEM(CEMPlanner):
    """CEM that rewards each sample's summed squared normalized action, keeping each batch it
    scores: its goals, samples and losses."""

    def __init__(self, **kwargs):
        super().__init__(objective_fn=None, **kwargs)
        self.batches = []

    def _rollout_loss(self, z_obs_0, z_obs_g, action, g, step):
        loss = -(action**2).sum(dim=(-1, -2))
        self.batches.append((g.clone(), action.clone(), loss.clone()))
        return loss


def test_the_log_holds_what_cem_scored_and_returned():
    preprocessor = _preprocessor()
    cem = _ScoringCEM(
        horizon=5, topk=30, num_samples=200, var_scale=1, opt_steps=10, eval_every=-1, wm=_WM(),
        action_dim=2 * FRAMESKIP, preprocessor=SimpleNamespace(transform_obs=lambda obs: obs),
        evaluator=None, wandb_run=SimpleNamespace(log=lambda *a, **k: None), log_filename=None,
        rollout_batch=400,  # two goals per batch: goals 0 and 2, then 3
    )
    env = SimpleNamespace(sim_hz=100, control_hz=10, k_p=100, k_v=20, action_scale=100)
    position = np.array([[100.0, 200.0], [0.0, 0.0], [480.0, 30.0], [256.0, 256.0]])
    velocity = np.array([[0.0, 0.0], [0.0, 0.0], [90.0, -40.0], [-10.0, 5.0]])
    proprio = np.concatenate([position, velocity], axis=1)
    cem.recorder = CEMRecorder(env, preprocessor, FRAMESKIP, lambda: (7, proprio), clip=False)
    obs = {"visual": torch.zeros(4, 1, 1)}
    torch.manual_seed(0)
    plan_, _ = cem.plan(obs_0=obs, obs_g=obs, active=np.array([True, False, True, True]))
    log = stack(cem.recorder.pop())
    assert log["goal"].tolist() == [0, 2, 3] and log["step"].tolist() == [7, 7, 7]
    for k, goal in enumerate(log["goal"]):
        scored = [(a[g == goal][0], loss[g == goal][0]) for g, a, loss in cem.batches
                  if (g == goal).any()]
        action = torch.stack([a for a, _ in scored])  # (iters, samples, T, action dim)
        assert np.array_equal(log["cem_score"][k], -torch.stack([s for _, s in scored]).numpy())
        assert np.array_equal(log["cem_plan"][k], plan_[goal].numpy())
        env_a = action.reshape(10, 200, -1, 2).double() * ACTION_STD.double() + ACTION_MEAN
        start = torch.tensor(position[goal]), torch.tensor(velocity[goal])
        _, path = _agent_path(env, env_a, start=start, clip=False)
        ends = slice(FRAMESKIP - 1, None, FRAMESKIP)
        assert np.array_equal(log["cem_pos"][k], path[..., ends, :].numpy().astype(np.float16))


def test_a_recorded_eval_scores_as_the_unrecorded_one(evals):
    pairs, (result, rows), (plain, none) = evals
    assert result == plain and none is None
    successes = result["successes"]
    assert any(successes) and not all(successes)
    assert rows["planned"].all()
    env = PushTWrapper()
    for g, pair in enumerate(pairs):
        k = np.flatnonzero(rows["episode"] == g)
        assert rows["step"][k].tolist() == list(range(len(k)))  # its replans, in order
        assert rows["reached"][k].tolist() == [False] * (len(k) - 1) + [successes[g]]
        assert successes[g] or len(k) == MAX_ITER  # a failure plans every replan
        assert np.array_equal(rows["states"][k[-1], -1], np.float32(result["final_states"][g]))
        assert (rows["start"][k] == np.float32(pair["start"])).all()
        assert (rows["seed"][k] == 100 * g + 1).all()  # plan.py's eval seeds
        for i in k:  # the plan path from the agent in states[0], as executed
            path = rows["cem_plan_path"][i]
            assert np.array_equal(path, _plan_path(env, rows["cem_plan"][i], rows["states"][i, 0],
                                                   False))
            assert np.abs(path[:FRAMESKIP] - rows["states"][i, 1:, :2]).max() < TOL


@pytest.mark.parametrize("name", ["kick", "kick_per_task", "growing"])
def test_the_stream_converts_to_the_rows_written(runs, name):
    written, converted = load(runs[name]), _from_stream(runs[name])
    assert not written["planned"].any()  # contact play: no cem_*
    assert sorted(converted) == sorted(set(written) - {"planned"})
    for key, value in converted.items():
        assert value.dtype == written[key].dtype and np.array_equal(value, written[key]), key
    assert written["contacts"].any()
    if name.startswith("kick"):
        assert (written["kicks"][..., 1] > 0).any()
    else:
        assert set(written["stage"].tolist()) == {0, 1, 2, 3}


@pytest.mark.parametrize("name", ["kick", "kick_per_task", "growing", "prederror", "eval"])
def test_a_trajectory_replays_from_its_starts(request, name):
    if name == "eval":
        _, (_, rows), _ = request.getfixturevalue("evals")
        rows = {**rows, "stage": np.zeros(len(rows["step"]), int)}  # online_eval.py adds it
        _replay(rows, PushTWrapper(with_velocity=True), [WORLD], per_task=True)
        return
    run = request.getfixturevalue("runs")[name]
    model_cfg = OmegaConf.load(run / "hydra.yaml")
    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    env = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs).unwrapped
    worlds = [stage_world(cfg.environment, s) for s in range(len(cfg.environment.curriculum) + 1)]
    _replay(load(run), env, worlds, cfg.reset == "per_task", cfg.environment.curriculum)


if __name__ == "__main__":  # online_train.py with the tiny world model, as the runs fixture runs it
    plan.load_model = _wm
    sys.argv[0] = str(ROOT / "online_train.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
