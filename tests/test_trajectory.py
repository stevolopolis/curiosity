"""The run's logs (online/trajectory.py) hold what the run did, leave it alone and replay bit for
bit.
- Training: online_train.py on the CPU with a tiny world model (this file run as a script), each
  run probed (PROBE): its wandb rows, put_back's shifts and prederror's estimates as they came:
  - prederror after a 3-step contact warm-up in a never-reset square world under the sweep's
    50 px cap, recorded or not: the rows but cem_*, the held-out files and the checkpoints are
    equal; each planned row's plan path starts from its states[0], and its first model step is
    the path the agent took; the head's estimate of a transition sits on its own row, the
    warm-up's too; wandb holds the SPEC's keys alone; no row holds a score map (cem_score_map),
    none being a probe row;
  - contact play in square_circle_kick (kicks; never reset, where it puts the circle back once,
    and per task) and in square_growing (three grows): every column in its dtype and shape;
    put_backs are put_back's shifts;
  - prederror with a checkpoint every step, its lrs raised: each row's latents (z_visual,
    z_proprio) are its frames encoded by the checkpoint before its step, the model the row ran
    under, in float16, not by its step's own, after the update;
  - prederror and novelty_urlb, each with probe rows at steps 4 and 8 (probe.every 4, rows 1)
    and without: every field of the run without them is the same, but mapped, and so are its
    held-out files and checkpoints; the probe rows after the warm-up alone hold a score map,
    and with it the true map, NaN where the map is, and the candidates extended to 20 model
    steps, whose first 5 steps' scores sum to cem_score and whose positions are cem_pos; each
    planned row holds its first step's predicted and real score; cem.yaml holds the CEM's
    settings.
- The CEM log: the scores are minus the losses CEM ranked, the plan the one it returned, and each
  candidate's positions its own agent's, per goal, with the goals split over two rollout batches
  and one goal not planned, as the eval replans.
- The eval: a recorded eval scores every goal as the unrecorded one does, bit for bit, with the
  same rows but cem_*; each goal's rows stop at its success replan, where reached agrees with its
  success; each row's plan path starts from its states[0], the first replan's after prepare's
  physics step (the starts move); the success file holds it all. Over three goals, each state's
  and the goal's latents (z_*) are the replayed frame's and the goal frame's encodings rounded
  to float16, and recompute goal_latent_dist within their round-off.
- Each training run and the eval replay from their starts, prepare(seed, start), bit for bit:
  states, contacts, kicks and put_backs.
- The held-out file: each row holds its own window's terms; its per-stage means are the old
  heldout.jsonl's (each segment's mean, then the segments'), from its rows or, in a file
  converted without rows, from its stage_<term> fields; it takes no other file field.
- An eval variant's objective and planner reach the eval: under alpha 0 and a 2-step CEM
  horizon, CEM plans 2 model steps and goal_latent_dist is the visual term alone.
The world model is a tiny VWorldModel on the CPU (a linear encoder of the frame pooled to 8 x 8,
a frame-causal linear predictor, the release's straightening term), in eval mode as the loop
runs it.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import atexit
import copy
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace

import gym
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

import online_eval
import plan
from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD
from env.pusht.pusht_wrapper import PushTWrapper
from env.venv import SubprocVectorEnv
from models.proprio import ProprioceptiveEmbedding
from models.visual_world_model import VWorldModel
from online.environment import ENV_DIR, put_back, stage_world
from online.explorers.base import _agent_path
from online.prediction_eval import heldout_losses, wm_losses
from online.stream import probe_segments
from online.success_eval import make_workspace, replay_goal_latent_dist, success_eval
from online.trajectory import (
    COLUMNS,
    HELDOUT_TERMS,
    LOG_Z_LOSS,
    CEMRecorder,
    add_columns,
    heldout_means,
    load,
    load_steps,
    save_config,
    save_heldout,
    save_success,
    stack,
    success_path,
)
from online.updaters import FullFinetuner, wm_windows
from online_train import _change, _observe
from plan import segments_dset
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
             "policy.warmup=3", "policy.hidden=16", "max_action=50", "eval.every=4"]
NOVELTY = ["policy=novelty_urlb"] + PREDERROR[1:5] + PREDERROR[6:]
PROBE = ["probe.every=4", "probe.rows=1"]  # probe rows at steps 4 and 8
CONTACT = ["policy=contact", "steps=40", "chunks_per_target=10", "eval.every=null"]
RUNS = {  # online_train.py's overrides, past ckpt_base_path and the run dir
    "prederror": PREDERROR,
    "prederror_plain": PREDERROR + ["record_trajectory=false"],
    "prederror_probe": PREDERROR + PROBE,
    "novelty_urlb": NOVELTY,
    "novelty_urlb_probe": NOVELTY + PROBE,
    "kick": ["policy=contact", "environment=square_circle_kick", "steps=100",
             "chunks_per_target=25", "eval.every=null"],  # puts the circle back at env step 241
    "kick_per_task": CONTACT + ["environment=square_circle_kick", "reset=per_task"],
    "growing": CONTACT + ["environment=square_growing"],
    "latents": PREDERROR + ["eval.every=1", "updater.encoder_lr=1e-2",
                            "updater.action_encoder_lr=1e-2"],  # an update moves the latents
}
PROBED = ("cem_score_map", "cem_score_map_true", "cem_pos_long",
          "cem_step_score_long")  # a probe row's alone
TRAIN_KEYS = {"step", "train/loss", "train/z_loss", "train/z_visual_loss", "train/z_proprio_loss",
              "train/curvature_loss_used_for_training", "train/grad_norm/predictor",
              "train/grad_norm/encoder", "train/weight_drift"}  # the SPEC's, per update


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
        concat_dim=1, num_action_repeat=1, num_proprio_repeat=1, straighten="cos1e-2",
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
    """Each of RUNS in turn, on the CPU (the tiny model ignores the device): its run dir and
    its probe."""
    tmp = tmp_path_factory.mktemp("runs")
    (tmp / "model").mkdir()
    OmegaConf.save(OmegaConf.create(MODEL_CFG), tmp / "model" / "hydra.yaml")
    out = {}
    for name, overrides in RUNS.items():
        env = {**os.environ, "WANDB_MODE": "disabled", "PYTHONPATH": str(ROOT),
               "CUDA_VISIBLE_DEVICES": "", "PROBE": str(tmp / f"{name}.probe.json")}
        with open(tmp / f"{name}.log", "w") as log:
            rc = subprocess.run(
                [sys.executable, __file__, f"ckpt_base_path={tmp / 'model'}",
                 f"hydra.run.dir={tmp / name}", *overrides],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            ).returncode
        assert rc == 0, (tmp / f"{name}.log").read_text()[-3000:]
        out[name] = (tmp / name, json.loads((tmp / f"{name}.probe.json").read_text()))
    return out


@contextmanager
def _workspace(pairs, **settings):
    """The eval's workspace over the pairs in the square world, as online_eval.py builds it
    (_plan_dict; settings over eval.yaml's): frozen MPC, MAX_ITER replans, CEM's draws from seed
    100; the tiny model from seed 0."""
    plan_dict = online_eval._plan_dict(OmegaConf.merge(
        OmegaConf.load(CONF / "online" / "eval.yaml"), {"planner": {"max_iter": MAX_ITER}},
        settings))
    torch.manual_seed(0)  # the world model's init
    dset = SimpleNamespace(action_dim=2, action_mean=ACTION_MEAN, action_std=ACTION_STD,
                           state_mean=None, state_std=None, proprio_mean=PROPRIO_MEAN,
                           proprio_std=PROPRIO_STD, transform=lambda x: x)
    model_cfg = SimpleNamespace(env=SimpleNamespace(name="pusht"), frameskip=FRAMESKIP)
    envs = SubprocVectorEnv([lambda: PushTWrapper(with_velocity=True) for _ in pairs])
    try:
        yield make_workspace(plan_dict, _wm(), dset, envs, model_cfg, pairs, WORLD, seed=100)
    finally:
        envs.close()


def _eval(pairs, record):
    """success_eval over the pairs (_workspace's)."""
    with _workspace(pairs) as ws:
        return success_eval(ws, 100, record)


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
    curriculum change at its stage's first row (online_train._change). Checks every state and,
    where the rows hold them, each env step's contacts, kicks and put-backs. Returns each row's
    frames, the observations the loop keeps, one per state."""
    frames = []
    for k, stage in enumerate(rows["stage"].tolist()):
        new = k == 0 or rows["episode"][k] != rows["episode"][k - 1]
        if new and (per_task or k == 0):
            env.update_env(worlds[stage])
            obs, _ = env.prepare(int(rows["seed"][k]), rows["start"][k])
        elif new and stage != rows["stage"][k - 1]:  # the change lands at its task's start
            change = curriculum[stage - 1]
            _change(env, change, worlds[stage]["objects"][change.object])
            obs, _ = _observe(env)
        assert np.array_equal(env._get_obs(), rows["states"][k, 0]), k
        frames.append([obs])
        for e, (action, state) in enumerate(zip(rows["actions"][k], rows["states"][k, 1:])):
            obs, _, _, info = env.step(action)
            shifts = [] if per_task else put_back(env)
            moved = np.zeros((len(env.blocks), 2), np.float32)
            for i, shift in shifts:
                moved[i] += shift
            if shifts:  # the loop observes the env after the put-back
                obs, _ = _observe(env)
            frames[-1].append(obs)
            assert np.array_equal(env._get_obs(), state), k
            if "contacts" in rows:
                assert np.array_equal(info["contacts"], rows["contacts"][k, e], equal_nan=True), k
                assert np.array_equal(info["kicks"].astype(np.float32), rows["kicks"][k, e]), k
                assert np.array_equal(moved, rows["put_backs"][k, e]), k
    return frames


def _normalized(actions):
    """Env actions (frameskip, 2) -> the model action, (frameskip * 2,), as model_segment makes
    it."""
    return ((torch.from_numpy(actions) - ACTION_MEAN) / ACTION_STD).flatten().numpy()


def _same_models(rec, plain):
    """The two runs' held-out files and checkpoints, at steps 0, 4 and 8, are equal."""
    for step in (0, 4, 8):
        for key, value in load(plain / "heldout" / f"step{step}.npz").items():
            assert np.array_equal(value, load(rec / "heldout" / f"step{step}.npz")[key],
                                  equal_nan=True), (step, key)
        weights = [torch.load(run / "checkpoints" / f"model_step{step}.pth", weights_only=False)
                   for run in (rec, plain)]
        for module in ("encoder", "predictor", "action_encoder", "proprio_encoder"):
            a, b = (w[module].state_dict() for w in weights)
            assert all(torch.equal(a[k], b[k]) for k in a), (step, module)


def test_recording_leaves_training_alone(runs):
    (rec, _), (plain, _) = runs["prederror"], runs["prederror_plain"]
    log, bare = load(rec), load(plain)
    assert sorted(bare) == sorted(k for k in log if not k.startswith("cem_"))
    for key, value in bare.items():
        assert np.array_equal(value, log[key], equal_nan=True), key
    _same_models(rec, plain)
    assert log["step"].tolist() == list(range(1, 9))
    assert log["planned"].tolist() == [False] * 3 + [True] * 5  # contact warm-up, then CEM
    assert log["cem_pos"].shape == (5, 10, 200, 5, 2)
    assert set(log["cem_objective"].tolist()) == {"policy/prederror"}
    env = PushTWrapper()
    for j, k in enumerate(np.flatnonzero(log["planned"])):
        path = log["cem_plan_path"][j]
        assert np.array_equal(path, _plan_path(env, log["cem_plan"][j], log["states"][k, 0], True))
        assert np.abs(path[:FRAMESKIP] - log["states"][k, 1:, :2]).max() < TOL  # as executed


@pytest.mark.parametrize("name", ["prederror", "novelty_urlb"])
def test_the_probe_rows_alone_hold_score_maps(runs, name):
    """A run without probe rows holds no score map; with them, its probe rows after the warm-up
    (steps 4 and 8) each hold one, the last of its probe rows: (40, 40) float16, NaN on the
    frame's outer cells, which the agent cannot reach, finite on most, a map of its own per row."""
    assert "cem_score_map" not in load(runs[name][0])
    log = load(runs[f"{name}_probe"][0])
    maps, mapped = log["cem_score_map"], np.flatnonzero(log["mapped"])
    assert maps.shape == (2, 40, 40) and maps.dtype == np.float16
    assert mapped[len(mapped) - len(maps):].tolist() == [3, 7]
    assert np.isnan(maps[:, [0, -1]]).all() and np.isnan(maps[:, :, [0, -1]]).all()
    assert (np.isfinite(maps).sum(axis=(1, 2)) > 1000).all()
    assert not np.array_equal(maps[0], maps[1], equal_nan=True)


@pytest.mark.parametrize("name", ["prederror", "novelty_urlb"])
def test_probe_rows_leave_training_alone(runs, name):
    (plain, _), (probed, _) = runs[name], runs[f"{name}_probe"]
    log, base = load(probed), load(plain)
    assert log["mapped"].tolist() == [step % 4 == 0 for step in range(1, 9)]
    assert not base["mapped"].any()
    assert sorted(log) == sorted([*base, *PROBED])
    for key, value in base.items():
        if key != "mapped":  # the strings (cem_objective) compare without equal_nan
            assert np.array_equal(value, log[key], equal_nan=value.dtype.kind == "f"), key
    _same_models(probed, plain)


@pytest.mark.parametrize("name", ["prederror_probe", "novelty_urlb_probe"])
def test_a_probe_row_holds_its_true_map_and_long_candidates(runs, name):
    run, _ = runs[name]
    log = load(run)
    planned = np.flatnonzero(log["planned"])
    assert planned.tolist() == list(range(3, 8))  # past the 3-step warm-up
    probe = log["mapped"][planned]  # the probe rows among the planned rows (steps 4 and 8)
    true, maps = log["cem_score_map_true"], log["cem_score_map"]  # both on the probe rows alone
    assert true.shape == maps.shape == (2, 40, 40) and true.dtype == np.float16
    assert np.array_equal(np.isnan(true), np.isnan(maps))
    assert (np.isfinite(true).sum(axis=(1, 2)) > 1000).all()
    assert not np.array_equal(true, maps, equal_nan=True)  # the model is not perfect
    pos, steps = log["cem_pos_long"], log["cem_step_score_long"]
    assert pos.shape == (2, 10, 200, 20, 2) and steps.shape == (2, 10, 200, 20)
    assert pos.dtype == steps.dtype == np.float16
    assert np.array_equal(pos[..., :5, :], log["cem_pos"][probe])  # the candidates' own steps
    head = steps[..., :5].astype(np.float64).sum(-1)
    assert np.allclose(head, log["cem_score"][probe], rtol=1e-2, atol=2e-2)
    assert np.isfinite(steps).all() and np.abs(steps[..., 5:]).max() > 0
    for key in ("cem_score_first", "cem_score_first_true"):
        assert log[key].shape == (5,) and log[key].dtype == np.float32
        assert np.isfinite(log[key]).all(), key
    assert OmegaConf.to_container(OmegaConf.load(run / "cem.yaml")) == {
        "horizon": 5, "var_scale": 1, "num_samples": 200, "topk": 30, "opt_steps": 10,
        "reuse_actions": True}


def test_the_head_estimate_sits_on_its_own_row(runs):
    """Each estimate prederror's head made is on the row whose action its transition took, the
    warm-up's rows included; the last row, whose transition no training reached, holds NaN."""
    run, probe = runs["prederror"]
    log = load(run)
    estimates = log[LOG_Z_LOSS]
    made = np.flatnonzero(np.isfinite(estimates))
    assert made.tolist() == list(range(7)) and np.isnan(estimates[7])
    assert len(probe["estimates"]) == len(made)  # a training at every chunk start past the first
    for k, (action, estimate) in zip(made, probe["estimates"]):
        assert estimates[k] == np.float32(estimate), k
        assert np.allclose(action, _normalized(log["actions"][k]), atol=1e-6), k


def test_wandb_logs_the_spec_keys_alone(runs):
    """Per update, the train/* terms and prederror's head loss; per held-out file, each term and
    the latents' statistics of the stage."""
    _, probe = runs["prederror"]
    held = {"step"} | {f"heldout/stage0/{k}" for k in
                       ("z_loss", "z_visual_loss", "z_proprio_loss",
                        "curvature_loss_used_for_training", "loss", "latent_std",
                        "latent_erank")}
    rows = [set(keys) for keys in probe["wandb"]]
    assert rows.count(held) == 3  # steps 0, 4 and 8
    trained = [r for r in rows if r != held]
    assert all(r <= TRAIN_KEYS | {"policy/prederror/head_loss"} for r in trained)
    assert sum(TRAIN_KEYS <= r for r in trained) >= 4  # updates, once the buffer holds a window
    assert sum("policy/prederror/head_loss" in r for r in trained) == 7  # each training's
    _, probe = runs["kick"]  # contact: no policy keys
    assert all(set(r) <= TRAIN_KEYS for r in probe["wandb"][1:])


@pytest.mark.parametrize("name", ["prederror", "kick", "kick_per_task", "growing"])
def test_every_column_in_its_dtype_and_shape(runs, name):
    run, _ = runs[name]
    log = load(run)
    n = len(log["step"])
    objects = len(OmegaConf.load(run / ".hydra" / "config.yaml").environment.setup.objects)
    d = 4 + 3 * objects
    shapes = {"episode": (), "step": (), "stage": (), "states": (FRAMESKIP + 1, d),
              "actions": (FRAMESKIP, 2), "goal": (d,), "start": (d,), "seed": (), "pair": (),
              "reached": (), "planned": (), "mapped": (),
              "contacts": (FRAMESKIP, objects + 2, objects + 2, 2),
              "kicks": (FRAMESKIP, objects, 2), "put_backs": (FRAMESKIP, objects, 2),
              "z_visual": (FRAMESKIP + 1, EMB), "z_proprio": (FRAMESKIP + 1, 10)}
    if name == "prederror":
        shapes[LOG_Z_LOSS] = ()
    else:  # contact: no CEM field
        assert not [k for k in log if k.startswith("cem_")]
    assert sorted(k for k in log if not k.startswith("cem_")) == sorted(shapes)
    for key, shape in shapes.items():
        assert log[key].shape == (n, *shape) and log[key].dtype == COLUMNS["trajectory"][key], key
    contacts = log["contacts"]
    assert np.array_equal(contacts, contacts.swapaxes(2, 3), equal_nan=True)  # symmetric
    assert np.isnan(contacts[:, :, range(objects + 2), range(objects + 2)]).all()  # diagonal
    assert [f.name for f in sorted((run / "trajectory").iterdir())] == [f"steps1-{n}.npz"]
    held = load(run / "heldout" / "step0.npz")
    stages = sorted(set(held["stage"].tolist()))
    assert held["latent_std"].shape == held["latent_erank"].shape == (len(stages),)
    assert held["states"].shape[1:] == (FRAMESKIP + 1, d)
    assert np.isnan(held["z_loss"][held["step"] < 2]).all()  # no window ends there
    assert np.isfinite(held["z_loss"][held["step"] >= 2]).all()


def test_put_backs_are_the_shifts_put_back_gave(runs):
    """The kick run puts the circle back: each env step's put_backs are the shifts put_back
    returned at that env step, summed per object."""
    run, probe = runs["kick"]
    put_backs = load(run)["put_backs"].reshape(-1, 2, 2)  # per env step
    shifts = np.zeros_like(put_backs)
    assert len(probe["put_back"]) == len(put_backs)  # a call per env step
    for e, moved in enumerate(probe["put_back"]):
        for i, shift in moved:
            shifts[e, i] += shift
    assert np.abs(shifts).max() > 0  # put back at least once
    assert np.array_equal(put_backs, shifts)


def _encode(wm, preprocessor, frames):
    """The frames (the env's observations) encoded alone by wm, as CEM encodes its start frame:
    z_visual (frames, EMB) and z_proprio (frames, 10) float32."""
    obs = {k: np.stack([f[k] for f in frames])[:, None] for k in ("visual", "proprio")}
    with torch.no_grad():
        z = wm.encode_obs(preprocessor.transform_obs(obs))
    return {"z_visual": z["visual"][:, 0, 0].numpy(), "z_proprio": z["proprio"][:, 0].numpy()}


def _encoded(run, step, preprocessor, frames):
    """_encode's latents of the frames by the run's checkpoint at step, in float16."""
    modules = torch.load(run / "checkpoints" / f"model_step{step}.pth", weights_only=False)
    wm = _wm()
    wm.encoder, wm.proprio_encoder = modules["encoder"], modules["proprio_encoder"]
    return {k: v.astype(np.float16) for k, v in _encode(wm, preprocessor, frames).items()}


def test_a_training_row_holds_its_frames_latents_before_its_update(runs):
    """Each row's z_visual and z_proprio are its frames (the replay's, one per state) encoded by
    the checkpoint of the step before, the model the row ran under, bit for bit in float16; the
    checkpoint of its own step, after its update, encodes them otherwise at every updated step
    (the run's lrs are raised so that one update moves the float16 latents)."""
    run, _ = runs["latents"]
    log = load(run)
    model_cfg = OmegaConf.load(run / "hydra.yaml")
    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    env = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs).unwrapped
    frames = _replay(log, env, [stage_world(cfg.environment, 0)], per_task=False)
    dset = segments_dset(model_cfg)
    preprocessor = Preprocessor(dset.action_mean, dset.action_std, dset.state_mean,
                                dset.state_std, dset.proprio_mean, dset.proprio_std,
                                dset.transform)  # online_train.py's
    moved = []
    for k, step in enumerate(log["step"].tolist()):
        before, after = (_encoded(run, s, preprocessor, frames[k]) for s in (step - 1, step))
        for key, value in before.items():
            assert log[key][k].dtype == np.float16 and np.array_equal(log[key][k], value), step
        moved.append(any(not np.array_equal(after[key], before[key]) for key in before))
    assert sum(moved) >= 4, moved  # the updates, once the buffer holds a window


@pytest.fixture(scope="module")
def segments():
    """square's first 3 held-out segments, replayed as online_train.py replays them
    (probe_segments' stage0)."""
    dset = segments_dset(OmegaConf.create(MODEL_CFG))
    preprocessor = Preprocessor(dset.action_mean, dset.action_std, dset.state_mean,
                                dset.state_std, dset.proprio_mean, dset.proprio_std,
                                dset.transform)
    held = json.loads((ENV_DIR / "square.heldout.json").read_text())
    held = {"stages": [{"segments": held["stages"][0]["segments"][:3]}]}
    return probe_segments(PushTWrapper(with_velocity=True), preprocessor, FRAMESKIP, held,
                          [WORLD])


def test_a_heldout_row_holds_its_windows_terms(segments):
    """Each held-out row holds wm_losses' terms on its own window, the num_hist + num_pred = 4
    frames that end at its end frame; a segment's first two rows, which end before a window fits,
    NaN; a segment's rows' mean of a term is wm_losses' on the whole segment, its windows batched,
    the value the run's held-out record held before."""
    torch.manual_seed(0)  # the world model's init
    trainer = FullFinetuner(_wm(), predictor_lr=0, encoder_lr=0, action_encoder_lr=0)
    table = stack(heldout_losses(trainer, segments)[0])
    obs_seqs, act_seqs, _, _ = segments["stage0"]
    for i, (obs, act) in enumerate(zip(obs_seqs, act_seqs)):
        k = np.flatnonzero(table["episode"] == i)
        assert table["step"][k].tolist() == list(range(act.shape[1]))
        whole = wm_losses(trainer, obs, act)
        assert sorted(whole) == sorted(HELDOUT_TERMS)
        for term, value in whole.items():
            assert np.isnan(table[term][k[:2]]).all(), term
            assert np.isclose(np.mean(table[term][k[2:]], dtype=np.float64), value, rtol=1e-5)
        for j in k[2:]:  # frames step - 2 to step + 1, and the 3 actions between them
            t = table["step"][j]
            window = wm_losses(trainer, {key: v[:, t - 2 : t + 2] for key, v in obs.items()},
                               act[:, t - 2 : t + 1])
            assert all(table[term][j] == np.float32(window[term]) for term in whole), j
    old = [wm_losses(trainer, o, a) for o, a in zip(obs_seqs, act_seqs)]  # heldout.jsonl's
    for term, per in heldout_means(_as_saved(table)).items():
        assert per[0] == pytest.approx(np.mean([r[term] for r in old]), rel=1e-5), term


def _as_saved(table):
    """The table as the held-out file stores it: float32 terms."""
    return {k: np.asarray(v, COLUMNS["heldout"][k]) for k, v in table.items()}


def test_a_heldout_files_stage_means_are_the_old_records(tmp_path):
    """Per stage, each segment's mean over its rows with a window, then the segments' mean
    (segments of unequal rows weigh alike); a converted file's stage_<term> as stored."""
    rows = [{"stage": s, "episode": e, "z_loss": v}
            for s, segments in enumerate(([[np.nan, 0.5], [np.nan, 1.0, 2.0]], [[np.nan, 4.0]]))
            for e, values in enumerate(segments) for v in values]
    table = load(save_heldout(tmp_path / "rows.npz", rows, latent_std=[0, 0],
                              latent_erank=[1, 1]))
    assert heldout_means(table) == {"z_loss": {0: 1.0, 1: 4.0}}  # (0.5 + 1.5) / 2; pooled 7 / 6
    stored = {f"stage_{t}": [1.0, 4.0] for t in HELDOUT_TERMS}
    converted = load(save_heldout(tmp_path / "converted.npz", latent_std=[0, 0],
                                  latent_erank=[1, 1], segment_z_loss=[[0.5, 1.5], [3.0, 5.0]],
                                  **stored))
    assert heldout_means(converted) == {t: {0: 1.0, 1: 4.0} for t in HELDOUT_TERMS}
    with pytest.raises(KeyError, match="not held-out file fields"):
        save_heldout(tmp_path / "other.npz", rows, stage_z_visual=[1.0, 4.0])


def test_an_update_returns_its_forwards_terms(segments):
    """finetune returns, per step, the terms of the forward its optimizers step on (train mode),
    each the mean over the batch's segments, as the loss the optimizers take is (train/*)."""
    torch.manual_seed(0)  # the world model's init
    trainer = FullFinetuner(_wm(), predictor_lr=1e-2, encoder_lr=1e-2, action_encoder_lr=1e-2,
                            steps=2)
    obs_seqs, act_seqs = segments["stage0"][:2]
    model = copy.deepcopy(trainer.wm)
    model.train()  # as finetune's first forward finds it
    parts = [model(*wm_windows(trainer, o, a))[4] for o, a in zip(obs_seqs, act_seqs)]
    first = {k: float(torch.stack([p[k] for p in parts]).mean()) for k in parts[0]}
    steps = trainer.finetune(obs_seqs, act_seqs, merge=False)  # the segments are apart
    assert sorted(first) == sorted(HELDOUT_TERMS) and steps[0] == pytest.approx(first, rel=1e-6)
    assert steps[1]["loss"] != steps[0]["loss"]  # the second step's forward, after the first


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


def test_a_recorded_eval_scores_as_the_unrecorded_one(evals, tmp_path):
    pairs, (result, rows), (plain, bare) = evals
    assert result == plain
    table, bare = stack(rows), stack(bare)
    assert sorted(bare) == sorted(k for k in table if not k.startswith("cem_"))
    assert all(np.array_equal(v, table[k]) for k, v in bare.items())
    successes = result["success"]
    assert any(successes) and not all(successes)
    assert table["planned"].all() and len(table["cem_pos"]) == len(table["step"])
    staged = ["eval/last"] * 5 + ["eval/all"]  # the rollout's 6 frames: last while replan < 5
    assert table["cem_objective"].tolist() == [staged[r] for r in table["step"]]
    env = PushTWrapper()
    for g, pair in enumerate(pairs):
        k = np.flatnonzero(table["episode"] == g)
        assert table["step"][k].tolist() == list(range(len(k)))  # its replans, in order
        assert table["reached"][k].tolist() == [False] * (len(k) - 1) + [successes[g]]
        assert successes[g] or len(k) == MAX_ITER  # a failure plans every replan
        final = env.eval_state(table["goal"][k[-1]], table["states"][k[-1], -1])
        assert final["success"] == successes[g]
        assert np.isclose(final["margin"], result["margin"][g])  # the last row's end is scored
        assert (table["start"][k] == np.float32(pair["start"])).all()
        assert (table["seed"][k] == 100 * g + 1).all()  # plan.py's eval seeds
        for i in k:  # the plan path from the agent in states[0], as executed
            path = table["cem_plan_path"][i]
            assert np.array_equal(path, _plan_path(env, table["cem_plan"][i],
                                                   table["states"][i, 0], False))
            assert np.abs(path[:FRAMESKIP] - table["states"][i, 1:, :2]).max() < TOL
    path = save_success(success_path(tmp_path, 400), successes,
                        [{**row, "stage": 0} for row in rows], margin=result["margin"], gpu="cpu",
                        t_eval_s=1.5, ckpt_step=400, ckpt_stage=0)
    saved = load_steps(path.parent)[400]
    assert saved["success"].tolist() == successes and saved["ckpt_step"] == 400
    assert saved["gpu"] == "cpu" and saved["cem_objective"].dtype.kind == "U"
    assert all(np.array_equal(saved[k], v) for k, v in table.items())


def test_each_state_holds_its_latent_distance_to_the_goal(evals, tmp_path):
    """goal_latent_dist: per state, the planner's last objective (plan_cfg's alpha) between the
    model's encoding of the state's frame and of the goal's; a goal's first state is prepare's
    frame. Back-filled into the eval's file written without it, from a replay of its rows, it is
    the same within float32 round-off (rtol 1e-5), and every other field stays."""
    pairs, (result, rows), _ = evals
    table = stack(rows)
    dist = table["goal_latent_dist"]
    assert dist.shape == (len(rows), FRAMESKIP + 1) and dist.dtype == np.float32
    same = table["episode"][1:] == table["episode"][:-1]
    assert np.array_equal(dist[1:][same, 0], dist[:-1][same, -1])  # a row starts at the last's end
    bare = [{**{k: v for k, v in row.items() if k != "goal_latent_dist"}, "stage": 0}
            for row in rows]
    path = save_success(tmp_path / "step0.npz", result["success"], bare, margin=result["margin"],
                        ckpt_step=0, ckpt_stage=0)
    before = load(path)
    with _workspace(pairs) as ws:
        pre, alpha = ws.data_preprocessor, ws.cfg_dict["objective"]["alpha"]
        z0, zg = (ws.wm.encode_obs(pre.transform_obs(o)) for o in (ws.obs_0, ws.obs_g))
        want = (((z0["visual"] - zg["visual"]) ** 2).mean((1, 2, 3))
                + alpha * ((z0["proprio"] - zg["proprio"]) ** 2).mean((1, 2))).numpy()
        first = table["step"] == 0
        assert np.allclose(dist[first, 0], want[table["episode"][first]], rtol=1e-5, atol=0)
        add_columns(path, goal_latent_dist=replay_goal_latent_dist(ws, before))
    back = load(path)
    assert np.allclose(back.pop("goal_latent_dist"), dist, rtol=1e-5, atol=0)
    assert sorted(back) == sorted(before)
    assert all(np.array_equal(back[k], v) for k, v in before.items())


def _rounds(stored, value):
    """Where stored (float16) is value (float32) rounded to float16: within 2^-11 of it."""
    return np.abs(stored - value) <= (2**-11 + 1e-5) * np.abs(value) + 2**-24


def test_each_state_and_the_goal_hold_their_latents(tmp_path):
    """An eval of three goals of their own (the agent's goal at three spots), saved: z_visual and
    z_proprio, per state, are its frame (the replay's) encoded alone by the eval's model, and
    z_goal_visual and z_goal_proprio its goal's frame, each rounded to float16 (_rounds), which
    tells the goals apart. The planner's last objective recomputed from them (the visual MSE +
    alpha x the proprio MSE) is each state's goal_latent_dist within their round-off, each latent
    off by at most 2^-11 of itself."""
    pairs = [{"start": [x + 21, y, 256, 256, 0, 60, -40], "goal": [x, y, 256, 256, 0, 0, 0]}
             for x, y in ((120.0, 120.0), (400.0, 120.0), (120.0, 400.0))]
    with _workspace(pairs) as ws:
        result, rows = success_eval(ws, 100)
        path = save_success(tmp_path / "step0.npz", result["success"],
                            [{**row, "stage": 0} for row in rows], margin=result["margin"],
                            ckpt_step=0, ckpt_stage=0)
        table = load(path)
        frames = _replay(table, PushTWrapper(with_velocity=True), [WORLD], per_task=True)
        goals = _encode(ws.wm, ws.data_preprocessor,
                        [{k: v[g, 0] for k, v in ws.obs_g.items()} for g in range(len(pairs))])
        states = [_encode(ws.wm, ws.data_preprocessor, f) for f in frames]
    shapes = {"z_visual": (FRAMESKIP + 1, EMB), "z_proprio": (FRAMESKIP + 1, 10),
              "z_goal_visual": (EMB,), "z_goal_proprio": (10,)}
    for key, shape in shapes.items():
        assert table[key].shape == (len(rows), *shape) and table[key].dtype == np.float16, key
    for k, g in enumerate(table["episode"].tolist()):
        for key in ("z_visual", "z_proprio"):
            assert _rounds(table[key][k], states[k][key]).all(), (k, key)
            own = [_rounds(table[f"z_goal_{key[2:]}"][k], z).all() for z in goals[key]]
            assert own == [h == g for h in range(len(pairs))], (k, key)
    alpha = OmegaConf.load(CONF / "adajepa_plan_cem_pushobj.yaml").objective.alpha
    want = bound = 0
    for part, weight in (("visual", 1), ("proprio", alpha)):
        z, goal = (table[k].astype(np.float64) for k in (f"z_{part}", f"z_goal_{part}"))
        d = z - goal[:, None]
        e = 2**-11 / (1 - 2**-11) * (np.abs(z) + np.abs(goal[:, None])) + 2**-24  # d's round-off
        want = want + weight * (d**2).mean(-1)
        bound = bound + weight * (e * (2 * np.abs(d) + e)).mean(-1)
    dist = table["goal_latent_dist"]
    assert (np.abs(want - dist) <= bound + 1e-5 * dist).all()
    assert np.median(bound / dist) < 1e-2  # a bound that tells frames apart


def test_the_default_dir_takes_the_default_settings_alone():
    """Without a variant, the settings that change the result stay eval.yaml's; recording alone
    adds cem_* and may change. A recorded eval needs skip_done: its rows end at each success."""
    defaults = OmegaConf.load(Path(online_eval.__file__).parent / "conf/online/eval.yaml")
    assert online_eval._changed(OmegaConf.merge(defaults, {"record_trajectory": True})) == []
    for k, v in (("seed", 101), ("plan_cfg", "x.yaml"), ("planner", {"max_iter": 30}),
                 ("objective", {"alpha": 0})):
        assert online_eval._changed(OmegaConf.merge(defaults, {k: v})) == [k]
    ws = SimpleNamespace(planner=SimpleNamespace(n_taken_actions=1, skip_done=False))
    with pytest.raises(ValueError, match="skip_done"):
        success_eval(ws, 100, record=True)


def test_a_variant_sets_the_objective_and_the_cem_horizon(evals):
    """A variant's objective and planner, merged into plan_cfg's (online_eval.py's _plan_dict),
    reach the eval: under objective {alpha: 0} and a horizon of 10 env steps, CEM plans 2 model
    steps, the objective keeps plan_cfg's other keys, and CEM's objective of each start frame and
    each goal's first goal_latent_dist (its start frame's) are the visual MSE alone, out of reach
    of alpha 1's."""
    pairs = evals[0]
    objective = OmegaConf.to_container(
        OmegaConf.load(CONF / "adajepa_plan_cem_pushobj.yaml").objective)
    with _workspace(pairs, objective={"alpha": 0},
                    planner={"sub_planner": {"horizon": 2 * FRAMESKIP}}) as ws:
        assert ws.planner.sub_planner.horizon == 2
        assert ws.cfg_dict["objective"] == {**objective, "alpha": 0}
        pre = ws.data_preprocessor
        z0, zg = (ws.wm.encode_obs(pre.transform_obs(o)) for o in (ws.obs_0, ws.obs_g))
        cem = ws.planner.sub_planner.objective_fn(z0, zg, step=0).numpy()  # one frame: its MSE
        _, rows = success_eval(ws, 100)
    table = stack(rows)
    first = table["step"] == 0
    goals = table["episode"][first]
    visual = ((z0["visual"] - zg["visual"]) ** 2).mean((1, 2, 3)).numpy()
    proprio = ((z0["proprio"] - zg["proprio"]) ** 2).mean((1, 2)).numpy()
    for got, want, other in ((cem, visual, proprio),
                             (table["goal_latent_dist"][first, 0], visual[goals], proprio[goals])):
        assert np.allclose(got, want, rtol=1e-3, atol=0)  # allow float32 round-off
        assert not np.isclose(got, want + objective["alpha"] * other, rtol=1e-3, atol=0).any()


def test_load_steps_reads_the_step_files_alone(tmp_path):
    """<name><k>.npz in k order; an old eval's step<k>.trajectory.npz beside them is left out."""
    for k in (10000, 200):
        save_success(tmp_path / f"step{k}.npz", [True], ckpt_step=k)
    (tmp_path / "step10000.trajectory.npz").write_bytes(b"")
    assert {k: int(t["ckpt_step"]) for k, t in load_steps(tmp_path).items()} == {
        200: 200, 10000: 10000}
    assert list(load_steps(tmp_path)) == [200, 10000] and load_steps(tmp_path / "none") == {}


def test_a_dir_keeps_one_config(tmp_path):
    """An eval variant's or the oracle's settings: written, accepted again, others refused."""
    config = {"seed": 100, "planner": {"max_iter": MAX_ITER}, "world": {0: WORLD, 1: WORLD}}
    save_config(tmp_path / "config.yaml", config)
    save_config(tmp_path / "config.yaml", config)
    with pytest.raises(ValueError):
        save_config(tmp_path / "config.yaml", {**config, "seed": 101})
    assert OmegaConf.to_container(OmegaConf.load(tmp_path / "config.yaml")) == config


def test_a_variant_dir_older_than_a_setting_takes_its_default(tmp_path):
    """A variant dir written before `objective` was a setting: the eval adds to it under the
    default objective, refuses another objective or seed, and leaves its config.yaml's bytes as
    they were. The objective alone is filled in: a config.yaml that lacks a planner key or the
    seed is refused."""
    defaults = OmegaConf.load(Path(online_eval.__file__).parent / "conf/online/eval.yaml")
    old = {k: defaults[k] for k in online_eval.VARIANT_KEYS if k != "objective"}
    path = tmp_path / "config.yaml"
    save_config(path, old)
    stored = path.read_bytes()
    online_eval._save_variant(defaults, tmp_path)
    for k, v in (("objective", {"alpha": 0}), ("seed", 101)):
        with pytest.raises(ValueError, match="other settings"):
            online_eval._save_variant(OmegaConf.merge(defaults, {k: v}), tmp_path)
    assert path.read_bytes() == stored
    planner = {k: v for k, v in old["planner"].items() if k != "skip_done"}
    for lacking in ({**old, "planner": planner}, {k: v for k, v in old.items() if k != "seed"}):
        OmegaConf.save(OmegaConf.create(lacking), path)
        with pytest.raises(ValueError, match="other settings"):
            online_eval._save_variant(defaults, tmp_path)


@pytest.mark.parametrize("name", ["kick", "kick_per_task", "growing", "prederror", "eval"])
def test_a_trajectory_replays_from_its_starts(request, name):
    if name == "eval":
        _, (_, rows), _ = request.getfixturevalue("evals")
        rows = {**stack(rows), "stage": np.zeros(len(rows), int)}  # online_eval.py adds it
        _replay(rows, PushTWrapper(with_velocity=True), [WORLD], per_task=True)
        return
    run, _ = request.getfixturevalue("runs")[name]
    model_cfg = OmegaConf.load(run / "hydra.yaml")
    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    env = gym.make(model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs).unwrapped
    worlds = [stage_world(cfg.environment, s) for s in range(len(cfg.environment.curriculum) + 1)]
    _replay(load(run), env, worlds, cfg.reset == "per_task", cfg.environment.curriculum)


def _probe(path):
    """Keep, until the run exits, what the run logged to wandb, put_back's shifts at each call
    and, per prederror training, the newest transition's action and the head's estimate of it,
    as JSON at path."""
    import wandb

    import online.environment
    from online.explorers.curiosity import PredErrorPolicy

    probe = {"wandb": [], "put_back": [], "estimates": []}
    atexit.register(lambda: Path(path).write_text(json.dumps(probe)))
    real_init, real_train = wandb.init, PredErrorPolicy._train
    real_put_back = online.environment.put_back

    def init(*args, **kwargs):
        run = real_init(*args, **kwargs)
        wandb.log = lambda row, *args, **kwargs: probe["wandb"].append(sorted(row))  # init sets it
        return run

    def put_back_(env):
        shifts = real_put_back(env)
        probe["put_back"].append([(i, shift.tolist()) for i, shift in shifts])
        return shifts

    def train(self):
        action = self._store["action"][int(self._end[-1]) - 1].tolist()  # the newest's
        real_train(self)
        probe["estimates"].append((action, float(self._stats[LOG_Z_LOSS])))

    wandb.init, online.environment.put_back, PredErrorPolicy._train = init, put_back_, train


if __name__ == "__main__":  # online_train.py with the tiny world model, as the runs fixture runs it
    from tests.test_trajectory import _wm as wm  # its modules pickle into the checkpoints by name

    plan.load_model = wm
    _probe(os.environ["PROBE"])
    sys.argv[0] = str(ROOT / "online_train.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
