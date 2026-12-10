"""The run's logs (online/trajectory.py) hold what the run did, leave it alone and replay bit for
bit.
- Training: online_train.py on the CPU with a tiny world model (this file run as a script), each
  run probed (PROBE): its wandb rows, put_back's shifts and prederror's estimates as they came:
  - prederror in a never-reset square world under the sweep's 50 px cap, recorded or not: the
    rows but cem_*, the held-out files and the checkpoints are equal; each planned row's plan
    path starts from its states[0], and its first model step is the path the agent took; the
    head's estimate of a transition sits on its own row; each row's calibration (PR66's) is its
    transition's realized error under the weights from before the row's update, not after, and
    the mean of its visual and proprio dims'; wandb holds the SPEC's keys alone;
  - prederror_contact with head_contact_only, two chunks of each phase in turn: its rows
    alternate; the head's weights change only at contact chunks' starts, the world model's in
    updates of both phases;
  - contact play in square_circle_kick (kicks; never reset, where it puts the circle back once,
    and per task) and in square_growing (three grows): every column in its dtype and shape;
    put_backs are put_back's shifts.
- The CEM log: the scores are minus the losses CEM ranked, the plan the one it returned, and each
  candidate's positions its own agent's, per goal, with the goals split over two rollout batches
  and one goal not planned, as the eval replans.
- The eval: a recorded eval scores every goal as the unrecorded one does, bit for bit, with the
  same rows but cem_*; each goal's rows stop at its success replan, where reached agrees with its
  success; each row's plan path starts from its states[0], the first replan's after prepare's
  physics step (the starts move); the success file holds it all.
- Each training run and the eval replay from their starts, prepare(seed, start), bit for bit:
  states, contacts, kicks and put_backs.
- The held-out file: each row holds its own window's terms; its per-stage means are the old
  heldout.jsonl's (each segment's mean, then the segments'), from its rows or, in a file
  converted without rows, from its stage_<term> fields; it takes no other file field.
The world model is a tiny VWorldModel on the CPU (a linear encoder of the frame pooled to 8 x 8,
a frame-causal linear predictor, the release's straightening term), in eval mode as the loop
runs it.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import atexit
import copy
import hashlib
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
from online.environment import ENV_DIR, stage_world
from online.evals import heldout_losses, wm_losses
from online.policies import _agent_path, put_back
from online.stream import probe_segments
from online.success import make_workspace, replay_goal_latent_dist, success_eval
from online.trajectory import (
    CHUNK_STATS,
    COLUMNS,
    CONTACT_PLAY,
    HEAD_STEPS,
    HELDOUT_TERMS,
    LOG_Z_LOSS,
    CALIBRATION,
    TRANSITION_STATS,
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
from online_train import _change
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
             "policy.min_replay=3", "policy.hidden=16", "max_action=50", "eval.every=4"]
CONTACT = ["policy=contact", "steps=40", "chunks_per_target=10", "eval.every=null"]
ALTERNATING = ["policy=prederror_contact", "environment=square", "steps=12",
               "chunks_per_target=3", "policy.min_replay=3", "policy.hidden=16", "max_action=50",
               "eval.every=null", "policy.explore_chunks=2", "policy.contact_chunks=2",
               "policy.head_contact_only=true"]  # targets start at chunks 3 and 6, in contact
RUNS = {  # online_train.py's overrides, past ckpt_base_path and the run dir
    "prederror": PREDERROR,
    "prederror_plain": PREDERROR + ["record_trajectory=false"],
    "prederror_contact": ALTERNATING,
    "kick": ["policy=contact", "environment=square_circle_kick", "steps=100",
             "chunks_per_target=25", "eval.every=null"],  # puts the circle back at env step 241
    "kick_per_task": CONTACT + ["environment=square_circle_kick", "reset=per_task"],
    "growing": CONTACT + ["environment=square_growing"],
}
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
def _workspace(pairs):
    """The eval's workspace over the pairs in the square world, as online_eval.py builds it:
    frozen MPC, MAX_ITER replans, CEM's draws from seed 100; the tiny model from seed 0."""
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
    where the rows hold them, each env step's contacts, kicks and put-backs."""
    for k, stage in enumerate(rows["stage"].tolist()):
        new = k == 0 or rows["episode"][k] != rows["episode"][k - 1]
        if new and (per_task or k == 0):
            env.update_env(worlds[stage])
            env.prepare(int(rows["seed"][k]), rows["start"][k])
        elif new and stage != rows["stage"][k - 1]:  # the change lands at its task's start
            change = curriculum[stage - 1]
            _change(env, change, worlds[stage]["objects"][change.object])
        assert np.array_equal(env._get_obs(), rows["states"][k, 0]), k
        for e, (action, state) in enumerate(zip(rows["actions"][k], rows["states"][k, 1:])):
            info = env.step(action)[3]
            moved = np.zeros((len(env.blocks), 2), np.float32)
            for i, shift in [] if per_task else put_back(env):
                moved[i] += shift
            assert np.array_equal(env._get_obs(), state), k
            if "contacts" in rows:
                assert np.array_equal(info["contacts"], rows["contacts"][k, e], equal_nan=True), k
                assert np.array_equal(info["kicks"].astype(np.float32), rows["kicks"][k, e]), k
                assert np.array_equal(moved, rows["put_backs"][k, e]), k


def _normalized(actions):
    """Env actions (frameskip, 2) -> the model action, (frameskip * 2,), as model_segment makes
    it."""
    return ((torch.from_numpy(actions) - ACTION_MEAN) / ACTION_STD).flatten().numpy()


def test_recording_leaves_training_alone(runs):
    (rec, _), (plain, _) = runs["prederror"], runs["prederror_plain"]
    log, bare = load(rec), load(plain)
    assert sorted(bare) == sorted(k for k in log if not k.startswith("cem_"))
    for key, value in bare.items():
        assert np.array_equal(value, log[key], equal_nan=True), key
    for step in (0, 4, 8):
        for key, value in load(plain / "heldout" / f"step{step}.npz").items():
            assert np.array_equal(value, load(rec / "heldout" / f"step{step}.npz")[key],
                                  equal_nan=True), (step, key)
        weights = [torch.load(run / "checkpoints" / f"model_step{step}.pth", weights_only=False)
                   for run in (rec, plain)]
        for module in ("encoder", "predictor", "action_encoder", "proprio_encoder"):
            a, b = (w[module].state_dict() for w in weights)
            assert all(torch.equal(a[k], b[k]) for k in a), (step, module)
    assert log["step"].tolist() == list(range(1, 9))
    assert log["planned"].tolist() == [False] * 3 + [True] * 5  # min_replay draws, then CEM
    assert log["cem_pos"].shape == (5, 10, 200, 5, 2)
    assert set(log["cem_objective"].tolist()) == {"policy/prederror"}
    env = PushTWrapper()
    for j, k in enumerate(np.flatnonzero(log["planned"])):
        path = log["cem_plan_path"][j]
        assert np.array_equal(path, _plan_path(env, log["cem_plan"][j], log["states"][k, 0], True))
        assert np.abs(path[:FRAMESKIP] - log["states"][k, 1:, :2]).max() < TOL  # as executed


def test_the_head_estimate_sits_on_its_own_row(runs):
    """Each estimate prederror's head made is on the row whose action its transition took; the
    first row, and the last, whose transition no training reached, hold NaN."""
    run, probe = runs["prederror"]
    log = load(run)
    estimates = log[LOG_Z_LOSS]
    made = np.flatnonzero(np.isfinite(estimates))
    assert made.tolist() == list(range(7)) and np.isnan(estimates[7])
    assert len(probe["estimates"]) == len(made)  # a training at every chunk start past the first
    for k, (action, estimate) in zip(made, probe["estimates"]):
        assert estimates[k] == np.float32(estimate), k
        assert np.allclose(action, _normalized(log["actions"][k]), atol=1e-6), k


@pytest.mark.parametrize("name", ["prederror", "prederror_contact"])
def test_the_calibration_is_taken_before_the_update(runs, name):
    """Every row's calibration (no put-back here) holds its window's frames, min(num_hist, rows
    so far), and its realized log error is the world model's error on the row's transition, as
    the head's replay computes it, under the weights from before the row's update (PROBE's
    pre-update copy), and not the error after it, where the update moved it."""
    run, probe = runs[name]
    log = load(run)
    n = len(log["step"])
    assert log[CALIBRATION["frames"]].tolist() == [min(3, k + 1) for k in range(n)]
    realized = log[CALIBRATION["z_loss"]]
    pre, post = np.array(probe["pre_update"], dtype=np.float64).T  # rows 0 to n - 2
    assert len(pre) == n - 1
    assert np.allclose(realized[:-1], pre, rtol=1e-5, atol=1e-6), (realized, pre)
    moved = ~np.isclose(pre, post, rtol=1e-3, atol=0)
    assert moved.sum() >= 3  # the updates moved the error: before and after differ
    assert not np.allclose(realized[:-1][moved], post[moved], rtol=1e-4, atol=0)
    assert np.isfinite(realized[-1])  # the last row's, which no later training reaches


def test_the_realized_error_is_the_mean_of_its_parts(runs):
    """Each realized log error is the log of the mean of its EMB visual dims' and its 10 proprio
    dims' squared errors, which its parts hold."""
    log = load(runs["prederror"][0])
    total, visual, proprio = (np.exp(log[CALIBRATION[t]].astype(np.float64))
                              for t in ("z_loss", "z_visual_loss", "z_proprio_loss"))
    assert np.isfinite(total).all()
    assert np.allclose(total * (EMB + 10), visual * EMB + proprio * 10, rtol=1e-4)
    assert not np.allclose(visual, proprio)  # the split is not a copy


def test_contact_phases_alone_train_the_head(runs):
    """prederror_contact, head_contact_only, explore_chunks = contact_chunks = 2: the rows
    alternate, from two rows of the policy's own play; the head takes its steps at every contact
    chunk's start past the first row, and at no other, and its weights change across exactly
    those starts; the world model's change in the updates of both phases."""
    run, probe = runs["prederror_contact"]
    log = load(run)
    contact = log[CONTACT_PLAY]
    assert contact.tolist() == [k % 4 >= 2 for k in range(12)]
    assert not log["planned"][contact].any() and log["planned"][~contact].any()
    heads, wms = (np.array(h) for h in zip(*probe["weights"]))  # at each row's observe
    assert len(heads) == 12
    head_moved = heads[1:] != heads[:-1]  # rows 1-11: the steps at the row's start
    assert np.array_equal(head_moved, contact[1:]), (head_moved, contact[1:])
    assert np.array_equal(log[HEAD_STEPS], 4 * (contact & (np.arange(12) > 0)))
    wm_moved = wms[1:] != wms[:-1]  # rows 0-10: the update at the row's end
    assert (wm_moved & contact[:-1]).any() and (wm_moved & ~contact[:-1]).any()


def test_wandb_logs_the_spec_keys_alone(runs):
    """Per update, the train/* terms, prederror's head loss and its CEM's running cost (cem/*);
    per held-out file, each term and the latents' statistics of the stage."""
    cem = {f"cem/{k}" for k in ("calls", "candidates", "model_steps", "seconds")}
    _, probe = runs["prederror"]
    held = {"step"} | {f"heldout/stage0/{k}" for k in
                       ("z_loss", "z_visual_loss", "z_proprio_loss",
                        "curvature_loss_used_for_training", "loss", "latent_std",
                        "latent_erank")}
    rows = [set(keys) for keys in probe["wandb"]]
    assert rows.count(held) == 3  # steps 0, 4 and 8
    trained = [r for r in rows if r != held]
    assert all(r <= TRAIN_KEYS | {"policy/prederror/head_loss"} | cem for r in trained)
    assert all(cem <= r for r in trained if TRAIN_KEYS <= r)  # every update logs the cost
    assert sum(TRAIN_KEYS <= r for r in trained) >= 4  # updates, once the buffer holds a window
    assert sum("policy/prederror/head_loss" in r for r in trained) == 7  # each training's
    _, probe = runs["kick"]  # contact: no policy keys
    assert all(set(r) <= TRAIN_KEYS for r in probe["wandb"][1:])


@pytest.mark.parametrize("name", ["prederror", "prederror_contact", "kick", "kick_per_task",
                                  "growing"])
def test_every_column_in_its_dtype_and_shape(runs, name):
    run, _ = runs[name]
    log = load(run)
    n = len(log["step"])
    objects = len(OmegaConf.load(run / ".hydra" / "config.yaml").environment.setup.objects)
    d = 4 + 3 * objects
    shapes = {"episode": (), "step": (), "stage": (), "states": (FRAMESKIP + 1, d),
              "actions": (FRAMESKIP, 2), "goal": (d,), "start": (d,), "seed": (), "pair": (),
              "reached": (), "planned": (), "contacts": (FRAMESKIP, objects + 2, objects + 2, 2),
              "kicks": (FRAMESKIP, objects, 2), "put_backs": (FRAMESKIP, objects, 2)}
    if name.startswith("prederror"):
        shapes.update(dict.fromkeys((*TRANSITION_STATS, *CHUNK_STATS), ()))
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


def _shrinking_call(recorder, extras, horizons=(4, 3, 2, 1, 1), samples=6):
    """One call of a shrinking CEM on goals 0 and 2 of 3, in one batch per iteration: each
    iteration's candidates (goals, samples, T, action dim) at its horizon, a plan of the last
    iteration's horizon. Returns the batches given."""
    gen = torch.Generator().manual_seed(0)
    goals, batches = torch.tensor([0, 2]), []
    for t in horizons:
        action = torch.randn(2, samples, t, 2 * FRAMESKIP, generator=gen)
        loss = torch.randn(2, samples, generator=gen)
        kw = {}
        if extras:
            kw = {"elite": loss <= loss.median(1, keepdim=True).values,
                  "dns": torch.where(loss < 0, torch.tensor(float("inf")), loss)}
        batches.append((action, loss, kw))
        recorder.record(goals, action, loss, **kw)
    plan_ = torch.randn(3, horizons[-1], 2 * FRAMESKIP, generator=gen)
    recorder.planned(plan_, goals)
    return batches, plan_


def test_a_shrinking_call_pads_its_iterations_to_the_horizon():
    env = SimpleNamespace(sim_hz=100, control_hz=10, k_p=100, k_v=20, action_scale=100)
    proprio = np.array([[100.0, 200.0, 0, 0], [0, 0, 0, 0], [480.0, 30.0, 90.0, -40.0]])
    rec = CEMRecorder(env, _preprocessor(), FRAMESKIP, lambda: (3, proprio), clip=True,
                      horizon=4)
    batches, plan_ = _shrinking_call(rec, extras=True)
    log = stack(rec.pop())
    assert log["cem_pos"].shape == (2, 5, 6, 4, 2) and log["cem_plan"].shape == (2, 4, 10)
    assert log["cem_horizon"].tolist() == [[4, 3, 2, 1, 1]] * 2
    for k, goal in enumerate((0, 2)):
        start = torch.tensor(proprio[goal, :2]), torch.tensor(proprio[goal, 2:])
        for i, (action, loss, kw) in enumerate(batches):
            t = action.shape[2]
            env_a = action[k].reshape(6, -1, 2).double() * ACTION_STD.double() + ACTION_MEAN
            _, path = _agent_path(env, env_a, start=start, clip=True)
            pos = log["cem_pos"][k, i]
            assert np.array_equal(pos[:, :t], path[:, FRAMESKIP - 1 :: FRAMESKIP].numpy()
                                  .astype(np.float16))  # the scored prefix, as unpadded
            assert np.isnan(pos[:, t:]).all()  # NaN past the iteration's horizon
            assert np.array_equal(log["cem_score"][k, i], -loss[k].numpy())
            assert np.array_equal(log["cem_elite"][k, i], kw["elite"][k].numpy())
            assert np.array_equal(log["cem_dns"][k, i], kw["dns"][k].numpy())  # inf kept
        assert np.isinf(log["cem_dns"][k]).any() and log["cem_elite"].dtype == np.bool_
        assert np.array_equal(log["cem_plan"][k, :1], plan_[goal].numpy())
        assert np.isnan(log["cem_plan"][k, 1:]).all()
        assert np.isfinite(log["cem_plan_path"][k, :FRAMESKIP]).all()
        assert np.isnan(log["cem_plan_path"][k, FRAMESKIP:]).all()
    table = {k: np.asarray(v, COLUMNS["trajectory"][k]) for k, v in log.items()
             if k.startswith("cem_")}
    assert np.isinf(table["cem_dns"]).any()  # the saved dtype keeps the inf


def test_a_full_width_call_beside_a_shrinking_one_gets_its_horizons():
    env = SimpleNamespace(sim_hz=100, control_hz=10, k_p=100, k_v=20, action_scale=100)
    rec = CEMRecorder(env, _preprocessor(), FRAMESKIP, lambda: (3, np.zeros((3, 4))), clip=True,
                      horizon=4)
    _shrinking_call(rec, extras=False, horizons=(4, 4))
    _shrinking_call(rec, extras=False, horizons=(4, 2))
    log = stack(rec.pop())
    assert log["cem_horizon"].tolist() == [[4, 4]] * 2 + [[4, 2]] * 2


def test_a_call_at_one_horizon_without_extras_logs_the_old_fields_alone():
    env = SimpleNamespace(sim_hz=100, control_hz=10, k_p=100, k_v=20, action_scale=100)
    proprio = np.zeros((3, 4))
    old = {"cem_pos", "cem_score", "cem_plan", "cem_plan_path"}
    for horizon in (None, 3):
        rec = CEMRecorder(env, _preprocessor(), FRAMESKIP, lambda: (3, proprio), clip=True,
                          horizon=horizon)
        _shrinking_call(rec, extras=False, horizons=(3, 3, 3))
        assert {k for k in rec.pop()[0] if k.startswith("cem_")} == old
    rec = CEMRecorder(env, _preprocessor(), FRAMESKIP, lambda: (3, proprio), clip=True,
                      horizon=2)
    with pytest.raises(ValueError, match="past the width"):
        _shrinking_call(rec, extras=False, horizons=(3, 3, 3))
    with pytest.raises(KeyError, match="extras"):
        rec.record(torch.tensor([0]), torch.zeros(1, 2, 2, 10), torch.zeros(1, 2), bogus=None)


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


def test_the_default_dir_takes_the_default_settings_alone():
    """Without a variant, the settings that change the result stay eval.yaml's; recording alone
    adds cem_* and may change. A recorded eval needs skip_done: its rows end at each success."""
    defaults = OmegaConf.load(Path(online_eval.__file__).parent / "conf/online/eval.yaml")
    assert online_eval._changed(OmegaConf.merge(defaults, {"record_trajectory": True})) == []
    for k, v in (("seed", 101), ("plan_cfg", "x.yaml"), ("planner", {"max_iter": 30}),
                 ("goals", "square.random.goals.json")):
        assert online_eval._changed(OmegaConf.merge(defaults, {k: v})) == [k]
    # goals joins a variant's config.yaml only when set, so older variants' files still match
    assert "goals" not in online_eval._variant_keys(defaults)
    assert "goals" in online_eval._variant_keys(OmegaConf.merge(defaults, {"goals": "g.json"}))
    # the eval pairs come from the goals file when set, else the environment's own; settings
    # loaded from an older variant's config.yaml have no goals key at all
    env_cfg = OmegaConf.create({"goals": "square.goals.json"})
    own = online_eval._eval_pairs(defaults, env_cfg, 0)
    assert own == online_eval._eval_pairs(OmegaConf.create({"seed": 100}), env_cfg, 0)
    rand = online_eval._eval_pairs(
        OmegaConf.merge(defaults, {"goals": "square.random.goals.json"}), env_cfg, 0)
    assert len(rand) == len(own) == 150 and rand != own
    ws = SimpleNamespace(planner=SimpleNamespace(n_taken_actions=1, skip_done=False))
    with pytest.raises(ValueError, match="skip_done"):
        success_eval(ws, 100, record=True)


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


@pytest.mark.parametrize("name", ["kick", "kick_per_task", "growing", "prederror",
                                  "prederror_contact", "eval"])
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
    """Keep, until the run exits, what the run logged to wandb, put_back's shifts at each call,
    per prederror training the newest transition's action and the head's estimate of it, and at
    each prederror observe a hash of the head's weights and of the world model's, and per
    prederror training the newest transition's log error, as the head's replay computes it,
    under the world model's weights from before the last update (copied as the update takes its
    batch) and under the current ones, as JSON at path."""
    import wandb

    import online.buffer
    import online.buffer_hanqi
    import online.policies
    from online.curiosity import PredErrorPolicy

    probe = {"wandb": [], "put_back": [], "estimates": [], "weights": [], "pre_update": []}
    state = {"wm": None, "before": None}  # the world model; its weights as the update starts
    atexit.register(lambda: Path(path).write_text(json.dumps(probe)))
    real_init, real_train = wandb.init, PredErrorPolicy._train
    real_observe, real_init_policy = PredErrorPolicy.observe, PredErrorPolicy.__init__
    real_put_back = online.policies.put_back

    def init(*args, **kwargs):
        run = real_init(*args, **kwargs)
        wandb.log = lambda row, *args, **kwargs: probe["wandb"].append(sorted(row))  # init sets it
        return run

    def put_back_(env):
        shifts = real_put_back(env)
        probe["put_back"].append([(i, shift.tolist()) for i, shift in shifts])
        return shifts

    def newest_error(policy, weights):
        """The newest transition's log error under the weights, as _batch computes it."""
        now = {k: v.clone() for k, v in policy.wm.state_dict().items()}
        policy.wm.load_state_dict(weights)
        policy._tokens = policy._encode_store()
        _, y = policy._batch(policy._end.new_tensor([len(policy._end) - 1]))
        policy._tokens = None
        policy.wm.load_state_dict(now)
        return float(y)

    def train(self):
        action = self._store["action"][int(self._end[-1]) - 1].tolist()  # the newest's
        if state["before"] is not None:  # the update after the newest transition's chunk
            probe["pre_update"].append((newest_error(self, state["before"]),
                                        newest_error(self, self.wm.state_dict())))
        real_train(self)
        probe["estimates"].append((action, float(self._stats[LOG_Z_LOSS])))

    def digest(module):
        h = hashlib.sha256()
        for v in module.state_dict().values():
            h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def init_policy(self, *args, **kwargs):
        real_init_policy(self, *args, **kwargs)
        state["wm"] = self.wm  # before any update, whatever the loop's order

    def observe(self, *args):
        probe["weights"].append((digest(self.heads), digest(self.wm)))
        return real_observe(self, *args)

    def batched(real_batch):
        def batch(self):
            if state["wm"] is not None:  # each loop step's update starts here
                state["before"] = {k: v.clone() for k, v in state["wm"].state_dict().items()}
            return real_batch(self)
        return batch

    wandb.init, online.policies.put_back, PredErrorPolicy._train = init, put_back_, train
    PredErrorPolicy.observe, PredErrorPolicy.__init__ = observe, init_policy
    classes = (online.buffer.UpdateBuffer, *vars(online.buffer_hanqi).values())
    for cls in {c for c in classes if isinstance(c, type) and "batch" in vars(c)}:
        cls.batch = batched(vars(cls)["batch"])


if __name__ == "__main__":  # online_train.py with the tiny world model, as the runs fixture runs it
    from tests.test_trajectory import _wm as wm  # its modules pickle into the checkpoints by name

    plan.load_model = wm
    _probe(os.environ["PROBE"])
    sys.argv[0] = str(ROOT / "online_train.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
