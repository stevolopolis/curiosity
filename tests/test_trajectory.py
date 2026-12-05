"""Recording CEM's calls (record_cem) leaves planning alone and logs what CEM scored and returned.
- A short prederror run in a never-reset PushT world under the sweep's 50 px cap acts the same,
  bit for bit, recorded or not; each logged plan's first model step is the agent's executed path.
- The logged scores are minus the losses CEM ranked, the plan the one it returned, and each
  candidate's positions its own agent's, per goal, with the goals split over two rollout batches
  and one goal not planned, as the eval replans.
- A recorded eval scores every goal as the unrecorded one does, bit for bit; its states hold each
  goal's scored state from its success on; each call's agent is its goal's state at the replan,
  the first replan's after prepare's physics step (the starts move); and each logged plan's
  first model step is the path its goal's agent took.
The world model is a tiny VWorldModel on the CPU (a linear encoder of the frame pooled to 8 x 8,
a frame-causal linear predictor), in eval mode as the loop runs it.

usage (repo root, ts env, CPU): python -m pytest tests
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD
from env.pusht.pusht_wrapper import PushTWrapper
from env.venv import SubprocVectorEnv
from models.proprio import ProprioceptiveEmbedding
from models.visual_world_model import VWorldModel
from online.cem_log import CEMRecorder
from online.curiosity import PredErrorPolicy
from online.policies import _agent_path, clip_to_arena
from online.success import make_workspace, success_eval
from planning.cem import CEMPlanner
from preprocessor import Preprocessor

FRAMESKIP, SIDE, EMB = 5, 8, 8  # env steps per chunk; pooled frame side, px; visual token dims
CHUNKS, MIN_REPLAY = 8, 3  # chunks 1-3 draw at random, 4-8 plan with CEM
WORLD = {"objects": [{"shape": "square"}]}
CONF = Path(__file__).resolve().parents[1] / "conf"
TOL = 1e-3  # px: float32 round-off of the env's states


class _Encoder(nn.Module):
    """One visual token per frame, linear in its pixels pooled to SIDE x SIDE."""

    name, emb_dim = "linear", EMB

    def __init__(self):
        super().__init__()
        self.net = nn.Linear(3 * SIDE * SIDE, EMB)

    def forward(self, x):
        return self.net(F.adaptive_avg_pool2d(x, SIDE).flatten(1))[:, None]


class _Predictor(nn.Module):
    """Frame-causal, as ViTPredictor's mask makes it with one token per frame: each output reads
    the mean of the tokens up to its own."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Linear(dim, dim)

    def forward(self, x):
        return self.net(x.cumsum(dim=1) / torch.arange(1, x.shape[1] + 1)[:, None])


def _wm():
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


def _train(recorder_cls):
    """CHUNKS chunks of prederror, with a recorder_cls on its CEM (None: none), in a never-reset
    square world from rest: the env actions, the states after them and the recorder."""
    torch.manual_seed(0)  # the world model's init and CEM's draws
    preprocessor = _preprocessor()
    policy = PredErrorPolicy(
        wm=_wm(), preprocessor=preprocessor, frameskip=FRAMESKIP, action_dim=2 * FRAMESKIP,
        seed=0, plan_cfg="adajepa_plan_cem_pushobj.yaml", hidden=16, replay_size=2000,
        min_replay=MIN_REPLAY, train_steps=4, batch_size=256, lr=1e-3, warmup=0,
        contact={"_target_": "types.SimpleNamespace"},  # no warm-up: never plays
        arena_clip=True, max_action=50.0,
    )
    env = PushTWrapper(with_velocity=True)
    env.update_env(WORLD)
    obs, _ = env.prepare(0, np.array([60, 450, 256, 256, 0, 0, 0], np.float32))
    actions, states, recorder = [], [], None
    if recorder_cls is not None:  # as online_train.py's where: the loop step in progress
        def where():
            return len(actions) // FRAMESKIP + 1, [env.agent.position], [env.agent.velocity]

        recorder = recorder_cls(env, preprocessor, FRAMESKIP, where, clip=True)
        policy.cem.recorder = recorder
    for t in range(CHUNKS * FRAMESKIP):
        actions.append(clip_to_arena(env, policy.act(env, obs)))
        obs, _, _, info = env.step(actions[-1])
        states.append(info["state"])
        if (t + 1) % FRAMESKIP == 0:
            policy.observe([None], [None])  # a non-empty buffer: no put-back
    return np.stack(actions), np.stack(states), recorder


def test_recording_leaves_training_alone():
    actions, states, recorder = _train(CEMRecorder)
    before, states_before, _ = _train(None)
    assert np.array_equal(actions, before) and np.array_equal(states, states_before)
    log = recorder.pop()
    assert log["step"].tolist() == list(range(MIN_REPLAY + 1, CHUNKS + 1))
    assert log["pos"].shape == (CHUNKS - MIN_REPLAY, 10, 200, 5, 2)
    for k, step in enumerate(log["step"]):  # the plan's first model step, as executed
        executed = states[(step - 1) * FRAMESKIP : step * FRAMESKIP, :2]
        assert np.abs(log["plan_path"][k, :FRAMESKIP] - executed).max() < TOL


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
    cem.recorder = CEMRecorder(env, preprocessor, FRAMESKIP, lambda: (7, position, velocity),
                               clip=False)
    obs = {"visual": torch.zeros(4, 1, 1)}
    torch.manual_seed(0)
    plan, _ = cem.plan(obs_0=obs, obs_g=obs, active=np.array([True, False, True, True]))
    log = cem.recorder.pop()
    assert log["goal"].tolist() == [0, 2, 3] and log["step"].tolist() == [7, 7, 7]
    for k, goal in enumerate(log["goal"]):
        scored = [(a[g == goal][0], loss[g == goal][0]) for g, a, loss in cem.batches
                  if (g == goal).any()]
        action = torch.stack([a for a, _ in scored])  # (iters, samples, T, action dim)
        assert np.array_equal(log["score"][k], -torch.stack([s for _, s in scored]).numpy())
        assert np.array_equal(log["plan"][k], plan[goal].numpy())
        env_a = action.reshape(10, 200, -1, 2).double() * ACTION_STD.double() + ACTION_MEAN
        start = torch.tensor(position[goal]), torch.tensor(velocity[goal])
        _, path = _agent_path(env, env_a, start=start, clip=False)
        ends = slice(FRAMESKIP - 1, None, FRAMESKIP)
        assert np.array_equal(log["pos"][k], path[..., ends, :].numpy().astype(np.float16))
        assert np.array_equal(log["agent"][k], np.concatenate([position[goal], velocity[goal]]))


def _eval(pairs, record):
    """success_eval over the pairs in the square world: frozen MPC, 6 replans, CEM's draws from
    seed 100, as online_eval.py builds it."""
    plan = OmegaConf.merge(OmegaConf.load(CONF / "adajepa_plan_cem_pushobj.yaml"),
                           {"planner": OmegaConf.load(CONF / "online" / "eval.yaml").planner},
                           {"planner": {"max_iter": 6}})
    plan_dict = OmegaConf.to_container(plan)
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


def test_a_recorded_eval_scores_as_the_unrecorded_one():
    goal = [120.0, 120.0, 256.0, 256.0, 0.0, 0.0, 0.0]  # the block where it stands
    pairs = [{"start": [120 + d * np.cos(a), 120 + d * np.sin(a), 256, 256, 0, 60, -40],
              "goal": goal} for d in (21, 30) for a in np.arange(4) * np.pi / 2]  # moving starts
    result, rec = _eval(pairs, True)
    plain, none = _eval(pairs, False)
    assert result == plain and none is None
    end, states = rec["success_env_step"], rec["states"]
    last = states.shape[1] - 1
    assert ((0 < end) & (end < last)).any() and (end < 0).any()  # a success held; a failure
    assert rec["successes"].tolist() == result["successes"]
    for g, e in enumerate(end):
        scored = states[g, e if e >= 0 else last]
        assert np.array_equal(scored, np.float32(result["final_states"][g]))
        assert (states[g, max(e, 0) :] == scored).all() if e >= 0 else True
    planned = [(r, g) for r in range(last // FRAMESKIP) for g in range(len(pairs))
               if end[g] < 0 or r * FRAMESKIP < end[g]]  # the goals not reached at each replan
    assert list(zip(rec["step"].tolist(), rec["goal"].tolist())) == planned
    for (r, g), path, agent in zip(planned, rec["plan_path"], rec["agent"]):
        assert np.array_equal(agent, states[g, r * FRAMESKIP, [0, 1, -2, -1]])  # as it stands
        executed = states[g, r * FRAMESKIP + 1 : (r + 1) * FRAMESKIP + 1, :2]
        assert np.abs(path[:FRAMESKIP] - executed).max() < TOL  # the first model step
