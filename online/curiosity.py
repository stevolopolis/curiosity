"""Exploration policies: CEM, as GoalPolicy runs it, maximizing a learned intrinsic score.

At each chunk start the policy records its last transition (z_t, a_t, z_{t+1}): the visual
latents of two chunk starts, encoded by the current world model, and the model action between
them. Heads on (z, a) train on a FIFO replay of these transitions, and CEM maximizes their score
summed over each imagined rollout from the current frame:
- prederror: one head predicts the log of the world model's one-step prediction error. Its replay
  keeps each transition's frames and actions instead, and each chunk re-encodes them, so z_t and
  the error are the current model's as it adapts;
- disagree: an ensemble predicts z_{t+1} - z_t, each member on its own bootstrap of every batch;
  the score is the ensemble's variance (Plan2Explore).
- disagree_pred: as disagree, but the heads read z_hat_{t+1}, the predictor's prediction from the
  real window of up to num_hist frames, and regress the encoded z_{t+1}, both a token's visual and
  proprio parts. Its transitions come from the loop's buffer (observe), and its rollouts start
  from the last num_hist real frames.
- disagree_ensemble: Plan2Explore with full predictors. Members of the world model's predictor's
  architecture, each randomly initialized, predict the next token from a window of tokens; they
  train in the stream's update, after the world model, on its batch (update). CEM rolls out with
  the world model from the last num_hist real frames and maximizes the members' variance at each
  imagined token.
- progress: gamma-Progress (Kim et al., ICML 2020). As disagree_pred, but one head on z_hat_{t+1}
  regresses the transition's learning progress p = log L(theta_old) - log L(theta): L is the
  one-step prediction error on its window, theta the predictor as the stream update leaves it,
  and theta_old an EMA of theta, stepped after every update. p is scored once the update has
  trained on the transition. It is high where the error is falling, and ~0 where nothing is
  being learned (learned already, or noise). A frozen model has theta_old = theta, so p = 0.
prederror's observe returns the loss of its head's training at the chunk's start
(policy/prederror/head_loss, which online_train.py logs) and the head's estimate, before that
training, of the log error of the transition recorded there, the last chunk's
(policy/prederror/log_z_loss, which online_train.py puts on that chunk's row); and, for this
chunk's row, the head's Adam steps at its start, whether it was contact play, and its
calibration as PR66 took it: the head's estimate and the realized log errors (total, visual,
proprio) of the chunk's transition, under the model before the update that follows the chunk.
- prederror_contact: prederror alternating explore_chunks chunks of its own play with
  contact_chunks of contact play; with head_contact_only, the head takes its Adam steps only at
  contact chunks' starts, on its replay of both phases, while the world model trains in both.
disagree_ensemble's update returns each member's loss (policy/ensemble/member_loss/<k>).
For the first `warmup` steps (none by default) the policy plays contact (contact.yaml's
ContactPolicy, the same seed); each contact chunk's model action is made from the env actions
the loop executes, as the loop makes it (model_segment), so the heads learn from the warm-up too.
Then, until the replay holds min_replay transitions, the policy draws the random policy's
actions.
In a never-reset world (arena_clip) plans and draws alike are projected to the actions the env
executes (arena_projection), so the heads learn from those. With max_action, they are capped
first (cap_projection).
The heads take nothing from the world model's gradients or RNG: they init and sample from their
own seeded RNG.
"""

import copy

import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from online.policies import _ChunkPolicy, clip_to_arena, score_sub_planner
from online.stream import model_segment
from online.trajectory import CALIBRATION, CONTACT_PLAY, HEAD_STEPS, LOG_Z_LOSS, TRANSITION_STATS
from plan import DummyWandbRun
from planning.cem import CEMPlanner
from utils import aggregate_dct, move_to_device

_ENCODE_FRAMES = 128  # frames per encoder call in PredErrorPolicy: ~15 MB of activations each


class _ScoreCEM(CEMPlanner):
    """CEMPlanner that maximizes score_fn(z, a), summed over each rollout's (latent, action)
    pairs, instead of a goal objective: plan's obs_g is unused. Its rollouts, and its
    subclasses', go through _rollout, which replays them from CUDA graphs on a GPU."""

    def __init__(self, score_fn, **kwargs):
        super().__init__(objective_fn=None, **kwargs)
        self.score_fn = score_fn
        self._graphs = {}  # per input shape: the graph, its static inputs and its output

    def _rollout_loss(self, z_obs_0, z_obs_g, action, g, step):
        """Minus the summed score of every sample of goals g: (len(g), num_samples)."""
        n = self.num_samples
        z_0 = {k: v[g].repeat_interleave(n, dim=0) for k, v in z_obs_0.items()}
        act = action.flatten(0, 1)
        with torch.no_grad():
            i_z_obses, _ = self.wm.separate_emb(self._rollout(act, z_0))
            self._describe(i_z_obses["visual"][:, 1:])  # the predicted frames
            score = self.score_fn(i_z_obses["visual"][:, :-1].flatten(2), act)  # frame t, act t
        return -score.sum(dim=1).view(len(g), n)

    @torch.no_grad()
    def _rollout(self, act, z_0):
        """wm.rollout's z from the encoded frames z_0 under the actions act. On a GPU, a replay of
        the CUDA graph captured at the first call of each input shape: the same kernels on the
        same weights (the update steps them in place), so the same z, without a launch per
        kernel. Eager on the CPU, and with the predictor's dropout on, whose draws a replay
        would not repeat."""
        if act.device.type != "cuda" or self.wm.predictor.training:
            return self.wm.rollout(obs_0=None, act=act, z_obs_0=z_0)[1]
        key = (act.shape, *(v.shape for v in z_0.values()))
        if key not in self._graphs:
            self._graphs[key] = self._capture(act, z_0)
        graph, static_act, static_z, z = self._graphs[key]
        static_act.copy_(act)
        for k, v in z_0.items():
            static_z[k].copy_(v)
        graph.replay()
        return z.clone()  # the next replay overwrites z

    def _capture(self, act, z_0):
        """A CUDA graph of wm.rollout on static copies of act and z_0, after warm-up runs on a
        side stream, as torch.cuda.graph asks: the graph, its static inputs and its output z."""
        static_act, static_z = act.clone(), {k: v.clone() for k, v in z_0.items()}
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.wm.rollout(obs_0=None, act=static_act, z_obs_0=static_z)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            z = self.wm.rollout(obs_0=None, act=static_act, z_obs_0=static_z)[1]
        return graph, static_act, static_z, z


class _PredictionScoreCEM(_ScoreCEM):
    """_ScoreCEM whose rollouts start from the real frames before the current one too, hist
    (their encode_obs and executed actions, (1, m, ...); None for none), set before each plan,
    and whose score_fn(z_hat) reads each predicted token's visual and proprio parts."""

    def __init__(self, score_fn, **kwargs):
        super().__init__(score_fn, **kwargs)
        self.hist = None  # set by the policy's _plan

    def _rollout_loss(self, z_obs_0, z_obs_g, action, g, step):
        """Minus the summed score of every sample of goals g: (len(g), num_samples)."""
        z_0, act = self._start(z_obs_0, action, g)
        with torch.no_grad():
            score = self._rollout_score(z_0, act, action.shape[2])
        return -score.sum(dim=1).view(len(g), self.num_samples)

    def _start(self, z_obs_0, action, g):
        """wm.rollout's start for every sample of goals g: the real frames, hist's then the
        current one, (len(g) * num_samples, m + 1, ...), and the actions, the executed ones from
        hist's frames then the sample's, (len(g) * num_samples, m + horizon, action_dim)."""
        n = self.num_samples
        z_0 = {k: v[g] for k, v in z_obs_0.items()}
        act = action.flatten(0, 1)
        if self.hist is not None:  # the real frames first, with the actions executed from them
            z_h, act_h = self.hist
            z_0 = {k: torch.cat([z_h[k], v], dim=1) for k, v in z_0.items()}
            act = torch.cat([act_h.expand(len(act), -1, -1), act], dim=1)
        z_0 = {k: v.repeat_interleave(n, dim=0) for k, v in z_0.items()}
        return z_0, act

    def _rollout_score(self, z_0, act, horizon):
        """score_fn of each of the horizon predicted tokens: (samples, horizon)."""
        z = self._rollout(act, z_0)
        self._describe(self.wm.visual_only(z[:, -horizon:]))
        return self.score_fn(self.wm.visual_prop(z[:, -horizon:]).flatten(2))


class _WindowScoreCEM(_PredictionScoreCEM):
    """_PredictionScoreCEM whose score_fn(z, horizon) reads the whole rollout z, the real frames'
    tokens then the predicted ones, each with its action, and scores its last horizon tokens."""

    def _rollout_score(self, z_0, act, horizon):
        """score_fn of each of the horizon predicted tokens: (samples, horizon)."""
        z = self._rollout(act, z_0)
        self._describe(self.wm.visual_only(z[:, -horizon:]))
        return self.score_fn(z, horizon)


class _TokenScoreCEM(_PredictionScoreCEM):
    """_PredictionScoreCEM whose score_fn(z, act, horizon) reads the whole rollout z (samples,
    k + horizon + 1, ...): the k real frames of hist (none by default), the current frame, then
    the imagined tokens, each token with its visual, proprio and action parts; and the sampled
    actions act (samples, horizon). It scores the current frame and the imagined tokens before
    the last, as _ScoreCEM does. Without hist its rollout and _describe are _ScoreCEM's."""

    def _rollout_score(self, z_0, act, horizon):
        """score_fn of the current and the horizon - 1 imagined tokens: (samples, horizon)."""
        z = self._rollout(act, z_0)
        self._describe(self.wm.visual_only(z[:, -horizon:]))  # the predicted frames
        return self.score_fn(z, act[:, -horizon:], horizon)


class _CuriosityPolicy(_ChunkPolicy):
    """Records transitions, trains the heads after each chunk and plans with CEM on their
    score. Subclasses implement _target(z) (the head's target from the encoded window, whose
    last two frames are z_t and z_{t+1}), _loss(x, y) and _score(z, a). The heads read in_dim
    inputs, (z, a) by default; _batch(idx) gives the inputs and targets of the replay's
    transitions idx. A new target in a world that did not change leaves the policy as it
    was; only a jump (task["jumped"]) drops the plan's memo and the transition in
    progress. A put-back, which leaves the loop's buffer empty at observe, drops the
    transition in progress."""

    _cem_class = _ScoreCEM

    def __init__(
        self,
        wm,
        preprocessor,
        frameskip,
        action_dim,
        seed,
        plan_cfg,
        n_heads,
        out_dim,
        hidden,
        replay_size,
        min_replay,
        train_steps,
        batch_size,
        lr,
        warmup,
        contact,
        arena_clip=False,
        in_dim=None,
        max_action=None,
        cem=None,
        **kwargs,
    ):
        super().__init__(preprocessor, frameskip, arena_clip, max_action)
        self.cem, self.reuse_actions = _score_cem(
            self._cem_class, self._score, wm, preprocessor, frameskip, action_dim, plan_cfg, cem
        )
        self.contact = hydra.utils.instantiate(contact, seed=seed)  # as a contact run builds it
        self.warmup = warmup
        self.wm = wm
        self.action_dim = action_dim
        self.replay_size = replay_size
        self.min_replay = min_replay
        self.train_steps = train_steps
        self.batch_size = batch_size
        self.device = next(wm.parameters()).device
        z_dim = wm.encoder.emb_dim  # one visual token per frame
        in_dim = in_dim or z_dim + action_dim  # (z, a)
        with torch.random.fork_rng(devices=[]):  # the heads' init; the global RNG resumes after
            torch.default_generator.manual_seed(seed)
            self.heads = nn.ModuleList(
                nn.Sequential(
                    nn.Linear(in_dim, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, out_dim),
                )
                for _ in range(n_heads)
            ).to(self.device)
        self.optimizer = torch.optim.Adam(self.heads.parameters(), lr=lr)
        self._rng = torch.Generator().manual_seed(seed)  # the heads' batches and bootstraps
        self._act_rng = torch.Generator().manual_seed(seed)  # warm-up draws, as RandomPolicy's
        self._z = torch.zeros(0, z_dim, device=self.device)  # the replay
        self._a = torch.zeros(0, action_dim, device=self.device)
        self._y = torch.zeros(0, out_dim, device=self.device)
        self._memo, self._frames, self._acts = None, [], []
        self._env_step, self._contact = 0, []  # the contact chunk played: (obs, env action)s
        self._in_contact = False  # the chunk in progress is contact play

    def set_task(self, task):
        super().set_task(task)
        self.contact.set_task(task)
        if task["jumped"]:  # the env restarts or the world changes: no transition spans it
            self._memo = None
            self._drop_transition()

    def observe(self, obs_buffer, act_buffer):
        """After each chunk: an empty buffer means that the loop put an object back in the
        chunk just executed, so its frames jump; drop the transition in progress, which
        would span the jump."""
        if not obs_buffer:
            self._drop_transition()
        return {}

    def _drop_transition(self):
        """Forget the frames and actions of the transition in progress, and the warm-up's
        contact chunk."""
        self._frames, self._acts = [], []
        self._contact = []

    def act(self, env, obs):
        """Contact play in the chunks _contact_chunk picks (the first warmup), else
        _ChunkPolicy's; every chunk start records the last chunk's transition and trains the
        heads."""
        chunk, k = divmod(self._env_step, self.frameskip)
        self._env_step += 1
        if k == 0:
            self._in_contact = self._contact_chunk(chunk)
        if not self._in_contact:
            return super().act(env, obs)
        if k == 0:
            self._memo = None  # a plan made before this contact chunk is stale after it
            self._start_chunk(obs)
        action = self.contact.act(env, obs)
        executed = clip_to_arena(env, action) if self.arena_clip else action  # as the loop does
        self._contact.append((obs, executed))
        return action

    def _contact_chunk(self, chunk):
        """Whether the policy plays contact in the chunk (counted from 0), asked once, at its
        start: the first warmup chunks."""
        return chunk < self.warmup

    def _start_chunk(self, obs):
        """Close the last chunk (a contact chunk's model action from its env actions), keep the
        window of the next transition's error, add the frame, then record and train."""
        if self._contact:
            obses = aggregate_dct([o for o, _ in self._contact] + [obs])
            env_actions = np.stack([a for _, a in self._contact])
            _, action = model_segment(self.preprocessor, obses, env_actions, self.frameskip)
            self._acts.append(action.to(self.device))
            self._contact = []
        del self._frames[: -self.wm.num_hist]
        del self._acts[: -self.wm.num_hist]
        self._add_frame(obs)
        if self._acts:  # the last chunk's transition is complete
            self._record()
            self._train()

    def _add_frame(self, obs):
        """Keep the chunk-start frame for the windows of the next transitions."""
        frame = self.preprocessor.transform_obs({k: v[None, None] for k, v in obs.items()})
        self._frames.append(move_to_device(frame, self.device))

    def _plan(self, obs):
        self._start_chunk(obs)
        action = self._choose(obs)
        self._acts.append(action.to(self.device))
        return action

    def _choose(self, obs):
        """The random policy's draw until the replay holds min_replay transitions, then CEM's."""
        if self._replay_len() < self.min_replay:
            action = torch.randn(1, 1, self.action_dim, generator=self._act_rng)
            if self._project is not None:
                action = self._project(action)
        else:
            obs_0 = {k: v[None, None] for k, v in obs.items()}
            actions, _ = self.cem.plan(
                obs_0=obs_0, obs_g=obs_0, actions=self._memo, project=self._project
            )
            self._memo = actions.detach()[:, 1:] if self.reuse_actions else None
            action = actions.detach()[:, :1].cpu()
        return action

    @torch.no_grad()
    def _record(self):
        """Add the last transition to the replay, encoding the frames since the last jump or
        put-back (up to num_hist + 1) with their actions, as finetune does."""
        obs = {k: torch.cat([f[k] for f in self._frames], dim=1) for k in self._frames[0]}
        act = torch.cat(self._acts + [torch.zeros_like(self._acts[0])], dim=1)  # a dummy last
        z = self.wm.encode(obs, act)
        z_t = self.wm.visual_only(z)[:, -2].flatten(1)
        self._z = torch.cat([self._z, z_t])[-self.replay_size :]
        self._a = torch.cat([self._a, self._acts[-1].flatten(1)])[-self.replay_size :]
        self._y = torch.cat([self._y, self._target(z)])[-self.replay_size :]

    def _replay_len(self):
        return len(self._y)

    def _batch(self, idx):
        return torch.cat([self._z[idx], self._a[idx]], dim=1), self._y[idx]

    def _train(self):
        """train_steps Adam steps, each on a batch of the replay (all of it while smaller).
        Returns their mean loss, a detached tensor on the heads' device (no sync); None for no
        steps."""
        losses = []
        for _ in range(self.train_steps):
            idx = torch.randperm(self._replay_len(), generator=self._rng)[: self.batch_size]
            loss = self._loss(*self._batch(idx.to(self.device)))
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            losses.append(loss.detach())
        return torch.stack(losses).mean() if losses else None

    def _predict(self, z, n, predictor=None):
        """z_hat: visual_prop of the prediction at the last real frame of each window z,
        right-padded to num_hist frames, of n frames, as wm.predict makes it with predictor (the
        world model's by default); exact under the frame-causal mask: (b, dim)."""
        predictor = self.wm.predictor if predictor is None else predictor
        z_pred = predictor(z.flatten(1, 2)).unflatten(1, z.shape[1:3])  # wm.predict's reshapes
        z_pred = self.wm.visual_prop(z_pred)
        return z_pred[torch.arange(len(z), device=self.device), n - 1].flatten(1)


class PredErrorPolicy(_CuriosityPolicy):
    """One head e(z, a) regresses the log of the world model's one-step prediction error on
    the transition; CEM maximizes e summed over the rollout. Both z_t and the error are the
    current model's: the replay keeps each transition's window as indices into a store of the
    chunk-start frames (images as uint8, each stored once for every window that holds it) and
    the actions executed from them. Each chunk's training encodes the store under the current
    model, which changes between chunks only, and each batch predicts from its windows'
    tokens.
    observe returns the stats of the training at the chunk's start: the mean loss of its steps
    (policy/prederror/head_loss; none without steps), and the head's estimate before the steps,
    held out from the head, of the log error of the transition it recorded, the last chunk's
    (policy/prederror/log_z_loss: online_train.py puts it on that chunk's row); NaN where no
    training ran (the first chunk, and the next after a jump or a put-back). On this chunk's
    row: the head's Adam steps at its start (policy/prederror/head_steps), whether it was
    contact play (policy/prederror/contact_play) and its calibration (_calibration,
    policy/prederror/calibration/*), taken in observe, before the update that follows the
    chunk, as PR66 (72e5713, 25e10dc) took it. _head_trains gates the steps; the estimates and
    the calibration are taken either way.
    head_arch picks the head; its target, replay, gate and calibration are the same for all:
    - mlp (default): the MLP on (z_t visual, a_t), as before, bit for bit;
    - mlp_proprio: the same MLP, reading z_t's encoded proprio too (the proprio encoder's
      proprio_dim // num_proprio_repeat dims): (z_t visual, z_t proprio, a_t);
    - predictor: a copy of the world model's predictor, taken once here, from the weights the
      run starts with, reads the window of up to num_hist tokens that ends at z_t (each token's
      visual, proprio and action parts, as the world model's prediction of z_{t+1} reads it);
      a linear readout of its output at z_t gives the estimate. The copy and the readout are
      the head: they train together, the copy at predictor_lr (null: lr), the readout at lr;
      they share no parameter with the world model, whose predictor the head never steps. The
      copy runs with dropout off. Its CEM changes exploration's rollouts: they start from the
      real chunk-start frames before the current one too (since the last jump or put-back, up
      to num_hist - 1, encoded under the current model with their executed actions), as
      _PredictionScoreCEM's do, so that the world model predicts each imagined token from the
      same window the head reads there, as in its training. mlp and mlp_proprio keep plain
      prederror's rollout, from the current frame alone. The goal MPC is unchanged."""

    HEAD_ARCHS = ("mlp", "mlp_proprio", "predictor")
    head_arch = "mlp"  # the instance's, from __init__

    def __init__(self, head_arch="mlp", predictor_lr=None, **kwargs):
        if head_arch not in self.HEAD_ARCHS:
            raise ValueError(f"head_arch must be one of {self.HEAD_ARCHS}, not {head_arch!r}")
        if predictor_lr is not None and head_arch != "predictor":
            raise ValueError("predictor_lr is the predictor head's alone")
        self.head_arch = head_arch
        wm = kwargs["wm"]
        if head_arch != "mlp":
            self._cem_class = _TokenScoreCEM  # the score reads the rollout's tokens
        if head_arch == "mlp_proprio":
            kwargs["in_dim"] = (wm.encoder.emb_dim + wm.proprio_dim // wm.num_proprio_repeat
                                + kwargs["action_dim"])
        super().__init__(n_heads=1, out_dim=1, **kwargs)
        if self.wm.concat_dim != 1 or self.wm.proprio_dim < 1:  # one visual token per frame,
            raise ValueError("prederror needs concat_dim 1 and proprio dims")  # proprio dims last
        if head_arch == "predictor":
            self._predictor_head(kwargs["seed"], kwargs["lr"], predictor_lr)
        self._head_steps = 0  # the head's Adam steps at this chunk's start
        self._store = {}  # the chunk-start frames: visual (uint8), proprio, action executed
        self._end = torch.zeros(0, dtype=torch.long, device=self.device)  # windows' last frames
        self._len = torch.zeros_like(self._end)  # the windows' frames before their last
        self._tokens = None  # the store encoded under the current model, while training
        self._stats = None  # the last training's loss, error and estimate, until observe

    def observe(self, obs_buffer, act_buffer):
        """This chunk's calibration, before the parent drops a transition across a put-back;
        then as the parent does; then the stats of the training at this chunk's start: the last
        chunk's estimate, NaN if no training ran, and the head's loss if it took steps; and this
        chunk's head steps and contact flag."""
        chunk = {HEAD_STEPS: self._head_steps, CONTACT_PLAY: self._in_contact,
                 **self._calibration(obs_buffer, act_buffer)}
        super().observe(obs_buffer, act_buffer)
        self._head_steps = 0
        if self._stats is None:
            return {**dict.fromkeys(TRANSITION_STATS, float("nan")), **chunk}
        stats, self._stats = self._stats, None
        values = torch.stack(list(stats.values())).tolist()  # one sync
        return {**dict(zip(stats, values)), **chunk}

    @torch.no_grad()
    def _calibration(self, obs_buffer, act_buffer):
        """The chunk just executed, scored as PR66 scored it, in observe: before the update
        that follows it, the head as it trained at the chunk's start. Its window: the last n =
        min(num_hist, frames since the last jump or put-back) chunk-start frames of the store,
        with the actions executed from them (the newest's: the loop buffer's, after the arena
        clip), then the chunk's end frame from the loop buffer; encoded at once. The head's
        estimate e(z_t, a_t), and the log of the one-step prediction's squared error at the end
        frame, over its visual and proprio dims (the head's target), its visual dims and its
        proprio dims (concat_dim 1: each token's last proprio_dim). None (NaN, 0 frames) where
        the window crosses a put-back: the loop's buffer holds fewer than n chunks."""
        n = min(self.wm.num_hist, len(self._acts) + bool(self._contact))  # this chunk's included
        if n < 1 or len(obs_buffer) < n:
            return {**dict.fromkeys(list(CALIBRATION.values())[:-1], float("nan")),
                    CALIBRATION["frames"]: 0}
        frame = {k: v[-n:][None] for k, v in self._store.items()}
        visual = self.preprocessor.preprocess_obs_visual(frame["visual"])
        obs = {"visual": self.preprocessor.transform(visual), "proprio": frame["proprio"]}
        obs = {k: torch.cat([v, obs_buffer[-1][k][:, -1:].to(self.device)], dim=1)
               for k, v in obs.items()}
        action = act_buffer[-1].to(self.device)  # (1, 1, dim): as the env executed it
        actions = frame["action"].clone()
        actions[:, -1:] = action
        z = self.wm.encode(obs, torch.cat([actions, torch.zeros_like(action)], dim=1))
        window = z[:, torch.arange(self.wm.num_hist).clamp_max(n - 1)]  # right-padded, as _batch
        c = torch.tensor([n], device=self.device)
        if self.head_arch == "mlp":  # as before
            estimate = self._score(self.wm.visual_only(z)[:, n - 1].flatten(1), action[:, 0])
        else:  # the same window as the head's training reads
            estimate = self._head(self._head_x(window, c, action[:, 0]))[:, 0]
        z_next = self.wm.visual_prop(z)[:, n]  # (1, tokens, dims)
        predicted = self._predict(window, c)
        err = F.mse_loss(predicted, z_next.flatten(1), reduction="none").view_as(z_next)
        p = self.wm.proprio_dim
        values = torch.stack([estimate[0], _log(err.flatten(1).mean(dim=1))[0],
                              _log(err[..., :-p].mean()), _log(err[..., -p:].mean())]).tolist()
        return {**dict(zip(list(CALIBRATION.values())[:-1], values)), CALIBRATION["frames"]: n}

    def _drop_transition(self):
        """As the parent does; the frames past the newest window can join no window now, as
        windows never span a jump or a put-back: drop them."""
        super()._drop_transition()
        keep = int(self._end.max()) + 1 if len(self._end) else 0
        self._store = {k: v[:keep] for k, v in self._store.items()}

    def _add_frame(self, obs):
        """Add the chunk-start frame to the store, its proprio normalized as transform_obs does,
        with a zero action until _record writes the one executed from it."""
        frame = {
            "visual": torch.as_tensor(obs["visual"]),
            "proprio": self.preprocessor.normalize_proprios(torch.tensor(obs["proprio"])),
            "action": torch.zeros(self.action_dim),
        }
        frame = {k: v[None].to(self.device) for k, v in frame.items()}
        self._store = {k: torch.cat([self._store.get(k, v[:0]), v]) for k, v in frame.items()}

    def _record(self):
        """Add the last transition to the replay: its window ends at the store's newest frame
        and holds the frames since the last jump or put-back, up to num_hist + 1. Then drop
        the frames that no window holds."""
        end = len(self._store["action"]) - 1
        self._store["action"][end - 1] = self._acts[-1].flatten()  # executed from the frame before
        self._end = torch.cat([self._end, self._end.new_tensor([end])])[-self.replay_size :]
        self._len = torch.cat([self._len, self._len.new_tensor([len(self._acts)])])
        self._len = self._len[-self.replay_size :]
        first = int((self._end - self._len).min())  # the oldest window's first frame
        self._store = {k: v[first:] for k, v in self._store.items()}
        self._end -= first

    def _replay_len(self):
        return len(self._end)

    def _train(self):
        """Encode the store once for the chunk's batches; take the head's estimate of the newest
        transition's log error; then, if _head_trains, train as the parent does. Keeps it, and
        the mean loss if any step ran, for observe."""
        self._tokens = self._encode_store()
        x, _ = self._batch(self._end.new_tensor([len(self._end) - 1]))  # the newest
        with torch.no_grad():
            estimate = self._head(x)  # before this call's steps: held out from the head
        loss = None
        if self._head_trains():
            loss = super()._train()
            self._head_steps = self.train_steps
        self._tokens = None  # stale after the next update
        self._stats = {LOG_Z_LOSS: estimate[0, 0]}
        if loss is not None:  # none without steps (train_steps 0, or gated off)
            self._stats["policy/prederror/head_loss"] = loss

    def _head_trains(self):
        """Whether the head takes its Adam steps at this chunk's start: always."""
        return True

    @torch.no_grad()
    def _encode_store(self):
        """Each stored frame's token under the current model, its action's included, encoded
        _ENCODE_FRAMES frames at a time: (frames, 1, dim). The last call is padded with the
        newest frame: with one shape for every call, the allocator reuses its blocks."""
        n = len(self._store["action"])
        frames = torch.arange(-(-n // _ENCODE_FRAMES) * _ENCODE_FRAMES, device=self.device)
        tokens = []
        for f in frames.clamp_max(n - 1).split(_ENCODE_FRAMES):
            frame = {k: v[f, None] for k, v in self._store.items()}
            visual = self.preprocessor.preprocess_obs_visual(frame["visual"])
            obs = {"visual": self.preprocessor.transform(visual), "proprio": frame["proprio"]}
            tokens.append(self.wm.encode(obs, frame["action"])[:, 0])
        return torch.cat(tokens)[:n]

    @torch.no_grad()
    def _batch(self, idx):
        """The transitions idx under the current world model: the head's inputs (z_t, a_t) and
        targets, the log one-step prediction error of z_{t+1} from the window's frames before it,
        as AdaJEPA's prediction loss computes it: on the visual and proprio tokens."""
        n = self.wm.num_hist
        end, c = self._end[idx], self._len[idx]
        frames = (end - c)[:, None] + torch.arange(n + 1, device=self.device)  # right-padded
        z = self._tokens[frames.clamp_max(len(self._tokens) - 1)]  # padding past the newest
        rows = torch.arange(len(idx), device=self.device)
        z_next = self.wm.visual_prop(z)[rows, c].flatten(1)
        err = F.mse_loss(self._predict(z[:, :n], c), z_next, reduction="none").mean(dim=1)
        x = self._head_x(z[:, :n], c, self._store["action"][end - 1])
        return x, err.clamp_min(1e-12).log()[:, None]  # a zero error would poison the head

    def _head_x(self, window, c, action):
        """The head's input for windows of tokens (b, num_hist, 1, dim), right-padded, whose
        frame z_t is at c - 1, with a_t, the model action executed from it (b, action_dim):
        (z_t visual, a_t) for mlp; (z_t visual, z_t proprio, a_t) for mlp_proprio; (window, c)
        for predictor."""
        if self.head_arch == "predictor":
            return window, c
        rows = torch.arange(len(window), device=self.device)
        z_t = self.wm.visual_only(window)[rows, c - 1].flatten(1)
        if self.head_arch == "mlp":
            return torch.cat([z_t, action], dim=1)
        return torch.cat([z_t, self._proprio(window)[rows, c - 1], action], dim=1)

    def _proprio(self, z):
        """Each token's encoded proprio, as separate_emb takes it: (b, frames, proprio dims)."""
        return self.wm.separate_emb(z)[0]["proprio"]

    def _head(self, x):
        """The head's estimate of the log error: (b, 1)."""
        if self.head_arch != "predictor":
            return self.heads[0](x)
        window, c = x
        head = self.heads[0]
        out = self.wm.predict(window, predictor=head["predictor"])  # the copy, on its window
        out = out[torch.arange(len(window), device=self.device), c - 1].flatten(1)  # at z_t
        return head["readout"](out)

    def _loss(self, x, y):
        return F.mse_loss(self._head(x), y)

    def _score(self, *x):
        """mlp: (z visual, a) -> e, as before. Otherwise _TokenScoreCEM's score of a rollout z
        (samples, k + horizon + 1, ...), whose first k tokens are real frames before the current
        one, under the sampled actions act (samples, horizon): the head's estimate at the
        current token and the horizon - 1 imagined ones after it, (samples, horizon)."""
        if self.head_arch == "mlp":
            z, a = x
            return self.heads[0](torch.cat([z, a], dim=-1))[..., 0]
        z, act, horizon = x
        k = z.shape[1] - horizon - 1
        if self.head_arch == "mlp_proprio":
            tokens = z[:, k: k + horizon]  # each with its sampled action, as the rollout set it
            x = torch.cat([self.wm.visual_only(tokens).flatten(2), self._proprio(tokens), act], -1)
            return self.heads[0](x)[..., 0]
        return self._score_windows(z[:, : k + horizon], horizon)

    def _score_windows(self, seq, horizon):
        """The predictor head's estimate at each of the last horizon tokens of seq (samples,
        frames, ...): the window ending there holds up to num_hist tokens of seq, the same
        window the world model's rollout predicted the next token from. (samples, horizon)."""
        s, m = len(seq), self.wm.num_hist
        last = seq.shape[1] - horizon + torch.arange(horizon, device=self.device)
        first = (last - m + 1).clamp_min(0)
        frames = (first[:, None] + torch.arange(m, device=self.device)).clamp_max(seq.shape[1] - 1)
        window = seq[:, frames].flatten(0, 1)  # (s * horizon, m, ...), right-padded
        c = (last - first + 1).repeat(s)
        return self._head((window, c))[:, 0].view(s, horizon)

    def _predictor_head(self, seed, lr, predictor_lr):
        """Replace the MLP head by a copy of the world model's predictor, as the run starts,
        and a linear readout of its output token, seeded as the MLP was; and the optimizer."""
        copy_ = copy.deepcopy(self.wm.predictor).eval()  # dropout off; its own parameters
        for p in copy_.parameters():
            p.requires_grad_(True)
        dim = self.wm.encoder.emb_dim + self.wm.proprio_dim + self.wm.action_dim
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            readout = nn.Linear(dim, 1)
        self.heads = nn.ModuleList([nn.ModuleDict({"predictor": copy_, "readout": readout})])
        self.heads.to(self.device)
        self.optimizer = torch.optim.Adam([
            {"params": copy_.parameters(), "lr": lr if predictor_lr is None else predictor_lr},
            {"params": readout.parameters(), "lr": lr},
        ])

    def _choose(self, obs):
        """As the parent; for the predictor head, CEM's rollouts start from the real frames
        before the current one too (_history), so the world model and the head read the same
        windows."""
        if self.head_arch == "predictor":
            self.cem.hist = self._history()
        try:
            return super()._choose(obs)
        finally:
            if self.head_arch == "predictor":
                self.cem.hist = None

    @torch.no_grad()
    def _history(self):
        """The chunk-start frames before the current one that the current frame's window holds
        (since the last jump or put-back, up to num_hist - 1), as _PredictionScoreCEM's hist:
        their encode_obs under the current model, (1, k, ...), and the actions executed from
        them, (1, k, action_dim); None for none."""
        k = min(self.wm.num_hist - 1, len(self._acts))
        if k == 0:
            return None
        end = len(self._store["action"]) - 1  # the current frame
        frame = {key: v[end - k: end][None] for key, v in self._store.items()}
        visual = self.preprocessor.preprocess_obs_visual(frame["visual"])
        obs = {"visual": self.preprocessor.transform(visual), "proprio": frame["proprio"]}
        return self.wm.encode_obs(obs), frame["action"]


class ContactPredErrorPolicy(PredErrorPolicy):
    """PredErrorPolicy alternating explore_chunks chunks of its own play (the random draws until
    the replay holds min_replay transitions, then CEM) with contact_chunks chunks of contact play
    (contact.yaml's ContactPolicy), from the first chunk, counted across targets. Each contact
    phase starts a new push from where the agent stands. contact_first starts with contact
    instead of exploration; its default preserves the old order. Both phases' transitions join
    the head's replay, and the loop's buffer, so the world model trains on both. With
    head_contact_only, the head takes its Adam steps only at contact chunks' starts, on the
    same replay of both
    phases; the estimates and the calibration of every transition are still taken. So the last
    contact transition, recorded at the next explore chunk's start, first trains the head at the
    next contact phase. Contact play ignores max_action, as the warm-up does: the cap binds the
    explore phases alone. It needs warmup 0: the alternation replaces the warm-up."""

    def __init__(self, explore_chunks, contact_chunks, head_contact_only=False,
                 contact_first=False, **kwargs):
        if explore_chunks < 1 or contact_chunks < 1:
            raise ValueError("explore_chunks and contact_chunks must both be positive")
        if kwargs.get("warmup", 0) != 0:
            raise ValueError("the alternation replaces the warm-up: set warmup 0")
        super().__init__(**kwargs)
        self.explore_chunks = explore_chunks
        self.contact_chunks = contact_chunks
        self.head_contact_only = head_contact_only
        self.contact_first = contact_first

    def _contact_chunk(self, chunk):
        """Select contact chunks, dropping the push made before exploration moved the agent.
        Reset at each contact phase's start. contact_first rotates the cycle to start there."""
        offset = self.explore_chunks if self.contact_first else 0
        phase = (chunk + offset) % (self.explore_chunks + self.contact_chunks)
        if phase == self.explore_chunks:
            self.contact.set_task({"jumped": True})
        return phase >= self.explore_chunks

    def _head_trains(self):
        """Always, or with head_contact_only in contact chunks alone."""
        return not self.head_contact_only or self._in_contact


def _log(err):
    """The log of a mean squared error; a zero error would poison the head."""
    return err.clamp_min(1e-12).log()


class DisagreePolicy(_CuriosityPolicy):
    """An ensemble f_k(z, a) regresses z_{t+1} - z_t, each member on its own bootstrap of
    every batch; CEM maximizes the members' variance (mean over dims) summed over the rollout."""

    def __init__(self, wm, n_heads, **kwargs):
        super().__init__(wm=wm, n_heads=n_heads, out_dim=wm.encoder.emb_dim, **kwargs)

    def _target(self, z):
        z_vis = self.wm.visual_only(z).flatten(2)
        return z_vis[:, -1] - z_vis[:, -2]

    def _loss(self, x, y):
        losses = []
        for head in self.heads:
            boot = torch.randint(len(x), (len(x),), generator=self._rng).to(self.device)
            losses.append(F.mse_loss(head(x[boot]), y[boot]))
        return torch.stack(losses).sum()

    def _score(self, *x):
        """The members' variance (mean over dims) at the heads' input, x concatenated."""
        x = torch.cat(x, dim=-1)
        return torch.stack([head(x) for head in self.heads]).var(dim=0).mean(dim=-1)


class _PredictionPolicy(_CuriosityPolicy):
    """Heads on z_hat_{t+1}, the predictor's prediction of z_{t+1} from the real window of up to
    num_hist frames, both a token's visual and proprio parts (visual_prop). observe takes the
    transitions from the loop's buffer (_window); the replay keeps each window's tokens, from
    which every batch predicts z_hat under the current predictor. CEM rolls out from the last
    num_hist real frames and maximizes the score at each predicted token, summed over the
    rollout. Subclasses set the heads (n_heads, out_dim) and implement observe, _loss and
    _score(z_hat)."""

    _cem_class = _PredictionScoreCEM

    def __init__(self, wm, **kwargs):
        dim = wm.encoder.emb_dim + wm.proprio_dim  # one token per frame, less its action
        super().__init__(wm=wm, in_dim=dim, **kwargs)
        self._ctx = torch.zeros(0, wm.num_hist, 1, dim + wm.action_dim, device=self.device)
        self._len = torch.zeros(0, dtype=torch.long, device=self.device)  # the windows' frames
        self._hist = None  # the next plan's real frames before its current one, and their actions

    def set_task(self, task):
        super().set_task(task)
        if task["jumped"]:  # the env restarts or the world changes: the loop empties its buffer
            self._hist = None

    def _start_chunk(self, obs):
        """Train the heads on the replay, which observe fills."""
        self._contact = []  # the loop's buffer holds the warm-up's chunks
        if len(self._y):
            self._train()

    def _plan(self, obs):
        """Train, set the rollout's real frames before the current one, then choose as the
        parent does."""
        self._start_chunk(obs)
        if self._hist is None:
            self.cem.hist = None
        else:
            obs_h, act_h = self._hist
            with torch.no_grad():
                self.cem.hist = (self.wm.encode_obs(obs_h), act_h)  # under the current encoder
        return self._choose(obs)

    def _window(self, obs_buffer, act_buffer):
        """The newest transition: its window, the buffer's last min(num_hist, len) chunk-start
        frames with their actions (the newest is the chunk just executed), encoded as finetune
        does and right-padded to num_hist frames; the window's frame count; and z_{t+1}, the
        newest segment's end frame (visual_prop). The window's newest min(num_hist - 1, len)
        frames start the next plan's rollout. None with an empty buffer."""
        if not obs_buffer:
            self._hist = None
            return None
        n = self.wm.num_hist
        obs, act, self._hist = _newest_window(obs_buffer, act_buffer, n, self.device)
        c = act.shape[1]  # the window's frames
        z = self.wm.encode(obs, torch.cat([act, torch.zeros_like(act[:, :1])], dim=1))
        ctx = torch.cat([z[:, :-1], z.new_zeros(1, n - c, *z.shape[2:])], dim=1)  # right-padded
        y = self.wm.visual_prop(z[:, -1:]).flatten(1)
        return ctx, torch.tensor([c], device=self.device), y

    def _add(self, ctx, length, y):
        """Append transitions to the FIFO replay."""
        self._ctx = torch.cat([self._ctx, ctx])[-self.replay_size :]
        self._len = torch.cat([self._len, length])[-self.replay_size :]
        self._y = torch.cat([self._y, y])[-self.replay_size :]

    @torch.no_grad()
    def _batch(self, idx):
        return self._predict(self._ctx[idx], self._len[idx]), self._y[idx]


class PredictionDisagreePolicy(_PredictionPolicy):
    """An ensemble f_k(z_hat) regresses z_{t+1} from z_hat_{t+1}, each member on its own
    bootstrap of every batch; CEM maximizes the members' variance at each predicted token,
    summed over the rollout. The loss and the score are DisagreePolicy's."""

    _loss = DisagreePolicy._loss
    _score = DisagreePolicy._score

    def __init__(self, wm, n_heads, **kwargs):
        dim = wm.encoder.emb_dim + wm.proprio_dim  # the heads map z_hat to z
        super().__init__(wm=wm, n_heads=n_heads, out_dim=dim, **kwargs)

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        """Add the newest transition (_window) to the replay; nothing with an empty buffer."""
        window = self._window(obs_buffer, act_buffer)
        if window is not None:
            self._add(*window)


class ProgressPolicy(_PredictionPolicy):
    """gamma-Progress (Kim et al., ICML 2020): one head g(z_hat) regresses a transition's
    learning progress p = log L(theta_old) - log L(theta); CEM maximizes g at each predicted
    token, summed over the rollout.
    - L: the one-step prediction error of z_hat against z_{t+1} on the transition's window.
    - theta: the predictor as the stream update leaves it.
    - theta_old: an EMA of theta (an AveragedModel, its own copy), stepped once after every
      update: theta_old <- gamma theta_old + (1 - gamma) theta.
    observe holds the newest transition; the next chunk start scores it, after the update has
    trained on it and before theta_old steps. The windows' tokens are those observe encoded:
    the EMA covers the predictor alone, and encoder drift is ignored."""

    def __init__(self, wm, gamma, **kwargs):
        super().__init__(wm=wm, n_heads=1, out_dim=1, **kwargs)
        self._old = AveragedModel(wm.predictor, multi_avg_fn=get_ema_multi_avg_fn(gamma))
        self._old.update_parameters(wm.predictor)  # copy theta_0 once: later calls step the EMA
        self._pending = None  # the newest transition, until the stream update trains on it

    def _start_chunk(self, obs):
        """Score the pending transition into the replay, step theta_old toward theta, then
        train the heads."""
        if self._pending is not None:  # the stream update has trained on it since observe
            ctx, length, y = self._pending
            with torch.no_grad():
                p = self._log_error(ctx, length, y, self._old) - self._log_error(ctx, length, y)
            self._add(ctx, length, p.view(1, 1))
            self._old.update_parameters(self.wm.predictor)  # the EMA step, after the update
            self._pending = None
        super()._start_chunk(obs)

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        """Hold the newest transition (_window) until the stream update has trained on it. An
        empty buffer holds nothing: no update follows it."""
        self._pending = self._window(obs_buffer, act_buffer)

    def _log_error(self, ctx, length, y, predictor=None):
        """log L: the log MSE of z_hat, under predictor (the world model's by default), against
        z_{t+1}, as PredErrorPolicy._batch computes it."""
        err = F.mse_loss(self._predict(ctx, length, predictor), y)
        return err.clamp_min(1e-12).log()  # a zero error would poison the head

    def _loss(self, x, y):
        return F.mse_loss(self.heads[0](x), y)

    def _score(self, z_hat):
        return self.heads[0](z_hat)[..., 0]


class EnsembleDisagreePolicy(_ChunkPolicy):
    """Plan2Explore with full predictors. n_members predictors of the world model's predictor's
    architecture, each randomly initialized (_random_init) from the policy's seeded RNG, predict
    the next token's visual and proprio parts from a window of up to num_hist tokens.
    - Training (update): after each stream update that trains the world model, on its batch: as
      many steps (trainer.steps) of its prediction loss (AdaJEPA's sliding window, which under
      updater=full is z_loss on the same windows), on the latents of the world model's current
      encoder, detached. Each member has its own optimizer, of the class and lr the update gives
      the predictor, kept for the run. A frozen model (updater.steps=0) trains no member.
    - Score: CEM rolls out with the world model's predictor from the last num_hist real frames;
      at each imagined token, the members' variance (mean over dims) of their predictions of it
      from the window before it, summed over the rollout.
    observe keeps the newest real frames, which start the next plan's rollout. For the first
    `warmup` steps the policy plays contact (contact.yaml's ContactPolicy, the same seed); then
    the random policy's actions until the members have trained min_updates times. In a
    never-reset world (arena_clip) plans and draws alike are projected to the actions the env
    executes (arena_projection)."""

    def __init__(
        self,
        wm,
        preprocessor,
        frameskip,
        action_dim,
        seed,
        plan_cfg,
        n_members,
        min_updates,
        warmup,
        contact,
        arena_clip=False,
        max_action=None,
        cem=None,
        **kwargs,
    ):
        super().__init__(preprocessor, frameskip, arena_clip, max_action)
        self.cem, self.reuse_actions = _score_cem(
            _WindowScoreCEM, self._score, wm, preprocessor, frameskip, action_dim, plan_cfg, cem
        )
        self.contact = hydra.utils.instantiate(contact, seed=seed)  # as a contact run builds it
        self.warmup = warmup
        self.min_updates = min_updates
        self.wm = wm
        self.action_dim = action_dim
        self.device = next(wm.parameters()).device
        with torch.random.fork_rng(devices=[]):  # the members' init; the global RNG resumes after
            torch.default_generator.manual_seed(seed)
            self.members = nn.ModuleList(_random_init(wm.predictor) for _ in range(n_members))
        self.members.to(self.device).requires_grad_(True).eval()
        self._optimizers = None  # one per member, built at the first update
        self._dropout_rng = torch.Generator(self.device).manual_seed(seed).get_state()
        self._act_rng = torch.Generator().manual_seed(seed)  # random draws, as RandomPolicy's
        self._memo, self._hist, self._env_step, self._updates = None, None, 0, 0

    def set_task(self, task):
        super().set_task(task)
        self.contact.set_task(task)
        if task["jumped"]:  # the env restarts or the world changes: the loop empties its buffer
            self._memo, self._hist = None, None

    def act(self, env, obs):
        """Contact play for the first warmup steps, then _ChunkPolicy's."""
        if self._env_step >= self.warmup * self.frameskip:
            return super().act(env, obs)
        self._env_step += 1
        return self.contact.act(env, obs)

    def _plan(self, obs):
        """The random policy's draw until the members have trained min_updates times, then CEM's,
        rolled out from the last num_hist real frames."""
        if self._updates < self.min_updates:
            action = torch.randn(1, 1, self.action_dim, generator=self._act_rng)
            return action if self._project is None else self._project(action)
        self.cem.hist = None
        if self._hist is not None:
            obs_h, act_h = self._hist
            with torch.no_grad():
                self.cem.hist = (self.wm.encode_obs(obs_h), act_h)  # under the current encoder
        obs_0 = {k: v[None, None] for k, v in obs.items()}
        actions, _ = self.cem.plan(
            obs_0=obs_0, obs_g=obs_0, actions=self._memo, project=self._project
        )
        self._memo = actions.detach()[:, 1:] if self.reuse_actions else None
        return actions.detach()[:, :1].cpu()

    def observe(self, obs_buffer, act_buffer):
        """Keep the newest real transition's window's newest min(num_hist - 1, len) chunk starts,
        with their actions, to start the next plan's rollout (_newest_window); none with an empty
        buffer."""
        self._hist = None
        if obs_buffer:
            self._hist = _newest_window(obs_buffer, act_buffer, self.wm.num_hist, self.device)[2]

    def update(self, trainer, obs_seqs, act_seqs):
        """Train the members on the batch the world model's update just trained on: trainer.steps
        steps of each member's optimizer on trainer's prediction loss of the merged batch, its
        latents encoded once, detached. Their dropout draws from their own seeded stream, so the
        world model's RNG is as if they did not train. Returns each member's loss at the last
        step."""
        if self._optimizers is None:  # the class and lr the update gives the predictor
            self._optimizers = [trainer.predictor_optimizer(m.parameters()) for m in self.members]
        (obs,), (act,) = trainer._merge_segments(obs_seqs, act_seqs)
        with torch.no_grad():
            z = self.wm.encode(*trainer._prepare_segment(obs, act))
        cuda = self.device.type == "cuda"
        if cuda:  # the global generator dropout draws from on the members' device
            rng = torch.cuda.default_generators[self.device.index or 0]
        else:
            rng = torch.default_generator
        self.members.train()  # dropout on, as the update trains the predictor
        with torch.random.fork_rng(devices=[self.device] if cuda else []):  # restored after
            rng.set_state(self._dropout_rng)
            for _ in range(trainer.steps):
                losses = []
                for member, optimizer in zip(self.members, self._optimizers):
                    loss = trainer._prediction_loss(z, predictor=member)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.item())
            self._dropout_rng = rng.get_state()
        self.members.eval()
        self._updates += 1
        return {f"policy/ensemble/member_loss/{k}": loss for k, loss in enumerate(losses)}

    def _score(self, z, horizon):
        """_disagreement at each of the rollout's last horizon tokens, from the up to num_hist
        tokens before it, as wm.rollout predicts it: (samples, horizon)."""
        n, end = self.wm.num_hist, z.shape[1]
        windows = [z[:, max(t - n, 0) : t] for t in range(end - horizon, end)]
        return torch.stack([self._disagreement(w) for w in windows], dim=1)

    def _disagreement(self, window):
        """The members' variance (mean over dims) of their predictions of the token after window,
        (b, c, p, d), its visual and proprio parts: (b,)."""
        preds = [self.wm.predict(window, m)[:, -1:] for m in self.members]
        return torch.stack([self.wm.visual_prop(p).flatten(1) for p in preds]).var(dim=0).mean(-1)


def _score_cem(cem_class, score_fn, wm, preprocessor, frameskip, action_dim, plan_cfg, cem):
    """The plan config's sub_planner, with the policy's cem settings, as a cem_class on
    score_fn (score_sub_planner), and the config's reuse_actions."""
    sub, reuse_actions = score_sub_planner(plan_cfg, frameskip, cem)
    planner = cem_class(
        score_fn,
        wm=wm,
        action_dim=action_dim,
        preprocessor=preprocessor,
        evaluator=None,
        wandb_run=DummyWandbRun(),
        log_filename=None,
        **sub,
    )
    return planner, reuse_actions


def _random_init(predictor):
    """A copy of predictor on the CPU with every weight drawn anew, as ViTPredictor's constructor
    draws it: pos_embedding ~ N(0, 1), each layer by its reset_parameters."""
    member = copy.deepcopy(predictor).cpu()
    for module in member.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    nn.init.normal_(member.pos_embedding)
    return member


def _newest_window(obs_buffer, act_buffer, n, device):
    """The newest real transition's window in the loop's buffer: its last min(n, len) chunk-start
    frames, then the newest segment's end frame, (1, c + 1, ...), and the actions executed from
    the chunk starts, (1, c, action_dim); and the next plan's real frames before its current one,
    the window's newest min(n - 1, c) chunk starts, with their actions."""
    segments = obs_buffer[-n:]
    obs = {  # the chunk starts, then the newest end
        k: torch.cat([o[k][:, :1] for o in segments] + [segments[-1][k][:, 1:]], dim=1)
        for k in segments[0]
    }
    obs = move_to_device(obs, device)
    act = torch.cat(act_buffer[-n:], dim=1).to(device)
    s = max(act.shape[1] - n + 1, 0)
    return obs, act, ({k: v[:, s:-1] for k, v in obs.items()}, act[:, s:])
