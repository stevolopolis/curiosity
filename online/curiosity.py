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
The disagree policies' observe returns the ensemble's variance at the newest real transition,
before the heads train on it; online_train.py logs it as policy/disagreement. Likewise
progress's observe returns p of the transition scored at the chunk's start, as policy/progress.
prederror's observe returns the loss of its head's training at the chunk's start and, on the
transition recorded there, the log error and the head's estimate of it before that training
(policy/head_loss, pred_error, pred_error_head).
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
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from online.policies import _ChunkPolicy, clip_to_arena
from online.stream import model_segment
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
            score = self._rollout_score(z_0, act)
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

    def _rollout_score(self, z_0, act):
        """score_fn of each predicted token: (samples, horizon)."""
        z = self._rollout(act, z_0)
        return self.score_fn(self.wm.visual_prop(z[:, -self.horizon :]).flatten(2))


class _WindowScoreCEM(_PredictionScoreCEM):
    """_PredictionScoreCEM whose score_fn(z, horizon) reads the whole rollout z, the real frames'
    tokens then the predicted ones, each with its action, and scores its last horizon tokens."""

    def _rollout_score(self, z_0, act):
        """score_fn of each predicted token: (samples, horizon)."""
        z = self._rollout(act, z_0)
        return self.score_fn(z, self.horizon)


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
        **kwargs,
    ):
        super().__init__(preprocessor, frameskip, arena_clip, max_action)
        self.cem, self.reuse_actions = _score_cem(
            self._cem_class, self._score, wm, preprocessor, frameskip, action_dim, plan_cfg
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
        """Contact play for the first warmup steps, then _ChunkPolicy's; every chunk start
        records the last chunk's transition and trains the heads."""
        if self._env_step >= self.warmup * self.frameskip:
            return super().act(env, obs)
        if self._env_step % self.frameskip == 0:
            self._start_chunk(obs)
        action = self.contact.act(env, obs)
        executed = clip_to_arena(env, action) if self.arena_clip else action  # as the loop does
        self._contact.append((obs, executed))
        self._env_step += 1
        return action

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
    observe returns the stats of the training at the chunk's start, once: the mean loss of its
    steps (policy/head_loss), and on the transition it recorded (the previous chunk's) the log
    error under the current model (policy/pred_error) and the head's estimate of it before the
    steps (policy/pred_error_head), held out from the head; no head_loss without steps. The
    loop logs them on the chunk's row: the pair is one row behind that row's contact count."""

    def __init__(self, **kwargs):
        super().__init__(n_heads=1, out_dim=1, **kwargs)
        self._store = {}  # the chunk-start frames: visual (uint8), proprio, action executed
        self._end = torch.zeros(0, dtype=torch.long, device=self.device)  # windows' last frames
        self._len = torch.zeros_like(self._end)  # the windows' frames before their last
        self._tokens = None  # the store encoded under the current model, while training
        self._stats = None  # the last training's loss, error and estimate, until observe

    def observe(self, obs_buffer, act_buffer):
        """As the parent does; then the stats of the training at this chunk's start, if one ran
        (none at the first chunk, nor at the next after a jump or a put-back)."""
        super().observe(obs_buffer, act_buffer)
        if self._stats is None:
            return {}
        stats, self._stats = self._stats, None
        return dict(zip(stats, torch.stack(list(stats.values())).tolist()))  # one sync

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
        """Encode the store once for the chunk's batches; take the newest transition's log error
        and the head's estimate of it; then train as the parent does. Keeps them, and the mean
        loss if any step ran, for observe."""
        self._tokens = self._encode_store()
        x, error = self._batch(self._end.new_tensor([len(self._end) - 1]))  # the newest
        with torch.no_grad():
            estimate = self.heads[0](x)  # before this call's steps: held out from the head
        loss = super()._train()
        self._tokens = None  # stale after the next update
        self._stats = {"policy/pred_error": error[0, 0], "policy/pred_error_head": estimate[0, 0]}
        if loss is not None:  # none without steps (train_steps 0)
            self._stats["policy/head_loss"] = loss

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
        z_t = self.wm.visual_only(z)[rows, c - 1].flatten(1)
        x = torch.cat([z_t, self._store["action"][end - 1]], dim=1)
        return x, err.clamp_min(1e-12).log()[:, None]  # a zero error would poison the head

    def _loss(self, x, y):
        return F.mse_loss(self.heads[0](x), y)

    def _score(self, z, a):
        return self.heads[0](torch.cat([z, a], dim=-1))[..., 0]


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

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        """The ensemble's disagreement at the newest real transition, before the heads train on
        it: its score of the newest segment's start frame and action, the pair _record adds at
        the next chunk start. With an empty buffer (a put-back), the parent's."""
        if not obs_buffer:
            return super().observe(obs_buffer, act_buffer)
        obs = move_to_device({k: v[:, :1] for k, v in obs_buffer[-1].items()}, self.device)
        z = self.wm.encode_obs(obs)["visual"].flatten(2)
        return {"policy/disagreement": float(self._score(z, act_buffer[-1].to(self.device)))}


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
        """Add the newest transition (_window) to the replay and return the ensemble's
        disagreement at its z_hat, before the heads train on it. Nothing with an empty
        buffer."""
        window = self._window(obs_buffer, act_buffer)
        if window is None:
            return {}
        ctx, length, y = window
        disagreement = float(self._score(self._predict(ctx, length)))
        self._add(ctx, length, y)
        return {"policy/disagreement": disagreement}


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
        self._progress = None  # p of the transition scored at this chunk start

    def _start_chunk(self, obs):
        """Score the pending transition into the replay, step theta_old toward theta, then
        train the heads."""
        self._progress = None
        if self._pending is not None:  # the stream update has trained on it since observe
            ctx, length, y = self._pending
            with torch.no_grad():
                p = self._log_error(ctx, length, y, self._old) - self._log_error(ctx, length, y)
            self._add(ctx, length, p.view(1, 1))
            self._old.update_parameters(self.wm.predictor)  # the EMA step, after the update
            self._pending, self._progress = None, float(p)
        super()._start_chunk(obs)

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        """Hold the newest transition (_window) until the stream update has trained on it, and
        return the progress of the one scored at this chunk's start. An empty buffer holds
        nothing: no update follows it."""
        self._pending = self._window(obs_buffer, act_buffer)
        return {} if self._progress is None else {"policy/progress": self._progress}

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
    observe returns the score of the newest real transition, before the members train on it, as
    policy/disagreement. For the first `warmup` steps the policy plays contact (contact.yaml's
    ContactPolicy, the same seed); then the random policy's actions until the members have
    trained min_updates times. In a never-reset world (arena_clip) plans and draws alike are
    projected to the actions the env executes (arena_projection)."""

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
        **kwargs,
    ):
        super().__init__(preprocessor, frameskip, arena_clip, max_action)
        self.cem, self.reuse_actions = _score_cem(
            _WindowScoreCEM, self._score, wm, preprocessor, frameskip, action_dim, plan_cfg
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

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        """The members' disagreement at the newest real transition, before they train on it: at
        its window, the buffer's last min(num_hist, len) chunk starts with their actions (the
        newest is the chunk just executed), encoded as finetune does. The window's newest
        min(num_hist - 1, len) frames start the next plan's rollout. Nothing with an empty
        buffer."""
        if not obs_buffer:
            self._hist = None
            return {}
        n = self.wm.num_hist
        obs, act, self._hist = _newest_window(obs_buffer, act_buffer, n, self.device)
        z = self.wm.encode(obs, torch.cat([act, torch.zeros_like(act[:, :1])], dim=1))
        return {"policy/disagreement": float(self._disagreement(z[:, :-1]))}

    def update(self, trainer, obs_seqs, act_seqs):
        """Train the members on the batch the world model's update just trained on: trainer.steps
        steps of each member's optimizer on trainer's prediction loss of the merged batch, its
        latents encoded once, detached. Their dropout draws from their own seeded stream, so the
        world model's RNG is as if they did not train. Returns the members' mean loss at the last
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
        return {"policy/member_loss": float(np.mean(losses))}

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


def _score_cem(cem_class, score_fn, wm, preprocessor, frameskip, action_dim, plan_cfg):
    """The plan config's sub_planner as a cem_class on score_fn, with its horizon in model steps,
    and the config's reuse_actions."""
    path = Path(__file__).resolve().parents[1] / "conf" / plan_cfg
    plan = OmegaConf.load(path).planner
    sub = OmegaConf.to_container(plan.sub_planner)
    del sub["target"]
    sub["horizon"] //= frameskip  # env steps -> model steps, as GoalPolicy gets it
    cem = cem_class(
        score_fn,
        wm=wm,
        action_dim=action_dim,
        preprocessor=preprocessor,
        evaluator=None,
        wandb_run=DummyWandbRun(),
        log_filename=None,
        **sub,
    )
    return cem, plan.reuse_actions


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
