"""Exploration policies: CEM, as GoalPolicy runs it, maximizing a learned intrinsic score.

At each chunk start the policy records its last transition (z_t, a_t, z_{t+1}): the visual
latents of two chunk starts, encoded by the current world model, and the model action between
them. Heads on (z, a) train on a FIFO replay of these transitions, and CEM maximizes their score
summed over each imagined rollout from the current frame:
- prederror: one head predicts the log of the world model's one-step prediction error on the
  visual dims. Its replay keeps each transition's frames and actions instead, and each chunk
  re-encodes them, so z_t and the error are the current model's as it adapts;
- disagree_ensemble: Plan2Explore with full predictors. Members of the world model's predictor's
  architecture, each randomly initialized, predict the next token from a window of tokens; they
  train in the stream's update, after the world model, on its batch (update). CEM rolls out with
  the world model from the last num_hist real frames and maximizes the members' variance at each
  imagined token's visual part.
prederror's observe returns the loss of its head's training at the chunk's start
(policy/prederror/head_loss, which online_train.py logs) and the head's estimate, before that
training, of the log error of the transition recorded there, the last chunk's
(policy/prederror/log_z_loss, which online_train.py puts on that chunk's row).
disagree_ensemble's update returns each member's loss (policy/ensemble/member_loss/<k>).
For the first `warmup` steps the policy plays contact (contact.yaml's ContactPolicy, the same
seed); each contact chunk's model action is made from the env actions the loop executes, as the
loop makes it (model_segment), so the heads learn from the warm-up too. Then it plans with CEM,
on untrained heads if no transition is in yet. It executes each plan's first execute_steps model
steps before the next; prederror still records and trains at every chunk start.
In a never-reset world (arena_clip) the plans are projected to the actions the env executes
(arena_projection), so the heads learn from those. With max_action, they are capped first
(cap_projection).
The heads take nothing from the world model's gradients or RNG: they init and sample from their
own seeded RNG.
Every explorer here and in novelty.py and ngu.py also scores real paths as its CEM scores imagined
ones (_ScorePolicy._real): the true score map's (online/trajectory.py's cem_score_map_true) and
the executed first model step's (cem_score_first_true).
"""

import copy
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from online.explorers.base import _ChunkPolicy, clip_to_arena
from online.explorers.dns import _refit
from online.stream import model_segment
from online.trajectory import LONG_HORIZON
from plan import DummyWandbRun
from planning.cem import CEMPlanner
from utils import aggregate_dct, move_to_device

_ENCODE_FRAMES = 128  # frames per encoder call in PredErrorPolicy: ~15 MB of activations each


class _ScoreCEM(CEMPlanner):
    """CEMPlanner that maximizes score_fn(z, a), summed over each rollout's steps, instead of a
    goal objective: plan's obs_g is unused. score_fn reads the rollout's visual latents, the
    current frame's then the predicted ones, (samples, T + 1, dim), and its actions, (samples, T,
    action_dim), and scores each step: (samples, T). Its rollouts, and its subclasses', go
    through _rollout, which replays them from CUDA graphs on a GPU.
    With a recorder keeping fields, plan also records the returned plan's first model step's term
    of its score (cem_score_first) and, on a probe row (recorder.probing), each scored batch's
    samples extended to LONG_HORIZON model steps with each step's score (_extend): the steps past
    the horizon draw from the CEM's own generator, seeded by seed, and the ranking, the refit and
    the plan read the batch's own rollout alone. With dns_k, only exploration changes:
    keep the best plan and select parents by distance to equally or better scoring rollouts."""

    def __init__(self, score_fn, seed, dns_k=None, **kwargs):
        super().__init__(objective_fn=None, **kwargs)
        if dns_k is not None:
            if type(dns_k) is not int or dns_k < 1 or not 2 <= self.topk <= self.num_samples:
                raise ValueError("DNS needs a positive integer k and 2 <= topk <= num_samples")
            if score_fn is None:
                raise ValueError("DNS needs a rollout score")
        self.dns_k = dns_k
        self.score_fn = score_fn
        self._graphs = {}  # per input shape: the graph, its static inputs and its output
        self._long_rng = torch.Generator().manual_seed(seed)  # the extensions' steps
        self._probing, self._project = False, None  # set while plan runs

    def plan(self, obs_0, obs_g, actions=None, step=None, active=None, project=None):
        """CEMPlanner's plan; with a recorder keeping fields, its records of the plan's first
        model step and, on a probe row, of the extended samples."""
        recording = self.recorder is not None and self.recorder.fields
        self._probing, self._project = recording and self.recorder.probing(), project
        if self.dns_k is None:
            plan, valid = super().plan(obs_0, obs_g, actions, step, active, project)
        else:
            if active is not None or len(obs_0["visual"]) != 1:
                raise ValueError("DNS plans one exploration stream")
            plan = self._dns_plan(obs_0, obs_g, actions, project)
            valid = np.full(1, np.inf)
        self._probing, self._project = False, None
        if recording:
            goals = torch.arange(len(plan), device=plan.device)
            if active is not None:
                goals = goals[torch.as_tensor(active, device=plan.device)]
            z_obs_0, _ = self._encoded(obs_0, obs_g)
            with self._inference(z_obs_0):
                first = self._step_scores(z_obs_0, plan[goals][:, None], goals)[:, 0]
            self.recorder.record_first(goals, first)
        return plan, valid

    @torch.no_grad()
    def _dns_plan(self, obs_0, obs_g, actions, project):
        """Draw the usual CEM budget. Return the highest scoring candidate seen."""
        z_0, _ = self._encoded(obs_0, obs_g)
        mu, sigma = self.init_mu_sigma(obs_0, actions)
        center, sd = mu[:, None].to(self.device), sigma[:, None].to(self.device)
        g = torch.arange(1, device=self.device)
        parents = None
        for _ in range(self.opt_steps):
            noise = torch.randn(self.num_samples, self.horizon, self.action_dim)
            action = noise.to(self.device)[None] * sd + center
            action[:, 0] = center[:, 0]
            if project is not None:
                action = project(action)
            scores, z = self._scored_rollout(z_0, action, g)
            desc = self.wm.visual_only(z[:, -self.horizon:]).flatten(1).float()[None]
            loss = -scores.sum(1)[None]
            parents, center, sd = _refit(action, loss, desc, parents, self.topk, self.dns_k)
            if self._probing:
                self._extend(z_0, action, g)
            if self.recorder is not None:
                self.recorder.record(g, action, loss)
        if not parents[1][:, 0].isfinite().all():
            raise ValueError("DNS found no finite plan")
        plan = self._projected(parents[0][:, 0], g, project)
        if self.recorder is not None:
            self.recorder.planned(plan, g)
        return plan

    def _rollout_loss(self, z_obs_0, z_obs_g, action, g, step):
        """Minus the summed score of every sample of goals g: (len(g), samples). On a probe
        row's plan, also the samples extended (_extend), after."""
        score = self._step_scores(z_obs_0, action, g)
        if self._probing:
            self._extend(z_obs_0, action, g)
        return -score.sum(dim=1).view(len(g), -1)

    def _step_scores(self, z_obs_0, action, g):
        """score_fn of each step of every sample of goals g, action (len(g), samples, T,
        action_dim): (len(g) * samples, T)."""
        return self._scored_rollout(z_obs_0, action, g)[0]

    def _scored_rollout(self, z_obs_0, action, g):
        """Per-step scores and the rollout they came from, including its real context."""
        z_0 = {k: v[g].repeat_interleave(action.shape[1], dim=0) for k, v in z_obs_0.items()}
        act = action.flatten(0, 1)
        with torch.no_grad():
            z = self._rollout(act, z_0)
            i_z_obses, _ = self.wm.separate_emb(z)
            return self.score_fn(i_z_obses["visual"].flatten(2), act), z

    def _extend(self, z_obs_0, action, g):
        """Hand the recorder the samples of goals g, action (len(g), samples, T, action_dim),
        extended to LONG_HORIZON model steps, and each step's score: the steps past T are
        N(0, var_scale) draws of the CEM's own generator, the prior CEM samples a new step from,
        projected as plan projects its samples; the samples' own steps are kept. A sample of
        LONG_HORIZON steps or more keeps its first LONG_HORIZON."""
        b, n, t, d = action.shape
        long = action[:, :, :LONG_HORIZON]
        if t < LONG_HORIZON:  # draw the tail
            extra = torch.randn(b, n, LONG_HORIZON - t, d, generator=self._long_rng)
            long = torch.cat([action, (extra * self.var_scale).to(action)], dim=2)
            if self._project is not None:  # the tail projected from where the samples' end
                long = torch.cat([action, self._project(long)[:, :, t:]], dim=2)
        scores = self._step_scores(z_obs_0, long, g).view(b, n, -1)
        self.recorder.record_long(g, long, scores)

    @torch.no_grad()
    def _rollout(self, act, z_0):
        """wm.rollout's z from the encoded frames z_0 under the actions act. On a GPU, a replay of
        the CUDA graph captured at the first call of each input shape: the same kernels on the
        same weights (the update steps them in place), so the same z, without a launch per
        kernel. Eager on the CPU, and with the predictor's dropout on, whose draws a replay
        would not repeat."""
        # Separate graph pools for the 1, 5 and 20 step calls exceed DINO's memory budget.
        if (act.device.type != "cuda" or self.wm.predictor.training
                or hasattr(self.wm, "encoder_image_size")):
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

    def _scored_rollout(self, z_obs_0, action, g):
        z_0, act = self._start(z_obs_0, action, g)
        with torch.no_grad():
            z = self._rollout(act, z_0)
            return self._rollout_score(z, action.shape[2]), z

    def _start(self, z_obs_0, action, g):
        """wm.rollout's start for every sample of goals g: the real frames, hist's then the
        current one, (len(g) * samples, m + 1, ...), and the actions, the executed ones from
        hist's frames then the sample's, (len(g) * samples, m + T, action_dim)."""
        n = action.shape[1]
        z_0 = {k: v[g] for k, v in z_obs_0.items()}
        act = action.flatten(0, 1)
        if self.hist is not None:  # the real frames first, with the actions executed from them
            z_h, act_h = self.hist
            z_0 = {k: torch.cat([z_h[k], v], dim=1) for k, v in z_0.items()}
            act = torch.cat([act_h.expand(len(act), -1, -1), act], dim=1)
        z_0 = {k: v.repeat_interleave(n, dim=0) for k, v in z_0.items()}
        return z_0, act

    def _rollout_score(self, z, horizon):
        """score_fn of each of the rollout's horizon predicted tokens: (samples, horizon)."""
        return self.score_fn(self.wm.visual_prop(z[:, -horizon:]).flatten(2))


class _WindowScoreCEM(_PredictionScoreCEM):
    """_PredictionScoreCEM whose score_fn(z, horizon) reads the whole rollout z, the real frames'
    tokens then the predicted ones, each with its action, and scores its last horizon tokens."""

    def _rollout_score(self, z, horizon):
        """score_fn of each of the rollout's horizon predicted tokens: (samples, horizon)."""
        return self.score_fn(z, horizon)


class _ScorePolicy(_ChunkPolicy):
    """_ChunkPolicy that plans with an exploration CEM and scores real paths as its CEM scores
    imagined ones: _real, the true score map's (online/trajectory.py's cem_score_map_true), and
    real_first, the executed first model step's (cem_score_first_true). Every chunk start's
    score map sets its real context first (_score_map), whether or not CEM plans there, and a
    plan's first model step is kept in _first (_executed): a chunk that executes a plan's later
    model step has none. Subclasses implement _real_hist() and _real_scores(z, horizon)."""

    def __init__(
        self, wm, preprocessor, frameskip, arena_clip=False, max_action=None, execute_steps=1
    ):
        super().__init__(preprocessor, frameskip, arena_clip, max_action, execute_steps)
        self.wm = wm
        self.device = next(wm.parameters()).device
        self._context, self._first = None, None

    def _score_map(self, obs):
        """_ChunkPolicy's, with the true map: set the chunk start's real context, then record the
        maps. A subclass sets its objective's state (hist) before it."""
        self._set_real(obs)
        obs_0 = {k: v[None, None] for k, v in obs.items()}
        self.cem.record_score_map(obs_0, obs_0, self._project, real=self._real)  # the maps
        return obs_0

    def _executed(self, actions):
        """_ChunkPolicy's; keep the plan's first model step for real_first."""
        steps = super()._executed(actions)
        self._first = steps[:, :1]
        return steps

    def real_first(self, obs):
        """The real score of the model step executed from the last chunk start, if CEM planned
        it there (None if not), obs the frame after it: online_train.py takes it after the chunk,
        before observe and the update, so the models are the ones that scored the plan."""
        if self._first is None:
            return None
        plan, self._first = self._first, None
        return float(self._real(plan, obs["visual"][None, None], obs["proprio"][None, None])[0, 0])

    @torch.no_grad()
    def _set_real(self, obs):
        """Keep the chunk start's real context: the tokens of the real frames before it
        (_real_hist; None for none) and its frame's encode_obs, under the current model."""
        self._context = self._real_hist(), self._encode_real(
            obs["visual"][None, None], obs["proprio"][None, None]
        )

    @torch.no_grad()
    def _real(self, plans, frames, proprio):
        """The arm's real score of each step of each plan from the chunk start, plans (b, T,
        action_dim) normalized: _real_scores of the real tokens, the context's then the chunk
        start's and those of the frames after each model step, (b, T, h, w, 3) uint8 with the
        proprio there (b, T, proprio dim), as the env gives them, each token with the plan's
        action from it (zero after the last): (b, T)."""
        hist, z_0 = self._context
        b, t = plans.shape[:2]
        z = self._encode_real(frames, proprio)
        z = {k: torch.cat([z_0[k].expand(b, *z_0[k].shape[1:]), v], dim=1) for k, v in z.items()}
        plans = plans.to(self.device)
        tokens = self.wm.encode(None, torch.cat([plans, torch.zeros_like(plans[:, :1])], 1), z)
        if hist is not None:
            tokens = torch.cat([hist.expand(b, *hist.shape[1:]), tokens], dim=1)
        return self._real_scores(tokens, t)

    def _encode_real(self, frames, proprio):
        """encode_obs of real frames (b, t, h, w, 3) uint8, transformed on the device as the
        novelty memory's are, with their proprio (b, t, proprio dim) as the env gives it."""
        visual = self.preprocessor.preprocess_obs_visual(torch.as_tensor(frames).to(self.device))
        proprio = self.preprocessor.normalize_proprios(torch.as_tensor(proprio))
        obs = {"visual": self.preprocessor.transform(visual), "proprio": proprio.to(self.device)}
        return self.wm.encode_obs(obs)


class _CuriosityPolicy(_ScorePolicy):
    """Records transitions, trains the heads after each chunk and plans with CEM on their
    score. Subclasses implement the replay, _add_frame(obs) (keep a chunk-start frame),
    _record() (add the last transition), _replay_len() and _batch(idx) (the inputs (z, a), or z
    alone without action_input, and targets of the transitions idx), and the heads' _loss(x, y)
    and _score(z, a). A new target
    in a world that did not change leaves the policy as it was; only a jump (task["jumped"]) drops
    the plan's memo and the transition in progress. A put-back, which leaves the loop's buffer
    empty at observe, drops the transition in progress."""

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
        train_steps,
        batch_size,
        lr,
        warmup,
        contact,
        action_input=True,
        recent_batch=0,
        arena_clip=False,
        max_action=None,
        cem=None,
        execute_steps=1,
        **kwargs,
    ):
        super().__init__(wm, preprocessor, frameskip, arena_clip, max_action, execute_steps)
        if not 0 <= recent_batch <= batch_size:
            raise ValueError(f"policy.recent_batch must lie in [0, batch_size {batch_size}]; "
                             f"got {recent_batch}")
        self.cem, self.reuse_actions = _score_cem(
            _ScoreCEM, wm, preprocessor, frameskip, action_dim, plan_cfg, cem, execute_steps,
            score_fn=self._score, seed=seed,
        )
        self.contact = hydra.utils.instantiate(contact, seed=seed)  # as a contact run builds it
        self.warmup = warmup
        self.action_dim = action_dim
        self.replay_size = replay_size
        self.train_steps = train_steps
        self.batch_size = batch_size
        self.recent_batch = recent_batch
        z_dim = wm.encoder.emb_dim
        if getattr(wm.encoder, "feature_key", None) == "x_norm_patchtokens":
            side = wm.encoder_image_size // wm.encoder.patch_size
            if getattr(wm.encoder, "projector_name", None) == "global":
                side = wm.encoder.projector.pool_hw
            z_dim *= side ** 2
        self.action_input = action_input
        in_dim = z_dim + action_dim if action_input else z_dim  # (z, a), or z alone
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
        self._rng = torch.Generator().manual_seed(seed)  # the heads' batches
        self._memo, self._acts = None, []
        self._env_step, self._contact = 0, []  # the contact chunk played: (obs, env action)s

    def set_task(self, task):
        super().set_task(task)
        self.contact.set_task(task)
        if task["jumped"]:  # the env restarts or the world changes: no transition spans it
            self._memo = None
            self._drop_transition()

    def observe(self, obs_buffer, act_buffer):
        """As the parent does; an empty buffer (a put-back) also drops the transition in
        progress, which would span the jump."""
        super().observe(obs_buffer, act_buffer)
        if not obs_buffer:
            self._drop_transition()
        return {}

    def _drop_transition(self):
        """Forget the actions of the transition in progress, and the warm-up's contact chunk."""
        self._acts = []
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
        del self._acts[: -self.wm.num_hist]
        self._add_frame(obs)
        if self._acts:  # the last chunk's transition is complete
            self._record()
            self._train()

    def _next_step(self, env, obs):
        """_ChunkPolicy's; the model step is the action of the transition from this chunk
        start."""
        step = super()._next_step(env, obs)
        self._acts.append(step.to(self.device))
        return step

    def _plan(self, obs):
        """CEM's plan from the current frame."""
        obs_0 = self._score_map(obs)
        actions, _ = self.cem.plan(
            obs_0=obs_0, obs_g=obs_0, actions=self._memo, project=self._project
        )
        return self._executed(actions)

    def _train(self):
        """train_steps Adam steps, each on a batch of the replay (_draw; all of it while smaller).
        Returns their mean loss, a detached tensor on the heads' device (no sync); None for no
        steps."""
        losses = []
        for _ in range(self.train_steps):
            loss = self._loss(*self._batch(self._draw().to(self.device)))
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            losses.append(loss.detach())
        return torch.stack(losses).mean() if losses else None

    def _draw(self):
        """A batch's transitions, from the seeded generator: the newest recent_batch first, all
        of them, then batch_size - recent_batch drawn uniformly without replacement from the
        whole replay, which may draw some of the newest again; all of the replay, in a drawn
        order, while it holds fewer than batch_size. recent_batch 0 draws them all, as before
        the setting: (min(batch_size, len),)."""
        n = self._replay_len()
        x = self.recent_batch if n >= self.batch_size else 0  # a smaller replay: all of it
        rest = torch.randperm(n, generator=self._rng)[: self.batch_size - x]
        return torch.cat([torch.arange(n - x, n), rest])

    def _predict(self, z, n):
        """z_hat: the visual part of the prediction at the last real frame of each window z,
        right-padded to num_hist frames, of n frames, as wm.predict makes it; exact under the
        frame-causal mask: (b, dim)."""
        z_pred = self.wm.predictor(z.flatten(1, 2)).unflatten(1, z.shape[1:3])  # as wm.predict
        z_pred = self.wm.visual_only(z_pred)
        return z_pred[torch.arange(len(z), device=self.device), n - 1].flatten(1)


class PredErrorPolicy(_CuriosityPolicy):
    """One head e(z, a) regresses the log of the world model's one-step prediction error on
    the transition, over the visual dims; CEM maximizes e summed over the rollout. Both z_t and
    the error are the current model's: the replay keeps each transition's window as indices into
    a store of the chunk-start frames (images as uint8, each stored once for every window that
    holds it) and the actions executed from them. Each chunk's training encodes the store under
    the current model, which changes between chunks only, and each batch predicts from its
    windows' tokens.
    observe returns the stats of the training at the chunk's start: the mean loss of its steps
    (policy/prederror/head_loss; none without steps), and the head's estimate before the steps,
    held out from the head, of the log error of the transition it recorded, the last chunk's
    (policy/prederror/log_z_loss: online_train.py puts it on that chunk's row); NaN where no
    training ran (the first chunk, and the next after a jump or a put-back).
    Each of a chunk's train_steps batches holds batch_size transitions drawn uniformly without
    replacement from the replay (all of it while smaller). With recent_batch x > 0
    (prederror_recent_mix, prederror_no_action_recent_mix), it holds the newest x transitions,
    all of them, and batch_size - x drawn so from the whole replay, which may draw some of the
    newest x again (_draw).
    Without action_input (prederror_no_action) the head reads one frame's visual latent alone,
    e(z_{t+1}), and regresses the log error of the transition that arrived at it; CEM scores each
    predicted frame 1..T, not the real start frame. This is the timing of Plan2Explore's own
    prediction-error baseline (Sekar et al. 2020: its reward_int head on the model state, the
    world model's loss at that step as target) and of DreamerV2's ModelLoss (Hafner et al. 2021:
    a head on feat, the step's KL as target). What still differs: the target is the log error;
    the head reads one frame, with no recurrent state; the error is a JEPA predictor's MSE, not
    an ELBO term or a KL."""

    def __init__(self, **kwargs):
        super().__init__(n_heads=1, out_dim=1, **kwargs)
        self._store = {}  # the chunk-start frames: visual (uint8), proprio, action executed
        self._end = torch.zeros(0, dtype=torch.long, device=self.device)  # windows' last frames
        self._len = torch.zeros_like(self._end)  # the windows' frames before their last
        self._tokens = None  # the store encoded under the current model, while training
        self._stats = None  # the last training's loss, error and estimate, until observe

    def observe(self, obs_buffer, act_buffer):
        """As the parent does; then the stats of the training at this chunk's start: the last
        chunk's estimate, NaN if no training ran, and the head's loss if it took steps."""
        super().observe(obs_buffer, act_buffer)
        if self._stats is None:
            return {"policy/prederror/log_z_loss": float("nan")}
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
        """Encode the store once for the chunk's batches; take the head's estimate of the newest
        transition's log error; then train as the parent does. Keeps it, and the mean loss if
        any step ran, for observe. Returns the newest transition's log error, its target: a
        tensor on the heads' device (no sync)."""
        self._tokens = self._encode_store()
        x, y = self._batch(self._end.new_tensor([len(self._end) - 1]))  # the newest
        with torch.no_grad():
            estimate = self.heads[0](x)  # before this call's steps: held out from the head
        loss = super()._train()
        self._tokens = None  # stale after the next update
        self._stats = {"policy/prederror/log_z_loss": estimate[0, 0]}
        if loss is not None:  # none without steps (train_steps 0)
            self._stats["policy/prederror/head_loss"] = loss
        return y[0, 0]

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
        as AdaJEPA's prediction loss computes it, on the visual dims alone: the proprio is the
        agent's own position."""
        n = self.wm.num_hist
        end, c = self._end[idx], self._len[idx]
        frames = (end - c)[:, None] + torch.arange(n + 1, device=self.device)  # right-padded
        z = self._tokens[frames.clamp_max(len(self._tokens) - 1)]  # padding past the newest
        rows = torch.arange(len(idx), device=self.device)
        z_next = self.wm.visual_only(z)[rows, c].flatten(1)
        err = F.mse_loss(self._predict(z[:, :n], c), z_next, reduction="none").mean(dim=1)
        x = z_next  # without action_input: the frame the transition arrived at
        if self.action_input:  # (z_t, a_t): the frame it left, the action taken there
            z_t = self.wm.visual_only(z)[rows, c - 1].flatten(1)
            x = torch.cat([z_t, self._store["action"][end - 1]], dim=1)
        return x, err.clamp_min(1e-12).log()[:, None]  # a zero error would poison the head

    def _loss(self, x, y):
        return F.mse_loss(self.heads[0](x), y)

    def _score(self, z, a):
        """e at each step t, z (samples, T + 1, dim), a (samples, T, action_dim): e(z_t, a_t), or
        e(z_{t+1}) without action_input."""
        if self.action_input:
            return self.heads[0](torch.cat([z[:, :-1], a], dim=-1))[..., 0]  # frame t, action t
        return self.heads[0](z[:, 1:])[..., 0]  # the predicted frames 1..T

    def _real_hist(self):
        """The tokens of the real frames before the chunk start in its transition's window, the
        newest min(num_hist - 1, len) under the current model, each with the action executed
        from it: (1, h, 1, dim); None for none. At the chunk start, after _start_chunk."""
        h = min(len(self._acts), self.wm.num_hist - 1)
        if not h:
            return None
        frame = {k: v[-h - 1 : -1][None] for k, v in self._store.items()}
        visual = self.preprocessor.preprocess_obs_visual(frame["visual"])
        obs = {"visual": self.preprocessor.transform(visual), "proprio": frame["proprio"]}
        return self.wm.encode(obs, frame["action"])

    def _real_scores(self, z, horizon):
        """The actual log one-step error of each of the real tokens z's (b, m, 1, dim) last
        horizon, on the visual dims, from the up to num_hist tokens before it, as _batch
        computes the head's target: (b, horizon)."""
        n, end, err = self.wm.num_hist, z.shape[1], []
        for t in range(end - horizon, end):
            pred = self.wm.visual_only(self.wm.predict(z[:, max(t - n, 0) : t])[:, -1])
            true = self.wm.visual_only(z[:, t])
            err.append(F.mse_loss(pred.flatten(1), true.flatten(1), reduction="none").mean(1))
        return torch.stack(err, dim=1).clamp_min(1e-12).log()


class EnsembleDisagreePolicy(_ScorePolicy):
    """Plan2Explore with full predictors. n_members predictors of the world model's predictor's
    architecture, each randomly initialized (_random_init) from the policy's seeded RNG, predict
    the next token from a window of up to num_hist tokens.
    - Training (update): after each stream update that trains the world model, on its batch: as
      many steps (trainer.steps) of its prediction loss (AdaJEPA's sliding window, which under
      updater=full is z_loss on the same windows), on the latents of the world model's current
      encoder, detached. Each member has its own optimizer, of the class the update gives the
      predictor, at member_lr (null: the predictor's lr), kept for the run. A frozen model
      (updater.steps=0) trains no member. disagree_ensemble_p2e_lr sets member_lr to
      Plan2Explore's 6e-4 (Sekar et al. 2020: the ensemble's loss joins the world model's,
      Adam at model_lr 6e-4).
    - Score: CEM rolls out with the world model's predictor from the last num_hist real frames;
      at each imagined token, the members' variance (mean over its visual dims) of their
      predictions of it from the window before it, summed over the rollout.
    observe keeps the newest real frames, which start the next plan's rollout. For the first
    `warmup` steps the policy plays contact (contact.yaml's ContactPolicy, the same seed), whose
    chunks the members train on as on any; then CEM, on untrained members if no update has
    trained them yet. In a never-reset world (arena_clip) the plans are projected to the actions
    the env executes (arena_projection)."""

    def __init__(
        self,
        wm,
        preprocessor,
        frameskip,
        action_dim,
        seed,
        plan_cfg,
        n_members,
        warmup,
        contact,
        member_lr=None,
        arena_clip=False,
        max_action=None,
        cem=None,
        execute_steps=1,
        **kwargs,
    ):
        super().__init__(wm, preprocessor, frameskip, arena_clip, max_action, execute_steps)
        self.cem, self.reuse_actions = _score_cem(
            _WindowScoreCEM, wm, preprocessor, frameskip, action_dim, plan_cfg, cem,
            execute_steps, score_fn=self._score, seed=seed,
        )
        self.contact = hydra.utils.instantiate(contact, seed=seed)  # as a contact run builds it
        self.warmup = warmup
        self.member_lr = member_lr
        with torch.random.fork_rng(devices=[]):  # the members' init; the global RNG resumes after
            torch.default_generator.manual_seed(seed)
            self.members = nn.ModuleList(_random_init(wm.predictor) for _ in range(n_members))
        self.members.to(self.device).requires_grad_(True).eval()
        self._optimizers = None  # one per member, built at the first update
        self._dropout_rng = torch.Generator(self.device).manual_seed(seed).get_state()
        self._memo, self._hist, self._env_step = None, None, 0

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

    def _score_map(self, obs):
        """Set the rollout's real frames, the last num_hist, under the current encoder; then
        _ChunkPolicy's."""
        self.cem.hist = None
        if self._hist is not None:
            obs_h, act_h = self._hist
            with torch.no_grad():
                self.cem.hist = (self.wm.encode_obs(obs_h), act_h)  # under the current encoder
        return super()._score_map(obs)

    def _plan(self, obs):
        """CEM's plan, rolled out from the last num_hist real frames."""
        obs_0 = self._score_map(obs)
        actions, _ = self.cem.plan(
            obs_0=obs_0, obs_g=obs_0, actions=self._memo, project=self._project
        )
        return self._executed(actions)

    def observe(self, obs_buffer, act_buffer):
        """As the parent does; keep the newest real transition's window's newest
        min(num_hist - 1, len) chunk starts, with their actions, to start the next plan's
        rollout (_newest_window); none with an empty buffer."""
        super().observe(obs_buffer, act_buffer)
        self._hist = None
        if obs_buffer:
            self._hist = _newest_window(obs_buffer, act_buffer, self.wm.num_hist, self.device)[2]

    def update(self, trainer, obs_seqs, act_seqs):
        """Train the members on the batch the world model's update just trained on: trainer.steps
        steps of each member's optimizer on trainer's prediction loss of the merged batch, its
        latents encoded once, detached. Their dropout draws from their own seeded stream, so the
        world model's RNG is as if they did not train. Returns each member's loss at the last
        step."""
        if self._optimizers is None:  # the class the update gives the predictor, at member_lr
            self._optimizers = [trainer.predictor_optimizer(m.parameters(), lr=self.member_lr)
                                for m in self.members]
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
                    optimizer.zero_grad()
                    total = 0
                    for part in z.split(getattr(trainer, "microbatch", None) or len(z)):
                        loss = trainer._prediction_loss(part, predictor=member)
                        weighted = loss * (len(part) / len(z))
                        weighted.backward()
                        total = total + weighted.detach()
                    optimizer.step()
                    losses.append(total.item())
            self._dropout_rng = rng.get_state()
        self.members.eval()
        return {f"policy/ensemble/member_loss/{k}": loss for k, loss in enumerate(losses)}

    def _score(self, z, horizon):
        """_disagreement at each of the rollout's last horizon tokens, from the up to num_hist
        tokens before it, as wm.rollout predicts it: (samples, horizon)."""
        n, end = self.wm.num_hist, z.shape[1]
        windows = [z[:, max(t - n, 0) : t] for t in range(end - horizon, end)]
        return torch.stack([self._disagreement(w) for w in windows], dim=1)

    def _real_hist(self):
        """The tokens of the plan's real frames before the chunk start (cem.hist), each with the
        action executed from it: (1, h, 1, dim); None for none."""
        if self.cem.hist is None:
            return None
        z_h, act_h = self.cem.hist
        return self.wm.encode(None, act_h, z_h)

    def _real_scores(self, z, horizon):
        """The members' variance at each of the real tokens z's (b, m, 1, dim) last horizon, from
        the real tokens before it, as _score reads an imagined rollout: (b, horizon)."""
        return self._score(z, horizon)

    def _disagreement(self, window):
        """The members' variance (mean over dims) of their predictions of the token after window,
        (b, c, p, d), its visual part: (b,). The proprio is the agent's own position."""
        preds = [self.wm.predict(window, m)[:, -1:] for m in self.members]
        return torch.stack([self.wm.visual_only(p).flatten(1) for p in preds]).var(dim=0).mean(-1)


def _score_cem(
    cem_class, wm, preprocessor, frameskip, action_dim, plan_cfg, cem, execute_steps, **kwargs
):
    """The plan config's sub_planner, with the keys cem (policy.cem) overrides, as a cem_class
    (kwargs: its own, e.g. score_fn), with its horizon in model steps, and the config's
    reuse_actions. The horizon is in env steps, as the sub_planner's: a multiple of frameskip.
    A key the sub_planner lacks raises KeyError; another horizon, ValueError; so does an
    execute_steps (policy.execute_steps) other than an int from 1 to the horizon in model
    steps."""
    path = Path(__file__).resolve().parents[2] / "conf" / plan_cfg
    plan = OmegaConf.load(path).planner
    sub = OmegaConf.to_container(plan.sub_planner)
    del sub["target"]
    cem = dict(cem or {})
    unknown = set(cem) - set(sub) - {"dns_k"}
    if unknown:
        raise KeyError(f"policy.cem: not keys of {plan_cfg}'s sub_planner: {sorted(unknown)}")
    sub.update(cem)
    if sub["horizon"] % frameskip:
        raise ValueError(f"policy.cem.horizon: {sub['horizon']} env steps, not a multiple of "
                         f"frameskip ({frameskip})")
    sub["horizon"] //= frameskip  # env steps -> model steps, as GoalPolicy gets it
    if type(execute_steps) is not int or not 1 <= execute_steps <= sub["horizon"]:
        raise ValueError(f"policy.execute_steps: {execute_steps}, not an int from 1 to the CEM's "
                         f"horizon in model steps ({sub['horizon']})")
    planner = cem_class(
        wm=wm,
        action_dim=action_dim,
        preprocessor=preprocessor,
        evaluator=None,
        wandb_run=DummyWandbRun(),
        log_filename=None,
        **kwargs,
        **sub,
    )
    return planner, plan.reuse_actions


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
