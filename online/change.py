"""Prediction-change exploration: CEM, as GoalPolicy runs it, maximizing how far adaptation has
moved the world model's own predictions, summed over each imagined rollout. Learning progress
without a head: progress (online/curiosity.py's ProgressPolicy) trains a head to regress the loss
change log L(theta_old) - log L(theta) of real transitions; change scores an imagined transition
by the change of the prediction itself,
    c(w, a) = |f_theta(w, a) - f_theta_old(w, a)|^2, the mean over a token's visual and proprio
    dims (visual_prop: 394).
- f: the predictor's next token from the window w of up to num_hist tokens, each frame's action
  in a embedded by the action encoder and set into its token, as wm.rollout sets it.
- theta: the world model as the stream update leaves it. theta_old: progress's EMA of it (_ema,
  the same gamma), stepped as progress steps it, theta_old <- gamma theta_old + (1 - gamma)
  theta, at each chunk start after observe took a transition: after that chunk's update under
  update_every 1 (a step whether or not the update trained). It covers the modules the step
  reads besides the encoder: the predictor and the action encoder. The encoder (visual and
  proprio, encode_obs) makes the window's real tokens; the imagined ones are theta's
  predictions; both nets read those tokens.
- The rollout is theta's, from the last num_hist real frames with their executed actions
  (_PredictionScoreCEM). At each imagined step both nets predict the next token from the same
  window and actions; CEM maximizes the sum over the horizon.
A frozen model (updater.steps=0) has theta_old = theta, so c = 0 everywhere. No heads and no
replay: the signal is the model's own, so the policy could run at test time.
For the first `warmup` steps (none by default) the policy plays contact (contact.yaml's
ContactPolicy, the same seed); then, until theta_old has stepped min_updates times, it draws the
random policy's actions (its own seeded RNG). In a never-reset world (arena_clip) plans and draws
alike are projected to the actions the env executes (arena_projection).
observe returns c of the newest real transition at its executed action, under theta and
theta_old as they planned it; online_train.py logs it as policy/change.
"""

from pathlib import Path

import hydra
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from online.curiosity import _ema, _newest_window, _PredictionPolicy, _PredictionScoreCEM
from online.policies import _ChunkPolicy
from plan import DummyWandbRun


class _ChangeCEM(_PredictionScoreCEM):
    """_PredictionScoreCEM whose score at each imagined step is c, under the policy's theta_old
    (old, an AveragedModel of the predictor and the action encoder), instead of a score_fn."""

    _predict = _PredictionPolicy._predict  # z_hat at each right-padded window's last frame

    def __init__(self, **kwargs):
        super().__init__(score_fn=None, **kwargs)
        self.old = None  # theta_old, set by ChangePolicy

    def _rollout_score(self, z_0, act):
        """c at each imagined step: frame t carries a_t, and its window of up to num_hist
        rollout tokens predicts frame t + 1: (samples, horizon)."""
        _, z = self.wm.rollout(obs_0=None, act=act, z_obs_0=z_0)
        n, m = self.wm.num_hist, z_0["visual"].shape[1] - 1  # m: real frames before the current
        steps = range(m, m + self.horizon)
        windows = torch.cat([_pad(z[:, max(t + 1 - n, 0) : t + 1], n) for t in steps])
        acts = torch.cat([_pad(act[:, max(t + 1 - n, 0) : t + 1], n) for t in steps])
        frames = torch.tensor([min(t + 1, n) for t in steps], device=self.device)
        c = self._change(windows, acts, frames.repeat_interleave(len(act)))
        return c.view(self.horizon, len(act)).T

    def _change(self, z, act, n):
        """c of the next token after each window z (b, num_hist, 1, d), right-padded, of n
        frames, with its frames' actions act (b, num_hist, action_dim): (b,)."""
        old = self.old.module
        new = self._predict(_with_actions(self.wm, z, self.wm.action_encoder(act)), n)
        was = _with_actions(self.wm, z, old.action_encoder(act))
        return (new - self._predict(was, n, old.predictor)).pow(2).mean(dim=-1)


class ChangePolicy(_ChunkPolicy):
    """Contact play for the first warmup steps, then the random policy's draws until theta_old has
    stepped min_updates times, then CEM maximizing c summed over the rollout, replanned from the
    current frame at each chunk start and warm-started from the unexecuted tail, as GoalPolicy
    runs it. The CEM is the plan config's sub_planner, with its horizon in model steps.
    online_train.py calls observe after every chunk and updates the world model after it; the
    next chunk start steps theta_old, as progress's does."""

    def __init__(
        self,
        wm,
        preprocessor,
        frameskip,
        action_dim,
        seed,
        plan_cfg,
        gamma,
        min_updates,
        warmup,
        contact,
        arena_clip=False,
        **kwargs,
    ):
        super().__init__(preprocessor, frameskip, arena_clip)
        path = Path(__file__).resolve().parents[1] / "conf" / plan_cfg
        plan = OmegaConf.load(path).planner
        sub = OmegaConf.to_container(plan.sub_planner)
        del sub["target"]
        sub["horizon"] //= frameskip  # env steps -> model steps, as GoalPolicy gets it
        self.cem = _ChangeCEM(
            wm=wm,
            action_dim=action_dim,
            preprocessor=preprocessor,
            evaluator=None,
            wandb_run=DummyWandbRun(),
            log_filename=None,
            **sub,
        )
        self.reuse_actions = plan.reuse_actions
        self.contact = hydra.utils.instantiate(contact, seed=seed)  # as a contact run builds it
        self.wm = wm
        self.action_dim = action_dim
        self.min_updates = min_updates
        self.warmup = warmup
        self.device = next(wm.parameters()).device
        self._theta = nn.ModuleDict(  # the modules theta_old averages: the world model's own
            {"predictor": wm.predictor, "action_encoder": wm.action_encoder}
        )
        self.cem.old = _ema(self._theta, gamma)
        self._act_rng = torch.Generator().manual_seed(seed)  # random draws, as RandomPolicy's
        self._memo, self._hist, self._env_step = None, None, 0
        self._observed, self._updates = False, 0  # theta_old's steps

    def set_task(self, task):
        super().set_task(task)
        self.contact.set_task(task)
        self._memo = None
        if not self.arena_clip:  # the env restarts and the loop empties its buffer
            self._hist = None

    def act(self, env, obs):
        """Contact play for the first warmup steps, then _ChunkPolicy's; each chunk start steps
        theta_old."""
        if self._env_step >= self.warmup * self.frameskip:
            return super().act(env, obs)
        if self._env_step % self.frameskip == 0:
            self._step_old()
        self._env_step += 1
        return self.contact.act(env, obs)

    def _step_old(self):
        """Step theta_old toward theta if observe took a transition since the last step."""
        if self._observed:
            self.cem.old.update_parameters(self._theta)
            self._observed, self._updates = False, self._updates + 1

    def _plan(self, obs):
        """Step theta_old; then the random policy's draw until it has stepped min_updates times,
        else CEM from the current frame and the real ones before it, under the current
        encoder."""
        self._step_old()
        if self._updates < self.min_updates:
            action = torch.randn(1, 1, self.action_dim, generator=self._act_rng)
            return action if self._project is None else self._project(action)
        with torch.no_grad():
            if self._hist is None:
                self.cem.hist = None
            else:
                obs_h, act_h = self._hist
                self.cem.hist = (self.wm.encode_obs(obs_h), act_h)
        obs_0 = {k: v[None, None] for k, v in obs.items()}
        actions, _ = self.cem.plan(
            obs_0=obs_0, obs_g=obs_0, actions=self._memo, project=self._project
        )
        self._memo = actions.detach()[:, 1:] if self.reuse_actions else None
        return actions.detach()[:, :1].cpu()

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        """Take the newest real transition, the buffer's last min(num_hist, len) chunk-start frames
        with their actions (the newest is the chunk just executed), and return its c. The
        window's newest min(num_hist - 1, len) frames start the next plan's rollout. Nothing with
        an empty buffer: no update follows it, so theta_old does not step."""
        self._observed = bool(obs_buffer)
        if not obs_buffer:
            self._hist = None  # an intervention: no real frames before the next one
            return {}
        n = self.wm.num_hist
        obs, act, self._hist = _newest_window(obs_buffer, act_buffer, n, self.device)
        c = act.shape[1]  # the window's frames
        z = self.wm.encode({k: v[:, :c] for k, v in obs.items()}, act)  # the chunk starts
        frames = torch.tensor([c], device=self.device)
        return {"policy/change": float(self.cem._change(_pad(z, n), _pad(act, n), frames))}


def _pad(x, n):
    """x (b, t, ...) right-padded with zeros to n frames, as _PredictionPolicy._window pads."""
    return torch.cat([x, x.new_zeros(x.shape[0], n - x.shape[1], *x.shape[2:])], dim=1)


def _with_actions(wm, z, act_emb):
    """The tokens z (b, t, p, d) with their action parts set to act_emb (b, t, action emb), as
    wm.replace_actions_from_z sets them with concat_dim 1, the one token per frame that
    _PredictionPolicy reads: a new tensor."""
    act = act_emb[:, :, None].repeat(1, 1, z.shape[2], wm.num_action_repeat)
    return torch.cat([wm.visual_prop(z), act], dim=-1)
