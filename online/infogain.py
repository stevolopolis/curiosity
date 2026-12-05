"""Information-gain exploration: CEM, as GoalPolicy runs it, maximizing what a plan would teach
a linear-Gaussian belief over the predictor's last feed-forward output layer.

The feature h (2048-dim) is the input of wm.predictor.transformer.layers[-1][1].net[4], the
layer AdaJEPA adapts, at the newest position of a wm.predict call. The belief's precision is
rho I + S, with S = sum h h^T over the stream's real transitions, and Sigma = (rho I + S)^-1:
- After every chunk, observe adds the newest transition's feature under each context of its
  last 1..num_hist real frames, the contexts a rollout's positions 0, 1, 2 give it, so every
  (transition, context) pair enters once.
- rho is the mean |h|^2 of the warm-up's features: the prior is worth one sample in every
  direction.
- The belief assumes a frozen model (updater.steps=0), whose features do not drift: nothing
  decays and nothing is replayed. Under adaptation its old features would go stale.
A plan's score is the joint information gain of its rollout's T features about the belief,
1/2 log det(I_T + H Sigma H^T): a repeated feature earns less than a new one (twice h scores
1/2 log(1 + 2 h^T Sigma h), once 1/2 log(1 + h^T Sigma h)). An action prior subtracts
action_prior * 1/2 sum_t |a_t|^2 over the plan's normalized (projected) actions; action_prior 0
is pure information gain.
For the first `warmup` steps the policy plays contact (contact.yaml's ContactPolicy, the same
seed) and consumes no other RNG, so they are a contact run's steps.
"""

from contextlib import contextmanager
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from online.policies import _ChunkPolicy
from plan import DummyWandbRun
from planning.cem import CEMPlanner
from utils import move_to_device


@contextmanager
def _newest_features(wm):
    """Collect h at the newest position of each wm.predict call in the block: (b, 2048) each."""
    feats = []
    layer = wm.predictor.transformer.layers[-1][1].net[4]
    handle = layer.register_forward_pre_hook(lambda module, args: feats.append(args[0][:, -1]))
    try:
        yield feats
    finally:
        handle.remove()


def _info_gain(H, Sigma):
    """1/2 log det(I_T + H Sigma H^T) per plan, for H (B, T, 2048): (B,), in nats."""
    H = H.to(Sigma.dtype)
    eye = torch.eye(H.shape[1], dtype=H.dtype, device=H.device)
    return 0.5 * torch.logdet(eye + H @ Sigma @ H.mT)


class _InfoGainCEM(CEMPlanner):
    """CEMPlanner that maximizes the information gain of each rollout's features under sigma,
    the belief's covariance, less action_prior * 1/2 sum_t |a_t|^2, instead of a goal
    objective: plan's obs_g is unused."""

    def __init__(self, action_prior, **kwargs):
        super().__init__(objective_fn=None, **kwargs)
        self.action_prior = action_prior
        self.sigma = None  # set by InfoGainPolicy.observe once the warm-up ends

    def _rollout_loss(self, z_obs_0, z_obs_g, action, g, step):
        """Minus the score of every sample of goals g: (len(g), num_samples)."""
        n = self.num_samples
        z_0 = {k: v[g].repeat_interleave(n, dim=0) for k, v in z_obs_0.items()}
        with torch.no_grad(), _newest_features(self.wm) as feats:
            self.wm.rollout(obs_0=None, act=action.flatten(0, 1), z_obs_0=z_0)
        H = torch.stack(feats, dim=1)  # (samples, horizon, 2048): one per predict call
        energy = 0.5 * action.pow(2).sum(dim=(2, 3))  # 1/2 sum_t |a_t|^2 per sample
        return -_info_gain(H, self.sigma).view(len(g), n) + self.action_prior * energy


class InfoGainPolicy(_ChunkPolicy):
    """Contact play for the first `warmup` steps; then CEM maximizing the information gain,
    replanned from the current frame at each chunk start and warm-started from the unexecuted
    tail, as GoalPolicy runs it, on the actions the env executes (arena_clip). The CEM is the
    plan config's sub_planner, with its horizon in model steps. online_train.py calls observe
    after every chunk."""

    def __init__(
        self,
        wm,
        preprocessor,
        frameskip,
        action_dim,
        seed,
        plan_cfg,
        warmup,
        action_prior,
        contact,
        arena_clip=False,
        max_action=None,
        **kwargs,
    ):
        super().__init__(preprocessor, frameskip, arena_clip, max_action)
        path = Path(__file__).resolve().parents[1] / "conf" / plan_cfg
        plan = OmegaConf.load(path).planner
        sub = OmegaConf.to_container(plan.sub_planner)
        del sub["target"]
        sub["horizon"] //= frameskip  # env steps -> model steps, as GoalPolicy gets it
        self.cem = _InfoGainCEM(
            action_prior=action_prior,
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
        self.warmup = warmup
        self.device = next(wm.parameters()).device
        dim = wm.predictor.transformer.layers[-1][1].net[4].in_features
        self._S = torch.zeros(dim, dim, dtype=torch.float64, device=self.device)
        self._n, self._rho, self._step, self._memo = 0, None, 0, None

    def set_task(self, task):
        super().set_task(task)
        self.contact.set_task(task)  # the memo stays: the target is irrelevant to this policy

    def act(self, env, obs):
        if self._step < self.warmup:
            return self.contact.act(env, obs)
        return super().act(env, obs)

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        """Add the newest transition's feature to S under each context of the buffer's last
        1..num_hist chunk-start frames with their actions (the newest action is the chunk just
        executed). At the warm-up's end fix rho; from then on recompute sigma."""
        if obs_buffer:
            segments = obs_buffer[-self.wm.num_hist :]
            obs = {k: torch.cat([o[k][:, :1] for o in segments], dim=1) for k in segments[0]}
            obs = move_to_device(obs, self.device)
            act = torch.cat(act_buffer[-self.wm.num_hist :], dim=1).to(self.device)
            with _newest_features(self.wm) as feats:
                for c in range(1, len(segments) + 1):  # encode each context as a rollout does
                    z = self.wm.encode({k: v[:, -c:] for k, v in obs.items()}, act[:, -c:])
                    assert z.shape[2] == 1, "one token per frame, so a position is a frame"
                    self.wm.predict(z)
            h = torch.cat(feats).double()  # (contexts, 2048)
            self._S += h.T @ h
            self._n += len(h)
        self._step += 1
        if self._step == self.warmup:
            self._rho = self._S.trace() / self._n  # the warm-up's mean |h|^2
        if self._step >= self.warmup:
            eye = torch.eye(len(self._S), dtype=self._S.dtype, device=self.device)
            chol = torch.linalg.cholesky(self._rho * eye + self._S)
            self.cem.sigma = torch.cholesky_inverse(chol)

    def _plan(self, obs):
        obs_0 = {k: v[None, None] for k, v in obs.items()}
        actions, _ = self.cem.plan(
            obs_0=obs_0, obs_g=obs_0, actions=self._memo, project=self._project
        )
        self._memo = actions.detach()[:, 1:] if self.reuse_actions else None
        return actions.detach()[:, :1].cpu()
