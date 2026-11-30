"""Empowerment exploration: CEM, as GoalPolicy runs it, maximizing the world model's empowerment
summed over each imagined rollout, the Gaussian-channel estimate (Salge, Glackin & Polani 2013;
Zhao et al., ICLR 2021).

The empowerment of a state z is the capacity of the channel from the next action to the next
state, E(z) = max_p(a) I(A; Z' | z): how many distinct next states the action can reach, as the
model predicts them. The estimate linearizes the predictor's step around the planned action a_0,
    z_hat'(a) = z_hat'(a_0) + G (a - a_0) + eta,  eta ~ N(0, sigma^2 I),
with G = d visual_prop(z_hat') / d a, 394 x 10 (a token's visual and proprio parts; a model
action's 5 env steps x 2). Under the power constraint E|a - a_0|^2 <= P, the capacity is
water-filling on G's singular values s_i (_water_fill):
    E = sum_i 1/2 log(1 + s_i^2 p_i / sigma^2),  p_i = max(0, nu - sigma^2 / s_i^2),  sum p_i = P.
- G is exact: forward-mode AD through the predictor's window as wm.rollout builds it, one tangent
  per action dim, the action entering through its action embedding (_gain).
- sigma^2 is the model's own noise level: the mean squared one-step residual per dim (visual_prop
  of the predictor's prediction from the real window vs the encoded next frame) over the
  warm-up's real transitions, fixed at the warm-up's end.
- P = action_dim: unit power per normalized action dim, the scale of N(0, 1) actions.
A plan's score is sum_h E_h: E_h from G_h = d z_hat_{h+1} / d a_h at the planned a_h, each step
from its imagined window. With over_horizon (empowerment_horizon) it is instead the capacity of
the channel from the plan's whole action sequence to its last predicted token:
G = d visual_prop(z_hat_H) / d (a_0, ..., a_{H-1}), 394 x 10 H, through the rollout
(_gain_horizon), with P = 10 H (the same unit power per action dim). As disagree_pred's, the
rollouts start from the last num_hist real frames with their executed actions
(_PredictionScoreCEM). In a never-reset world the plans are
the actions the env executes (arena_projection), but G is not taken through that projection: it
is the model's sensitivity, not the arena clip's.
No heads, no training, no replay: on a frozen model (updater.steps=0) the score is fixed; under
adaptation G reads the live model, while sigma^2 stays the warm-up's.
Until sigma^2 is fixed the policy plays contact (contact.yaml's ContactPolicy, the same seed)
and consumes no other RNG, so those are a contact run's steps: the first `warmup` steps (chunks,
online_train.py's step), or more if interventions dropped every one of their transitions.
observe returns sigma^2 once fixed, then the empowerment of each newest real transition at its
executed action; online_train.py logs them as policy/noise and policy/empowerment.
"""

from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from online.curiosity import _newest_window, _PredictionScoreCEM
from online.policies import _ChunkPolicy
from plan import DummyWandbRun


def _gain(wm, window, a):
    """G = d visual_prop(z_hat') / d a: z_hat' is the predictor's next token from the window
    (b, k, 1, emb) whose last frame's action is a (b, action_dim), set through its action
    embedding as wm.rollout sets it. Forward-mode AD at a, the samples batched once per action
    dim j with tangent e_j: (b, 394, action_dim)."""
    b, d = a.shape
    window = window.repeat(d, 1, 1, 1)  # one copy of the samples per action dim

    def step(a):
        last = wm.replace_actions_from_z(window[:, -1:].clone(), a[:, None])
        z_hat = wm.predict(torch.cat([window[:, :-1], last], dim=1))[:, -1:]
        return wm.visual_prop(z_hat).flatten(1)

    tangents = torch.eye(d).to(a).repeat_interleave(b, dim=0)  # e_j for copy j
    _, columns = torch.func.jvp(step, (a.repeat(d, 1),), (tangents,))  # G e_j for copy j
    return columns.view(d, b, -1).permute(1, 2, 0)


def _gain_horizon(wm, z_0, act, m):
    """G = d visual_prop(z_hat_H) / d (a_0, ..., a_{H-1}): the rollout's last predicted token from
    the real frames z_0 (b, m + 1, ...) and the actions act (b, m + H, action_dim), the m executed
    then the plan's H, as wm.rollout predicts it. Forward-mode AD at the plan, the samples batched
    once per plan dim j (h * action_dim + i) with tangent e_j: (b, 394, H * action_dim)."""
    b, _, d = act.shape
    n = (act.shape[1] - m) * d
    z_0 = {k: v.repeat(n, *[1] * (v.dim() - 1)) for k, v in z_0.items()}  # a copy per plan dim
    executed = act[:, :m].repeat(n, 1, 1)

    def last(plan):
        plan = torch.cat([executed, plan.view(len(plan), -1, d)], dim=1)
        _, z = wm.rollout(obs_0=None, act=plan, z_obs_0=z_0)
        return wm.visual_prop(z[:, -1:]).flatten(1)  # visual_prop takes the time axis

    tangents = torch.eye(n).to(act).repeat_interleave(b, dim=0)  # e_j for copy j
    _, columns = torch.func.jvp(last, (act[:, m:].flatten(1).repeat(n, 1),), (tangents,))
    return columns.view(n, b, -1).permute(1, 2, 0)


def _water_fill(s2, power, noise):
    """The capacity of the Gaussian channel y = G a + eta, eta ~ N(0, noise I), under
    E|a|^2 <= power, from G's squared singular values s2 (..., d), in nats:
        C = sum_i 1/2 log(1 + s2_i p_i / noise),  p_i = max(0, nu - noise / s2_i),
        sum_i p_i = power.
    Channel i's floor is noise / s2_i, and the power fills the lowest floors to the level nu.
    With the k lowest floors wet, nu_k = (power + sum_{i<=k} floor_i) / k; the wet channels are
    the k with nu_k > floor_k, the lowest floors first, and each adds 1/2 log(nu / floor_i)."""
    floor = noise / s2.sort(dim=-1, descending=True).values  # ascending; inf for s2 = 0
    k = torch.arange(1, s2.shape[-1] + 1, device=s2.device)
    level = (power + floor.cumsum(dim=-1)) / k  # nu_k
    wet = level > floor
    nu = level.gather(-1, wet.sum(dim=-1, keepdim=True).clamp_min(1) - 1)
    return 0.5 * torch.where(wet, (nu / floor).log(), 0.0).sum(dim=-1)


class _EmpowermentCEM(_PredictionScoreCEM):
    """_PredictionScoreCEM that maximizes the empowerment summed over each rollout's steps, under
    the channel noise sigma^2 and the power P = action_dim, or, over_horizon, the empowerment of
    the plan's H actions to its last token under P = H * action_dim, instead of a score_fn."""

    def __init__(self, over_horizon=False, **kwargs):
        super().__init__(score_fn=None, **kwargs)
        self.over_horizon = over_horizon
        self.noise = None  # sigma^2, set by EmpowermentPolicy.observe at the warm-up's end

    def _rollout_loss(self, z_obs_0, z_obs_g, action, g, step):
        """Minus the empowerment of every sample of goals g: (len(g), num_samples)."""
        z_0, act = self._start(z_obs_0, action, g)
        m = z_0["visual"].shape[1] - 1  # the real frames before the current one
        with torch.no_grad():
            if self.over_horizon:  # the plan's H actions to its last token
                G = _gain_horizon(self.wm, z_0, act, m)
                e = self._capacity(G, self.horizon * self.action_dim)
            else:
                _, z = self.wm.rollout(obs_0=None, act=act, z_obs_0=z_0)
                e = sum(  # frame m + h carries a_h; its window predicts z_hat_{h+1}
                    self._empowerment(z[:, max(t + 1 - self.wm.num_hist, 0) : t + 1], act[:, t])
                    for t in range(m, m + self.horizon)
                )
        return -e.view(len(g), self.num_samples)

    def _empowerment(self, window, a):
        """E at the window's last frame, linearized at its action a (b, action_dim): (b,), nats."""
        G = _gain(self.wm, window, a)
        return self._capacity(G, self.action_dim)  # P = action_dim

    def _capacity(self, G, power):
        """The empowerment of the linearized channel with gain G (b, 394, inputs) under the power
        `power` and the noise sigma^2: (b,), nats. G's squared singular values are the
        eigenvalues of G^T G (inputs x inputs): on an L40S, 0.4 ms for 200 samples of 10 inputs,
        where a float64 SVD of G takes 0.28 s."""
        G = G.double()
        s2 = torch.linalg.eigvalsh(G.mT @ G).clamp_min(0)  # clip round-off below 0
        return _water_fill(s2, power, self.noise)


class EmpowermentPolicy(_ChunkPolicy):
    """Contact play until sigma^2 is fixed; then CEM maximizing the empowerment summed over
    the rollout, replanned from the current frame at each chunk start and warm-started from the
    unexecuted tail, as GoalPolicy runs it, on the actions the env executes (arena_clip). The CEM
    is the plan config's sub_planner, with its horizon in model steps. online_train.py calls
    observe after every chunk."""

    def __init__(
        self,
        wm,
        preprocessor,
        frameskip,
        action_dim,
        seed,
        plan_cfg,
        warmup,
        contact,
        over_horizon=False,
        arena_clip=False,
        **kwargs,
    ):
        super().__init__(preprocessor, frameskip, arena_clip)
        path = Path(__file__).resolve().parents[1] / "conf" / plan_cfg
        plan = OmegaConf.load(path).planner
        sub = OmegaConf.to_container(plan.sub_planner)
        del sub["target"]
        sub["horizon"] //= frameskip  # env steps -> model steps, as GoalPolicy gets it
        self.cem = _EmpowermentCEM(
            over_horizon=over_horizon,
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
        self._sq, self._n, self._step, self._memo, self._hist = 0.0, 0, 0, None, None

    def set_task(self, task):
        super().set_task(task)
        self.contact.set_task(task)  # the memo stays: the target is irrelevant to this policy
        if task["jumped"]:  # the env restarts or the world changes: the loop empties its buffer
            self._hist = None

    def act(self, env, obs):
        if self.cem.noise is None:  # the warm-up
            return self.contact.act(env, obs)
        return super().act(env, obs)

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        """Take the newest real transition: the buffer's last min(num_hist, len) chunk-start frames
        with their actions (the newest is the chunk just executed) and the newest end frame. In
        the warm-up, add its one-step residual to sigma^2's sums; after it, return its
        empowerment at the executed action. Once `warmup` steps have passed and a residual is
        in, fix sigma^2 and return it. The window's newest min(num_hist - 1, len) frames start
        the next plan's rollout."""
        stats = {}
        if obs_buffer:
            obs, act, self._hist = _newest_window(
                obs_buffer, act_buffer, self.wm.num_hist, self.device
            )
            z = self.wm.encode(obs, torch.cat([act, torch.zeros_like(act[:, :1])], dim=1))
            if self.cem.noise is None:
                z_hat = self.wm.predict(z[:, :-1])[:, -1:]  # the end frame, from the window
                residual = self.wm.visual_prop(z_hat) - self.wm.visual_prop(z[:, -1:])
                self._sq += float(residual.pow(2).sum())
                self._n += residual.numel()
            else:
                e = self.cem._empowerment(z[:, :-1], act[:, -1])
                stats["policy/empowerment"] = float(e)
        else:
            self._hist = None  # an intervention: no real frames before the next one
        self._step += 1
        if self.cem.noise is None and self._step >= self.warmup and self._n:
            self.cem.noise = self._sq / self._n  # the mean squared residual per dim
            stats["policy/noise"] = self.cem.noise
        return stats

    def _plan(self, obs):
        """Set the rollout's real frames before the current one, under the current encoder, then
        plan from the current frame."""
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
