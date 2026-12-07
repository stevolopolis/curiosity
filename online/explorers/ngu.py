"""NGU's exploration bonus (Badia et al. 2020, Sec. 2, Eq. 1) under CEM, as GoalPolicy runs it:
an episodic novelty modulated by a life-long error signal, summed over each imagined rollout,
    r_t = r_episodic(z_hat_{t+1}) * min(max(alpha_t, 1), L),
    alpha_t = 1 + (err_t - mu_e) / sigma_e,  L = 5.
- r_episodic: novelty_urlb's bonus (online/explorers/novelty.py's _APTMemory: log(1 + the mean
  distance to the k nearest latents of the chunk's batch of knn_batch memory frames)) of the
  step's predicted token's visual part.
- err_t, the step's error signal from z_t under a_t:
  - novelty_prederror (NoveltyPredErrorPolicy): exp of prederror's head e(z_t, a_t), the raw
    one-step error it estimates on the visual dims (NGU's err is a squared error, not its log);
  - novelty_disagree (NoveltyDisagreePolicy): disagree_ensemble's members' variance at
    z_hat_{t+1}, over its visual dims.
- mu_e, sigma_e: the running mean and std over the whole run (_Modulator, Welford's) of the same
  signal at the real transitions: novelty_prederror's, the actual one-step error of each
  transition it records (exp of the head's target); novelty_disagree's, the members' variance at
  the newest real transition after each chunk, before they train on it. alpha_t = 1 until two
  are in.
The head and the members train exactly as in their own arm (online/explorers/curiosity.py), and
the memory takes every chunk start, the contact warm-up's too, as novelty_urlb's does.
observe returns, beside the arm's own stats, alpha at the newest real transition
(policy/<arm>/modulator) and the statistics it used (policy/<arm>/modulator_mean, mu_e;
policy/<arm>/modulator_std, sigma_e; NaN while undefined).
What differs from NGU:
- the episodic term is URLB's kNN bonus of a latent, not NGU's inverse kernel sum over its
  controllable-state embedding;
- err is our world model's error or its ensemble's disagreement, not RND's;
- one episode, never reset: the episodic memory spans the run;
- CEM plans on r_t; NGU trains an R2D2 agent on it.
"""

import math

import torch

from online.explorers.curiosity import EnsembleDisagreePolicy, PredErrorPolicy, _newest_window
from online.explorers.novelty import _APTMemory

MAX_MODULATOR = 5.0  # NGU's L, the modulator's ceiling


class _Modulator:
    """NGU's life-long modulator, alpha(err) = 1 + (err - mean) / std: the mean and the sample std
    of the errors added (Welford's, in float64); 1 while fewer than two are in or their std is 0.
    The statistics stay on the errors' device: adding one takes no sync."""

    def __init__(self):
        self.n, self.mean, self._m2 = 0, None, None

    def add(self, err):
        """Add a real transition's error, a 0-d tensor."""
        err = err.double()
        self.n += 1
        if self.n == 1:
            self.mean, self._m2 = err, torch.zeros_like(err)
            return
        delta = err - self.mean
        self.mean = self.mean + delta / self.n
        self._m2 = self._m2 + delta * (err - self.mean)

    def std(self):
        """The errors' sample std: a 0-d float64 tensor, NaN while fewer than two are in."""
        if self.n < 2:
            return torch.tensor(math.nan, dtype=torch.float64)
        return (self._m2 / (self.n - 1)).sqrt()

    def alpha(self, err):
        """1 + (err - mean) / std of each error, in err's dtype; 1 while undefined."""
        if self.n < 2:
            return torch.ones_like(err)
        std = self.std()
        alpha = torch.where(std > 0, 1 + (err.double() - self.mean) / std, 1.0)
        return alpha.to(err.dtype)

    def scale(self, err):
        """NGU's factor of each error: min(max(alpha, 1), L)."""
        return self.alpha(err).clamp(1.0, MAX_MODULATOR)

    def stats(self, err, arm):
        """observe's stats after err, the newest real transition's error, joined: its alpha, the
        mean and the std, as float32 tensors on err's device under policy/<arm>/."""
        values = {"modulator": self.alpha(err), "modulator_mean": self.mean,
                  "modulator_std": self.std().to(err.device)}
        return {f"policy/{arm}/{k}": v.float() for k, v in values.items()}


class NoveltyPredErrorPolicy(PredErrorPolicy):
    """PredErrorPolicy whose CEM maximizes NGU's r_t: novelty_urlb's bonus of z_hat_{t+1} times
    the modulator's factor of exp e(z_t, a_t). Each transition it records adds its actual error
    to the modulator; each chunk start adds its frame to the memory (_APTMemory)."""

    def __init__(self, wm, preprocessor, seed, k, knn_batch, **kwargs):
        super().__init__(wm=wm, preprocessor=preprocessor, seed=seed, **kwargs)
        self.k = k
        self._memory = _APTMemory(wm, preprocessor, knn_batch, seed)
        self._modulator = _Modulator()

    def _start_chunk(self, obs):
        """As the parent does; then add the frame to the memory."""
        super()._start_chunk(obs)
        self._memory.add(obs)

    def _train(self):
        """As the parent does; then add the newest transition's actual error, exp of its log
        error, to the modulator, and keep the modulator's stats for observe."""
        err = super()._train().exp()
        self._modulator.add(err)
        self._stats.update(self._modulator.stats(err, "novelty_prederror"))

    def _score(self, z, a):
        """r_t at each step t: z (samples, T + 1, dim), a (samples, T, action_dim)."""
        err = super()._score(z, a).exp()  # e(z_t, a_t): the raw error it estimates
        return self._memory.novelty(z[:, 1:], self.k) * self._modulator.scale(err)

    def _real_scores(self, z, horizon):
        """r_t of each of the real tokens z's (b, m, 1, dim) last horizon, its actual one-step
        error in the factor: (b, horizon)."""
        err = super()._real_scores(z, horizon).exp()  # the actual error, not its log
        z_next = self.wm.visual_only(z[:, -horizon:]).flatten(2)
        return self._memory.novelty(z_next, self.k) * self._modulator.scale(err)


class NoveltyDisagreePolicy(EnsembleDisagreePolicy):
    """EnsembleDisagreePolicy whose CEM maximizes NGU's r_t: novelty_urlb's bonus of z_hat_{t+1}
    times the modulator's factor of the members' variance there. After each chunk, the variance
    at the newest real transition joins the modulator; each chunk start adds its frame to the
    memory (_APTMemory)."""

    def __init__(self, wm, preprocessor, seed, k, knn_batch, **kwargs):
        super().__init__(wm=wm, preprocessor=preprocessor, seed=seed, **kwargs)
        self.k = k
        self._memory = _APTMemory(wm, preprocessor, knn_batch, seed)
        self._modulator = _Modulator()

    def act(self, env, obs):
        """As the parent does; each warm-up chunk start joins the memory."""
        if self._env_step < self.warmup * self.frameskip and self._env_step % self.frameskip == 0:
            self._memory.add(obs)
        return super().act(env, obs)

    def _plan(self, obs):
        """Add the chunk-start frame to the memory, then the parent's plan."""
        self._memory.add(obs)
        return super()._plan(obs)

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        """As the parent does; then the members' variance at the newest real transition, before
        they train on it: at its window (_newest_window), encoded as finetune does. It joins the
        modulator, whose stats this returns. Nothing with an empty buffer."""
        super().observe(obs_buffer, act_buffer)
        if not obs_buffer:
            return {}
        obs, act, _ = _newest_window(obs_buffer, act_buffer, self.wm.num_hist, self.device)
        z = self.wm.encode(obs, torch.cat([act, torch.zeros_like(act[:, :1])], dim=1))
        err = self._disagreement(z[:, :-1])[0]  # the chunk starts predict the newest end
        self._modulator.add(err)
        stats = self._modulator.stats(err, "novelty_disagree")
        return dict(zip(stats, torch.stack(list(stats.values())).tolist()))  # one sync

    def _score(self, z, horizon):
        """r_t at each of the rollout's last horizon tokens: (samples, horizon)."""
        err = super()._score(z, horizon)  # the members' variance at z_hat_{t+1}
        z_next = self.wm.visual_only(z[:, -horizon:]).flatten(2)
        return self._memory.novelty(z_next, self.k) * self._modulator.scale(err)

    def _real_scores(self, z, horizon):
        """r_t of each of the real tokens z's (b, m, 1, dim) last horizon: _score on them, as
        the variance reads real windows: (b, horizon)."""
        return self._score(z, horizon)
