"""Dominated Novelty Search over the stream's real transitions: conf/online/policy/dns_hanqi.yaml.

Dominated Novelty Search (DNS; Bahlous-Boldi et al., arXiv 2502.00593) is quality diversity
without a grid. A solution's competition score is its mean descriptor distance to its k nearest
solutions at least as fit, +inf with none; the population keeps the N highest scores. Here, on
top of ProgressPolicy (online/curiosity.py), whose replay and learning-progress head it keeps:
- a solution is a real transition of the stream, its window as ProgressPolicy's replay holds it;
- its fitness is the learning progress that ProgressPolicy's head g predicts at its z_hat;
- its descriptor is the block's pose (x, y, cos t, sin t, cos 4t, sin 4t) as a second head h
  predicts it from z_hat. h regresses the pose the env shows at each transition's end, read in
  observe, right after the chunk; where a block's symmetry hides an angle term (the square's t,
  the Z's), that term regresses to 0;
- the archive keeps the archive_size transitions with the highest competition scores. At every
  chunk start, after the heads train, it re-scores its members and the newest transition under
  the current predictor and heads, and keeps the best;
- CEM maximizes each predicted token's competition score against the archive, summed over the
  rollout. A token that no member matches in fitness scores the largest finite score of the
  archive's and the CEM batch's, so no sample scores +inf.
observe adds to ProgressPolicy's stats the archive's size, whether the newest transition entered
it, and its members' mean pairwise descriptor distance.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from online.curiosity import ProgressPolicy

POSE_DIM = 6  # the descriptor: x, y, cos t, sin t, cos 4t, sin 4t


class DNSPolicy(ProgressPolicy):
    """ProgressPolicy's head g as the fitness, a head h on the block's pose as the descriptor,
    and CEM on the DNS competition score against an archive of real transitions."""

    def __init__(self, wm, seed, hidden, lr, archive_size, knn, **kwargs):
        super().__init__(wm=wm, seed=seed, hidden=hidden, lr=lr, **kwargs)
        dim = wm.encoder.emb_dim + wm.proprio_dim  # h reads z_hat, as g does
        with torch.random.fork_rng(devices=[]):  # h's init; the global RNG resumes after
            torch.default_generator.manual_seed(seed + 1)  # not g's init
            self._pose_head = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, POSE_DIM),
            ).to(self.device)
        self._pose_opt = torch.optim.Adam(self._pose_head.parameters(), lr=lr)
        self._pose_rng = torch.Generator().manual_seed(seed + 1)  # h's batches, not g's
        self.archive_size = archive_size
        self.knn = knn
        self._pose = torch.zeros(0, POSE_DIM, device=self.device)  # h's targets, per replay entry
        self._env = None  # the stream's env, as act last saw it
        self._pending_pose = None  # the pending transition's end pose, read in observe
        self._arch_ctx, self._arch_len = self._ctx[:0], self._len[:0]  # the archive's windows
        self._arch_f = torch.zeros(0, device=self.device)  # their fitness, descriptors, scores
        self._arch_d = torch.zeros(0, POSE_DIM, device=self.device)
        self._arch_s = torch.zeros(0, device=self.device)
        self._accept = None  # whether the newest transition entered the archive

    def act(self, env, obs):
        """Keep the env, whose block observe reads, then act as ProgressPolicy does."""
        self._env = env
        return super().act(env, obs)

    def _add(self, ctx, length, y):
        """Append transitions, and the block's pose at their end, as observe read it."""
        super()._add(ctx, length, y)
        self._pose = torch.cat([self._pose, self._pending_pose])[-self.replay_size :]

    def _train(self):
        """g's train_steps Adam steps, then h's, each on a batch of the replay."""
        super()._train()
        for _ in range(self.train_steps):
            idx = torch.randperm(len(self._y), generator=self._pose_rng)[: self.batch_size]
            idx = idx.to(self.device)
            loss = F.mse_loss(self._pose_head(self._inputs(idx)), self._pose[idx])
            self._pose_opt.zero_grad()
            loss.backward()
            self._pose_opt.step()

    def _start_chunk(self, obs):
        """ProgressPolicy's (score the pending transition into the replay, step theta_old, train
        the heads), then the archive's competition, with the newest transition if one was
        scored."""
        super()._start_chunk(obs)
        new = self._progress is not None  # ProgressPolicy scored a transition just now
        ctx, length = self._arch_ctx, self._arch_len
        if new:
            ctx, length = torch.cat([ctx, self._ctx[-1:]]), torch.cat([length, self._len[-1:]])
        self._accept = None
        if not len(ctx):
            return
        with torch.no_grad():
            z_hat = self._predict(ctx, length)
            f, d = self.heads[0](z_hat)[:, 0], self._pose_head(z_hat)
            s = _dominated_novelty(f, d, self.knn)
        keep = s.argsort(descending=True)[: self.archive_size]
        if new:
            self._accept = bool((keep == len(ctx) - 1).any())
        self._arch_ctx, self._arch_len = ctx[keep], length[keep]
        self._arch_f, self._arch_d, self._arch_s = f[keep], d[keep], s[keep]

    def _score(self, z_hat):
        """Each predicted token's competition score against the archive: z_hat (..., dim) ->
        (...)."""
        f = self.heads[0](z_hat)[..., 0]
        d = self._pose_head(z_hat)
        s = _novelty_against(f.flatten(), d.flatten(0, -2), self._arch_f, self._arch_d, self.knn)
        finite = torch.cat([self._arch_s, s])  # the cap: the largest finite score
        finite = finite[finite.isfinite()]
        cap = finite.max() if len(finite) else s.new_zeros(())
        return s.where(s.isfinite(), cap).view(f.shape)

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        """Hold the newest transition, as ProgressPolicy does, with the block's pose that the env
        shows at its end; return ProgressPolicy's stats, plus the archive's: its size, whether
        the transition scored at this chunk's start entered it, and its members' mean pairwise
        descriptor distance."""
        stats = super().observe(obs_buffer, act_buffer)
        if self._pending is not None:  # the loop runs no env step between the chunk and observe
            self._pending_pose = _block_pose(self._env, self.device)
        if len(self._arch_d):
            stats["policy/dns_archive"] = len(self._arch_d)
        if len(self._arch_d) > 1:
            stats["policy/dns_spread"] = float(torch.pdist(self._arch_d).mean())
        if self._accept is not None:
            stats["policy/dns_accept"] = float(self._accept)
        return stats


def _dominated_novelty(f, d, k):
    """DNS's competition score of each solution (fitness f (n,), descriptor d (n, D)) among the
    others: its mean distance to its k nearest solutions at least as fit (ties count, as in the
    reference code), over as many as there are; +inf with none: (n,)."""
    fitter = f[None, :] >= f[:, None]  # [i, j]: j at least as fit as i
    fitter.fill_diagonal_(False)  # no solution competes with itself
    return _mean_nearest(d[:, None] - d[None, :], fitter, k)


def _novelty_against(f_new, d_new, f, d, k):
    """The competition score of each new solution (f_new (m,), d_new (m, D)) against the
    population (f (n,), d (n, D)), which it does not join: (m,)."""
    return _mean_nearest(d_new[:, None] - d[None, :], f[None, :] >= f_new[:, None], k)


def _mean_nearest(diff, fitter, k):
    """Per row, the mean norm of diff (m, n, D) over the k nearest columns where fitter (m, n),
    over as many as there are; +inf with none. The norms are exact: torch.cdist's matrix-product
    path, past 25 rows, gets near-zero distances wrong."""
    dist = diff.norm(dim=-1).masked_fill(~fitter, float("inf"))
    near = dist.topk(min(k, dist.shape[1]), dim=1, largest=False).values
    found = near.isfinite()
    score = near.where(found, 0).sum(1) / found.sum(1).clamp_min(1)
    return score.where(found.any(1), float("inf"))


def _block_pose(env, device):
    """The block's pose as h's target, (1, POSE_DIM): its centre of gravity scaled to [-1, 1]
    over the window, and (cos, sin) of its angle t and of 4t."""
    block = env.block
    c = np.array(block.local_to_world(block.center_of_gravity)) / env.window_size * 2 - 1
    t = block.angle
    pose = [c[0], c[1], np.cos(t), np.sin(t), np.cos(4 * t), np.sin(4 * t)]
    return torch.tensor([pose], dtype=torch.float32, device=device)
