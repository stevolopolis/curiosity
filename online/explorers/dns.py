"""Dominated novelty search for exploration only (the fixed-horizon search of #77)."""

import torch


def _refit(action, loss, desc, parents, topk, k):
    """Keep the best plan and diverse parents, then fit the next batch's Gaussians.

    A row is a single search. Its parents keep their fitness throughout this plan. No
    real trajectory, earlier plan, or rollout beyond the planning horizon joins this pool.
    """
    n = action.shape[1]
    if parents is not None:
        action, loss, desc = (torch.cat([a, b], 1) for a, b in zip(parents, (action, loss, desc)))
    valid = loss.isfinite() & desc.isfinite().all(-1)
    fitness = (-loss).where(valid, -torch.inf)
    desc = desc.where(valid[..., None], 0)
    competition = _competition(fitness, desc, k).where(valid, -torch.inf)
    rows = torch.arange(len(action), device=action.device)[:, None]
    by_fitness = torch.argsort(fitness, dim=1, descending=True, stable=True)
    key = competition.gather(1, by_fitness)
    key[:, 0] = torch.inf  # always keep the fittest first
    keep = by_fitness.gather(1, torch.argsort(key, dim=1, descending=True, stable=True))[:, :topk]
    parents = action[rows, keep], -fitness[rows, keep], desc[rows, keep]
    elites = by_fitness[:, :topk]
    owner = torch.cdist(desc[rows, elites], parents[2],
                        compute_mode="donot_use_mm_for_euclid_dist").argmin(dim=-1)
    joins = ~(elites[:, :, None] == keep[:, None, :]).any(-1)  # count a parent only once
    center, sd = _children(parents[0], action[rows, elites], owner, joins, n)
    return parents, center, sd


def _children(parents, elites, owner, joins, n):
    """The Gaussians of n children (_refit): their means and stds, (G, n, T, A) each.
    Children 0 .. n/2 - 1 draw from CEM's Gaussian, the elites' (G, k, T, A) mean and std; the
    rest from the parents' (G, p, T, A) niches in turn. A niche holds its parent and the elites
    whose nearest parent it is (owner, (G, k)), except the elites that are parents themselves
    (joins False), which would count twice and shrink their std to 0: the niche's mean and std,
    or the parent with the elites' std when it holds no elite."""
    G, p = parents.shape[:2]
    mean, std = elites.mean(dim=1), elites.std(dim=1)  # CEM's refit
    members = torch.cat([parents, elites], dim=1)
    niche = torch.cat([torch.arange(p, device=owner.device).expand(G, -1), owner], dim=1)
    one = torch.cat([torch.ones(G, p, device=owner.device), joins.float()], 1).to(members.dtype)
    count = one.new_zeros(G, p).scatter_add_(1, niche, one)[:, :, None, None]  # >= 1
    idx = niche[:, :, None, None].expand_as(members)
    w = one[:, :, None, None]
    n_mean = torch.zeros_like(parents).scatter_add_(1, idx, w * members) / count
    square = torch.zeros_like(parents).scatter_add_(1, idx, w * members**2)
    n_var = (square - count * n_mean**2) / (count - 1).clamp_min(1)  # unbiased, as torch.std
    n_std = torch.where(count > 1, n_var.clamp_min(0).sqrt(), std[:, None])
    half = n // 2
    turn = torch.arange(n - half, device=owner.device) % p
    center = torch.cat([mean[:, None].expand(-1, half, -1, -1), n_mean[:, turn]], dim=1)
    sd = torch.cat([std[:, None].expand(-1, half, -1, -1), n_std[:, turn]], dim=1)
    return center, sd


def _competition(fitness, desc, k):
    """DNS's competition score (Bahlous-Boldi et al. 2025, sec. 4.2) of each candidate in each
    row: fitness (G, P), descriptors desc (G, P, D). Its mean Euclidean distance to its k nearest
    other candidates at least as fit (ties count, as the reference code counts them), over as
    many as there are; +inf with none: (G, P). The distances are exact: cdist's matrix-product
    path rounds near-zero ones to 0."""
    dist = torch.cdist(desc, desc, compute_mode="donot_use_mm_for_euclid_dist")
    fitter = fitness[:, None, :] >= fitness[:, :, None]  # [g, i, j]: j at least as fit as i
    fitter &= ~torch.eye(fitness.shape[1], dtype=torch.bool, device=fitness.device)
    dist = dist.masked_fill(~fitter, torch.inf)
    near = dist.topk(min(k, dist.shape[-1]), dim=-1, largest=False).values
    found = near.isfinite()
    score = near.where(found, 0).sum(-1) / found.sum(-1).clamp_min(1)
    return score.where(found.any(-1), torch.inf)
