import time

import torch
import numpy as np
from einops import rearrange
from .base_planner import BasePlanner
from utils import move_to_device
from tqdm import tqdm

class CEMPlanner(BasePlanner):
    def __init__(
        self,
        horizon,
        topk,
        num_samples,
        var_scale,
        opt_steps,
        eval_every,
        wm,
        action_dim,
        objective_fn,
        preprocessor,
        evaluator,
        wandb_run,
        logging_prefix="plan_0",
        log_filename="logs.json",
        rollout_batch=10000,
        horizon_schedule=None,
        dns_k=None,
        **kwargs,
    ):
        super().__init__(
            wm,
            action_dim,
            objective_fn,
            preprocessor,
            evaluator,
            wandb_run,
            log_filename,
        )
        self.horizon = horizon
        self.topk = topk
        self.num_samples = num_samples
        self.var_scale = var_scale
        self.opt_steps = opt_steps
        self.eval_every = eval_every
        self.logging_prefix = logging_prefix
        self.rollout_batch = rollout_batch  # samples per wm.rollout call: whole goals, >= 1
        self.recorder = None  # takes each scored batch and the plan (online/trajectory.py)
        self.horizon_schedule = horizon_schedule  # model steps per iteration; None: horizon
        self.dns_k = dns_k  # DNS search's k nearest fitter candidates; None: off
        self.cost = {"calls": 0, "candidates": 0, "model_steps": 0, "seconds": 0.0}  # so far
        self._descriptor = None  # the last scored batch's predicted tokens (_describe), for DNS
        _check_search(horizon, opt_steps, topk, num_samples, horizon_schedule, dns_k)

    def init_mu_sigma(self, obs_0, actions=None):
        """
        actions: (B, T, action_dim) torch.Tensor, T <= self.horizon
        mu, sigma could depend on current obs, but obs_0 is only used for providing n_evals for now
        """
        n_evals = obs_0["visual"].shape[0]
        sigma = self.var_scale * torch.ones([n_evals, self.horizon, self.action_dim])
        if actions is None:
            mu = torch.zeros(n_evals, 0, self.action_dim)
        else:
            mu = actions
        device = mu.device
        t = mu.shape[1]
        remaining_t = self.horizon - t

        if remaining_t > 0:
            new_mu = torch.zeros(n_evals, remaining_t, self.action_dim)
            mu = torch.cat([mu, new_mu.to(device)], dim=1)
        return mu, sigma

    def plan(self, obs_0, obs_g, actions=None, step=None, active=None, project=None,
             initial_candidates=None, initial_sources=None):
        """
        Args:
            actions: normalized
            active: (B,) bool, the goals to optimize (default all); the rest keep their mu
            project: maps normalized actions (B, ..., T, action_dim) to the ones the env
                executes; applied to each sampled batch before scoring, so the top k refit mu
                and sigma on executable actions, and to the active goals' mu that is evaluated
                and returned
            initial_candidates: optional normalized (B, K, horizon, action_dim) proposals.
                Replace slots 1..K in iteration zero, before project; slot 0 keeps mu. No extra
                scoring budget, no later reinjection. None keeps the original draws exactly.
            initial_sources: (B, K) integer labels for those proposals: 1 radial, 2 contact rule.
        Returns:
            actions: (B, T, action_dim) torch.Tensor, T <= self.horizon
        """
        t0 = time.perf_counter()
        trans_obs_0 = move_to_device(
            self.preprocessor.transform_obs(obs_0), self.device
        )
        trans_obs_g = move_to_device(
            self.preprocessor.transform_obs(obs_g), self.device
        )
        with torch.no_grad():
            z_obs_0 = self.wm.encode_obs(trans_obs_0)  # the start frames, once per plan
            z_obs_g = self.wm.encode_obs(trans_obs_g)

        mu, sigma = self.init_mu_sigma(obs_0, actions)
        mu, sigma = mu.to(self.device), sigma.to(self.device)
        n_evals = mu.shape[0]
        if initial_candidates is not None:
            expected = (n_evals, self.horizon, self.action_dim)
            a = initial_candidates
            if a.ndim != 4 or (a.shape[0], *a.shape[2:]) != expected:
                raise ValueError(f"initial candidates need (B, K, T, A), B/T/A={expected}")
            if not 0 < a.shape[1] < self.num_samples or not torch.isfinite(a).all():
                raise ValueError("initial candidates must be finite and leave slot 0 for mu")
            if (initial_sources is None or initial_sources.shape != a.shape[:2]
                    or not ((initial_sources == 1) | (initial_sources == 2)).all()):
                raise ValueError("initial sources need (B, K) labels 1 radial or 2 contact rule")
            initial_candidates = a.to(device=self.device, dtype=mu.dtype)
            initial_sources = initial_sources.to(device=self.device, dtype=torch.uint8)
        elif initial_sources is not None:
            raise ValueError("initial sources require initial candidates")
        goals = torch.arange(n_evals, device=self.device)
        if active is not None:  # the rest still draw noise, so active goals keep their draws
            goals = goals[torch.as_tensor(active, device=self.device)]
        chunk = max(1, self.rollout_batch // self.num_samples)  # goals per wm.rollout

        dns = None  # DNS search's state per goal: parents, the children's Gaussians, the best
        for i, h in enumerate(tqdm(self._horizons())):
            mu, sigma = mu[:, :h], sigma[:, :h]  # a shorter iteration keeps the plan's prefix
            noise = torch.stack([  # one draw per goal, as the per-goal loop drew
                torch.randn(self.num_samples, h, self.action_dim)
                for _ in range(n_evals)
            ])
            if dns is None:
                action = noise.to(self.device) * sigma[:, None] + mu[:, None]
                action[:, 0] = mu  # optional: make the first one mu itself
            else:  # DNS: each child from its Gaussian (_dns_step); child 0 is CEM's mean
                action = noise.to(self.device) * dns["sd"] + dns["center"]
                action[:, 0] = dns["center"][:, 0]
            source = None
            if initial_candidates is not None:
                source = torch.zeros(action.shape[:2], dtype=torch.uint8, device=self.device)
                if i == 0:
                    end = 1 + initial_candidates.shape[1]
                    action[:, 1:end] = initial_candidates[:, :, :h]
                    source[:, 1:end] = initial_sources
            if project is not None:
                action = project(action)
            if self.dns_k is not None and dns is None:
                dns = {"action": action[:, :1].repeat(1, self.topk, 1, 1), "loss": None,
                       "desc": None, "best": mu.clone(), "center": action.clone(),
                       "sd": torch.ones_like(action)}
            losses = []
            for c in range(0, len(goals), chunk):
                g = goals[c : c + chunk]
                loss = self._rollout_loss(z_obs_0, z_obs_g, action[g], g, step)
                self.cost["candidates"] += loss.numel()
                self.cost["model_steps"] += loss.numel() * h
                if dns is None:  # CEM: refit mu and sigma on the top k
                    topk_idx = torch.argsort(loss, dim=1)[:, : self.topk]
                    elite, competition = _mask(loss, topk_idx), None
                    topk_action = action[g[:, None], topk_idx]  # (goals, topk, T, action_dim)
                    losses.append(loss.gather(1, topk_idx[:, :1]))
                    mu[g] = topk_action.mean(dim=1)
                    sigma[g] = topk_action.std(dim=1)
                else:
                    elite, competition = self._dns_step(dns, g, action[g], loss, carry=i > 0)
                    mu[g], sigma[g] = dns["best"][g], dns["sd"][g, 0]
                    losses.append(loss.nan_to_num(nan=torch.inf).min(dim=1, keepdim=True).values)
                if self.recorder is not None:  # copy the batch scored off the path
                    extras = {} if source is None else {"source": source[g]}
                    self.recorder.record(g, action[g], loss, elite=elite, dns=competition,
                                         **extras)

            self.wandb_run.log(
                {f"{self.logging_prefix}/loss": torch.cat(losses).mean().item(), "step": i + 1}
            )
            if self.evaluator is not None and self.eval_every != -1 and i % self.eval_every == 0:
                logs, successes, _, _ = self.evaluator.eval_actions(
                    self._projected(mu, goals, project),
                    filename=f"{self.logging_prefix}_output_{i+1}",
                )
                logs = {f"{self.logging_prefix}/{k}": v for k, v in logs.items()}
                logs.update({"step": i + 1})
                self.wandb_run.log(logs)
                self.dump_logs(logs)
                if np.all(successes):
                    break  # terminate planning if all success

        self.cost["calls"] += 1
        self.cost["seconds"] += time.perf_counter() - t0  # each iteration's .item() syncs
        plan = self._projected(mu, goals, project)
        if self.recorder is not None:
            self.recorder.planned(plan, goals)
        return plan, np.full(n_evals, np.inf)  # all valid

    def _horizons(self):
        """Each iteration's horizon in model steps: horizon_schedule, its last value repeated,
        or horizon throughout."""
        schedule = self.horizon_schedule or [self.horizon]
        return [schedule[min(i, len(schedule) - 1)] for i in range(self.opt_steps)]

    def _describe(self, z):
        """Keep each sample's predicted tokens z (samples, ...) as its DNS descriptor, flattened;
        a no-op with DNS off. Every _rollout_loss calls it on the tokens it scored."""
        if self.dns_k is not None:
            self._descriptor = z.flatten(1).float()

    def _dns_step(self, dns, g, action, loss, carry):
        """DNS search's step for goals g. The pool: this iteration's candidates action
        (G, n, T, A), with their losses (G, n), after the parents kept last iteration (carry),
        which keep their losses: the model is fixed within a call.
        - Fitness: minus the loss; -inf for an invalid candidate (a NaN score or descriptor).
          Competition score: the mean descriptor distance to the dns_k nearest candidates at
          least as fit (_competition).
        - Parents: the top k by competition score, ties broken by fitness, the fittest always
          first. The fittest is the best candidate, the plan returned.
        - Children: the first half from CEM's Gaussian, the mean and std of the pool's top k by
          fitness (the elites), child 0 its mean (not the best so far, which is kept as
          parent 0 with its score); the second half from the parents' niches in
          turn (_children): each elite joins its nearest parent by descriptor, and a niche is
          the Gaussian of its parent and its elites, or its parent with the elites' std.
        Returns which of this iteration's candidates became parents (G, n; the recorder's cem_elite
        under DNS: new parents only, the carried ones are not in this batch) and their
        competition scores (G, n)."""
        if self._descriptor is None:
            raise ValueError(f"{type(self).__name__} gives DNS no descriptor (_describe)")
        desc, self._descriptor = self._descriptor.view(len(g), self.num_samples, -1), None
        if dns["desc"] is None:  # the parents' descriptors, once their width is known
            dns["loss"] = torch.full(dns["action"].shape[:2], torch.inf, device=self.device)
            dns["desc"] = desc.new_zeros(*dns["action"].shape[:2], desc.shape[-1])
        if carry:
            action, loss, desc = (torch.cat([dns[k][g], x], dim=1)
                                  for k, x in (("action", action), ("loss", loss),
                                               ("desc", desc)))
        # A candidate with a NaN score or a non-finite descriptor (a NaN prediction) is invalid:
        # fitness -inf, so it is fitter than no valid one; competition -inf, so it is a parent
        # only when too few valid candidates remain; descriptor 0, so no distance is NaN.
        valid = loss.isfinite() & desc.isfinite().all(-1)
        fitness = (-loss).where(valid, -torch.inf)
        desc = desc.where(valid[..., None], 0)
        competition = _competition(fitness, desc, self.dns_k).where(valid, -torch.inf)
        rows = torch.arange(len(g), device=self.device)[:, None]
        by_fitness = torch.argsort(fitness, dim=1, descending=True, stable=True)
        key = competition.gather(1, by_fitness)
        key[:, 0] = torch.inf  # the fittest always survives, first
        keep = by_fitness.gather(1, torch.argsort(key, dim=1, descending=True, stable=True))
        keep = keep[:, : self.topk]
        dns["action"][g], dns["loss"][g], dns["desc"][g] = (
            action[rows, keep], loss[rows, keep], desc[rows, keep])
        dns["best"][g] = action[rows[:, 0], by_fitness[:, 0]]
        elites = by_fitness[:, : self.topk]
        owner = torch.cdist(desc[rows, elites], desc[rows, keep],
                            compute_mode="donot_use_mm_for_euclid_dist").argmin(dim=-1)
        joins = ~(elites[:, :, None] == keep[:, None, :]).any(-1)  # a parent is in its own niche
        dns["center"][g], dns["sd"][g] = _children(action[rows, keep], action[rows, elites],
                                                   owner, joins, self.num_samples)
        new = loss.shape[1] - self.num_samples  # this iteration's candidates start here
        elite = _mask(loss, keep)[:, new:]
        return elite, competition[:, new:]

    @staticmethod
    def _projected(mu, goals, project):
        """mu with the goals' plans projected, as a mean of executable plans need not be
        executable; the other goals keep theirs."""
        if project is None:
            return mu
        mu = mu.clone()
        mu[goals] = project(mu[goals])
        return mu

    def _rollout_loss(self, z_obs_0, z_obs_g, action, g, step):
        """Objective of every sample of goals g: (len(g), num_samples)."""
        n = self.num_samples
        z_0 = {k: v[g].repeat_interleave(n, dim=0) for k, v in z_obs_0.items()}
        z_g = {k: v[g].repeat_interleave(n, dim=0) for k, v in z_obs_g.items()}
        with torch.no_grad():
            i_z_obses, _ = self.wm.rollout(
                obs_0=None, act=action.flatten(0, 1), z_obs_0=z_0
            )
        self._describe(i_z_obses["visual"][:, 1:])  # the predicted frames
        return self.objective_fn(i_z_obses, z_g, step=step).view(len(g), n)


def _check_search(horizon, opt_steps, topk, num_samples, horizon_schedule, dns_k):
    """Refuse search options that CEMPlanner cannot run as documented."""
    if horizon_schedule is not None:
        h = list(horizon_schedule)
        if not h or h[0] != horizon or any(b > a or b < 1 for a, b in zip(h, h[1:])):
            raise ValueError(f"horizon_schedule {h} must start at horizon {horizon} and not grow")
        if len(h) > opt_steps:
            raise ValueError(f"horizon_schedule {h} is longer than opt_steps {opt_steps}")
    if dns_k is not None:
        if dns_k < 1 or topk > num_samples:
            raise ValueError(f"dns_k {dns_k} must be >= 1, topk {topk} <= num_samples")
        if horizon_schedule is not None:
            raise ValueError("DNS search runs on a fixed horizon: unset horizon_schedule")


def _mask(x, idx):
    """A bool mask like x (G, n), True at the columns idx (G, k)."""
    return torch.zeros_like(x, dtype=torch.bool).scatter_(1, idx, True)


def _children(parents, elites, owner, joins, n):
    """The Gaussians of n children (_dns_step): their means and stds, (G, n, T, A) each.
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
