from contextlib import nullcontext
from functools import partial

from models.vit import patch_inference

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
        fast_dino=False,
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
        self.fast_dino = fast_dino
        if fast_dino and (getattr(wm.encoder, "feature_key", None) != "x_norm_patchtokens"
                          or wm.concat_dim != 1):
            raise ValueError("fast_dino requires spatial DINO patch tokens")
        self.horizon = horizon
        self.topk = topk
        self.num_samples = num_samples
        self.var_scale = var_scale
        self.opt_steps = opt_steps
        self.eval_every = eval_every
        self.logging_prefix = logging_prefix
        # Score one goal at a time for DINO-WM. Noise and elites still use every sample.
        if hasattr(wm, "encoder_image_size"):
            rollout_batch = num_samples
        self.rollout_batch = rollout_batch  # samples per wm.rollout call: whole goals, >= 1
        self.recorder = None  # takes each scored batch and the plan (online/trajectory.py)

    def _inference(self, z_obs_0):
        if self.fast_dino:
            return patch_inference(z_obs_0["visual"].shape[2])
        return nullcontext()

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

    def plan(self, obs_0, obs_g, actions=None, step=None, active=None, project=None):
        """
        Args:
            actions: normalized
            active: (B,) bool, the goals to optimize (default all); the rest keep their mu
            project: maps normalized actions (B, ..., T, action_dim) to the ones the env
                executes; applied to each sampled batch before scoring, so the top k refit mu
                and sigma on executable actions, and to the active goals' mu that is evaluated
                and returned
        Returns:
            actions: (B, T, action_dim) torch.Tensor, T <= self.horizon
        """
        z_obs_0, z_obs_g = self._encoded(obs_0, obs_g)  # the start frames, once per plan

        mu, sigma = self.init_mu_sigma(obs_0, actions)
        mu, sigma = mu.to(self.device), sigma.to(self.device)
        n_evals = mu.shape[0]
        goals = torch.arange(n_evals, device=self.device)
        if active is not None:  # the rest still draw noise, so active goals keep their draws
            goals = goals[torch.as_tensor(active, device=self.device)]
        chunk = max(1, self.rollout_batch // self.num_samples)  # goals per wm.rollout

        for i in tqdm(range(self.opt_steps)):
            noise = torch.stack([  # one draw per goal, as the per-goal loop drew
                torch.randn(self.num_samples, self.horizon, self.action_dim)
                for _ in range(n_evals)
            ])
            action = noise.to(self.device) * sigma[:, None] + mu[:, None]
            action[:, 0] = mu  # optional: make the first one mu itself
            if project is not None:
                action = project(action)
            losses = []
            for c in range(0, len(goals), chunk):
                g = goals[c : c + chunk]
                with self._inference(z_obs_0):
                    loss = self._rollout_loss(z_obs_0, z_obs_g, action[g], g, step)
                if self.recorder is not None:  # copy the batch scored off the path
                    self.recorder.record(g, action[g], loss)
                topk_idx = torch.argsort(loss, dim=1)[:, : self.topk]
                topk_action = action[g[:, None], topk_idx]  # (goals, topk, T, action_dim)
                losses.append(loss.gather(1, topk_idx[:, :1]))
                mu[g] = topk_action.mean(dim=1)
                sigma[g] = topk_action.std(dim=1)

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

        plan = self._projected(mu, goals, project)
        if self.recorder is not None:
            self.recorder.planned(plan, goals)
        return plan, np.full(n_evals, np.inf)  # all valid

    def record_score_map(self, obs_0, obs_g, project=None, step=None, real=None):
        """Hand the recorder, if set, every goal's score map from obs_0 toward obs_g: the
        objective plan would give fixed plans of horizon model steps (_score), mapped by project
        and scored at step as plan maps and scores its samples; and real, the policy's score of
        those plans run in the env (the recorder's true map). A policy calls it at each chunk
        start, whether or not CEM plans there, with the objective's state (hist) set as for plan;
        the recorder scores the maps on a probe row alone. It draws from no RNG."""
        if self.recorder is None:
            return
        goals = torch.arange(obs_0["visual"].shape[0], device=self.device)
        score = partial(self._score, obs_0, obs_g, g=goals, step=step)
        self.recorder.record_map(goals, self.horizon, project, score, real)

    def _encoded(self, obs_0, obs_g):
        """The start and goal frames, encoded."""
        trans = [move_to_device(self.preprocessor.transform_obs(o), self.device)
                 for o in (obs_0, obs_g)]
        with torch.no_grad():
            return self.wm.encode_obs(trans[0]), self.wm.encode_obs(trans[1])

    def _score(self, obs_0, obs_g, action, g, step=None):
        """Minus the objective of given plans action (len(g), n, T, action_dim), normalized, of
        goals g from start and goal frames obs_0 and obs_g, as plan scores its samples:
        num_samples plans per _rollout_loss call, the last padded with its last plan, so every
        call has the shape of plan's: (len(g), n)."""
        z_obs_0, z_obs_g = self._encoded(obs_0, obs_g)
        n = action.shape[1]
        pad = action[:, -1:].expand(-1, -n % self.num_samples, -1, -1)
        batches = torch.cat([action, pad], dim=1).split(self.num_samples, dim=1)
        with self._inference(z_obs_0):
            losses = [self._rollout_loss(z_obs_0, z_obs_g, a, g, step) for a in batches]
        loss = torch.cat(losses, 1)
        return -loss[:, :n]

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
        return self.objective_fn(i_z_obses, z_g, step=step).view(len(g), n)
