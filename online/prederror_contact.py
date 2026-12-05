"""Alternate error-seeking plans with contact play, sharing one prediction-error head."""

import torch

from online.curiosity import PredErrorPolicy
from online.policies import clip_to_arena


class ContactPredErrorPolicy(PredErrorPolicy):
    """Count complete chunks across targets; collect both phases into PredErrorPolicy's replay.

    observe scores the executed chunk before either model learns from it. In contact mode its
    action sequence is known only after execution, but the head and WM stay fixed throughout
    the chunk. This is a one-step calibration score, not CEM's summed imagined-rollout score.
    """

    def __init__(self, planning_steps, contact_steps, head_contact_only=False, **kwargs):
        if planning_steps < 1 or contact_steps < 1:
            raise ValueError("planning_steps and contact_steps must both be positive")
        if kwargs.get("warmup", 0) != 0:
            raise ValueError("Use the alternating schedule with warmup=0")
        super().__init__(**kwargs)
        self.planning_steps = planning_steps
        self.contact_steps = contact_steps
        self.head_contact_only = head_contact_only
        self._completed_env_steps = 0
        self._using_contact = False
        self._history_length = 0
        self._head_updates = 0
        self._head_updates_chunk = 0

    def _contact_phase(self):
        chunk = self._completed_env_steps // self.frameskip
        return chunk % (self.planning_steps + self.contact_steps) >= self.planning_steps

    def act(self, env, obs):
        first = self._completed_env_steps % self.frameskip == 0
        contact = self._contact_phase()
        if first:
            self._head_updates_chunk = 0
        if first and contact != self._using_contact:
            self._memo = None  # Do not reuse a plan made before a contact excursion.
            self._queue = []
            if contact:
                self.contact.set_task({})  # Start a new approach from the current position.
        self._using_contact = contact
        if contact:
            if first:
                self._start_chunk(obs)  # Close the previous transition and train the same head.
            action = self.contact.act(env, obs)
            executed = clip_to_arena(env, action) if self.arena_clip else action
            self._contact.append((obs, executed))
        else:
            action = super().act(env, obs)
        if first:
            self._history_length = min(self.wm.num_hist, len(self._acts) + int(contact))
        self._completed_env_steps += 1
        return action

    def _train(self):
        if self.head_contact_only and not self._using_contact:
            return  # Keep collecting both phases; only the head's optimizer is gated.
        super()._train()
        self._head_updates_chunk += self.train_steps
        self._head_updates += self.train_steps

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        stats = {
            "policy/contact_phase": int(self._using_contact),
            "policy/cem_active": int(not self._using_contact
                                     and self._replay_len() >= self.min_replay),
            "policy/replay_size": self._replay_len(),
            "policy/history_valid": int(len(obs_buffer) >= self._history_length > 0),
            "policy/head_gradient_steps": self._head_updates_chunk,
            "policy/head_gradient_steps_total": self._head_updates,
        }
        if not stats["policy/history_valid"]:  # Exclude windows crossing a put-back intervention.
            return stats
        n = self._history_length
        frame = {k: v[-n:][None] for k, v in self._store.items()}
        visual = self.preprocessor.preprocess_obs_visual(frame["visual"])
        obs = {"visual": self.preprocessor.transform(visual), "proprio": frame["proprio"]}
        obs = {k: torch.cat([v, obs_buffer[-1][k][:, -1:].to(self.device)], dim=1)
               for k, v in obs.items()}
        action = act_buffer[-1].to(self.device)
        actions = frame["action"].clone()
        actions[:, -1:] = action  # Use what the env executed, including arena clipping.
        actions = torch.cat([actions, torch.zeros_like(action)], dim=1)
        z = self.wm.encode(obs, actions)
        estimate = self._score(self.wm.visual_only(z)[:, n - 1].flatten(1), action[:, 0])
        predicted = self._predict(z[:, :n], torch.tensor([n], device=self.device))
        target = self.wm.visual_prop(z)[:, n].flatten(1)
        squared = (predicted - target).square()
        error = squared.mean()
        visual_dim = self.wm.encoder.emb_dim
        log_error = error.clamp_min(1e-12).log()
        stats.update({
            "policy/estimated_log_error": float(estimate.item()),
            "policy/realized_log_error": float(log_error),
            "policy/log_error_bias": float(estimate.item() - log_error),
            "policy/realized_mse": float(error),
            "policy/realized_visual_mse": float(squared[:, :visual_dim].mean()),
            "policy/realized_proprio_mse": float(squared[:, visual_dim:].mean()),
            "policy/history_frames": n,
        })
        return stats

    def checkpoint_state(self):
        """Return diagnostic head weights; without replay/optimizer these are not resumable."""
        return {
            "heads": {k: v.detach().cpu().clone() for k, v in self.heads.state_dict().items()},
            "completed_env_steps": self._completed_env_steps,
            "planning_steps": self.planning_steps,
            "contact_steps": self.contact_steps,
            "head_contact_only": self.head_contact_only,
            "head_gradient_steps_total": self._head_updates,
            "hidden": self.heads[0][0].out_features,
            "input_dim": self.heads[0][0].in_features,
            "target": "natural log of mean visual-plus-proprio feature prediction MSE",
        }
