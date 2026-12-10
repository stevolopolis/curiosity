"""Predicted vs realized prediction error of every CEM candidate (Hanqi, 2026-12-10).

ProbedContactPredErrorPolicy is ContactPredErrorPolicy (online/curiosity.py) that, at probe
rows, keeps the last CEM iteration's candidates and plays each in a copy of the world:

- probe rows: the first CEM call at or after every probe_every loop steps (from probe_from).
- predicted: per candidate and model step t, the head's estimate e(z_t, a_t) on the latents
  CEM's rollout imagines from the current frame alone, as _ScoreCEM._rollout_loss scores them
  (their sum is minus CEM's loss: checked, stored as `pred_sum_check`).
- realized: the same actions played in the simulator from the row's state (the goal env,
  updated to the target's world: online_train.py passes task["sim"], ["world"], ["seed"]); the
  real frames encoded under the current model with the stream's real history before them
  (up to num_hist frames, as the head's own targets are built, PredErrorPolicy._batch); per t,
  the log of the one-step prediction's mean squared error at frame t + 1, on the visual and
  proprio tokens: the head's target.
- the returned plan (CEM's mean, projected) is played and scored the same way, as row -1.

Probing reads the model and the stream, draws from no RNG the run draws from, steps no
stream env and trains nothing: a probed run is the run without probes. Each probe is saved to
<run>/probe/step<k>.npz: state0, candidate actions (normalized), predicted and realized
(samples + 1, T), and the simulated agent and object positions after each env step.

The simulator restarts from the row's state vector, which holds the agent's velocity but not
the objects': an object moving at the row's start starts at rest in the copy.
`plan_first_state` (the copy's state after the plan's first model step) lets the analysis
compare the copy with the stream's own next state.
"""

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from online.curiosity import ContactPredErrorPolicy
from online.environment import to_prepare
from online.policies import clip_to_arena

log = logging.getLogger(__name__)


class _Capture:
    """Forwards to the recorder (if any) and keeps the last scored batch."""

    def __init__(self, inner):
        self.inner, self.action, self.loss = inner, None, None

    def record(self, g, action, loss):
        self.action, self.loss = action.detach().clone(), loss.detach().clone()
        if self.inner is not None:
            self.inner.record(g, action, loss)

    def planned(self, plan, goals):
        if self.inner is not None:
            self.inner.planned(plan, goals)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class ProbedContactPredErrorPolicy(ContactPredErrorPolicy):
    def __init__(self, probe_every=500, probe_from=500, probe_dir=None, **kwargs):
        super().__init__(**kwargs)
        self.probe_every, self._next_probe = probe_every, probe_from
        self.probe_dir = Path(probe_dir) if probe_dir else None
        self._steps_seen = 0  # env steps acted so far
        self._loop_step = 0  # the loop step of the chunk in progress
        self._sim = self._world = self._seed_val = self._env = None

    def set_task(self, task):
        super().set_task(task)
        self._sim, self._world = task.get("sim"), task.get("world")
        self._seed_val = task.get("seed", 0)

    def act(self, env, obs):
        self._env = env
        if self._steps_seen % self.frameskip == 0:
            self._loop_step = self._steps_seen // self.frameskip + 1
        self._steps_seen += 1
        return super().act(env, obs)

    def _choose(self, obs):
        cem_row = self._replay_len() >= self.min_replay
        probe = (cem_row and self.probe_dir is not None and self._sim is not None
                 and self._loop_step >= self._next_probe)
        if not probe:
            return super()._choose(obs)
        state0 = np.asarray(self._env._get_obs(), dtype=np.float32)
        inner = self.cem.recorder
        self.cem.recorder = cap = _Capture(inner)
        try:
            action = super()._choose(obs)
        finally:
            self.cem.recorder = inner
        plan = torch.cat([action.to(self.device), self._memo], dim=1) if self._memo is not None \
            else action.to(self.device)
        devices = [self.device] if torch.device(self.device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):  # the run's RNG streams stay untouched
            self._probe(obs, state0, cap.action[0], cap.loss[0], plan[0])
        while self._next_probe <= self._loop_step:
            self._next_probe += self.probe_every
        return action

    @torch.no_grad()
    def _probe(self, obs, state0, cands, loss, plan):
        """cands (samples, T, adim), loss (samples,), plan (T', adim): see the module doc."""
        T = cands.shape[1]
        if plan.shape[0] < T:  # the memo is one shorter: pad with zeros (scored, flagged)
            plan = torch.cat([plan, plan.new_zeros(T - plan.shape[0], plan.shape[1])])
        acts = torch.cat([cands, plan[None, :T]])  # (S + 1, T, adim)
        predicted = self._predicted(obs, acts)
        frames, positions, first = self._simulate(state0, acts)
        realized = self._realized(frames, acts)
        path = self.probe_dir / f"step{self._loop_step}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, step=self._loop_step, state0=state0, actions=acts.cpu().numpy(),
            predicted=predicted.cpu().numpy(), realized=realized.cpu().numpy(),
            positions=positions, cem_loss=loss.cpu().numpy(),
            pred_sum_check=(predicted[:-1].sum(1) + loss).abs().max().item(),
            plan_first_state=first, predictor_training=self.wm.predictor.training,
        )
        log.info(f"probe step {self._loop_step}: |pred sum + loss| max "
                 f"{(predicted[:-1].sum(1) + loss).abs().max().item():.2e}, corr(pred, real) "
                 f"{np.corrcoef(predicted.sum(1).cpu(), realized.sum(1).cpu())[0, 1]:.3f}")

    def _predicted(self, obs, acts):
        """The head's estimates on CEM's imagined rollout from the current frame: (S, T)."""
        o = self.preprocessor.transform_obs({k: v[None, None] for k, v in obs.items()})
        z0 = self.wm.encode_obs({k: v.to(self.device) for k, v in o.items()})
        z0 = {k: v.repeat_interleave(len(acts), dim=0) for k, v in z0.items()}
        z = self.wm.rollout(obs_0=None, act=acts, z_obs_0=z0)[1]
        i_z, _ = self.wm.separate_emb(z)
        return self._score(i_z["visual"][:, :-1].flatten(2), acts)

    def _simulate(self, state0, acts):
        """Each action sequence played in a copy of the world from state0: per model step's end
        frame {visual (S, T, h, w, 3) uint8, proprio (S, T, p)}, the agent and object positions
        after each env step (S, T * frameskip, state dim), and the plan's state after its first
        model step."""
        sim, fs = self._sim, self.frameskip
        env_acts = self.preprocessor.denormalize_actions(
            acts.cpu().reshape(len(acts), -1, fs, self.action_dim // fs)).numpy()
        vis, prop, pos = [], [], []
        for seq in env_acts:
            sim.update_env(self._world)
            sim.prepare(self._seed_val, to_prepare(state0, sim.sim_hz))
            v, p, s = [], [], []
            for t in range(seq.shape[0]):
                for a in seq[t]:
                    o, _, _, info = sim.step(clip_to_arena(sim, a.astype(np.float32)))
                    s.append(info["state"])
                v.append(o["visual"])
                p.append(o["proprio"])
            vis.append(np.stack(v)); prop.append(np.stack(p)); pos.append(np.stack(s))
        first = pos[-1][fs - 1]
        return {"visual": np.stack(vis), "proprio": np.stack(prop)}, np.stack(pos), first

    def _realized(self, frames, acts):
        """The log one-step prediction error of each real transition, under the current model,
        with the stream's real history before the row: (S, T)."""
        n = self.wm.num_hist
        h = min(n, len(self._acts) + 1)  # real frames up to the current one, since the last jump
        hist = {k: v[-h:] for k, v in self._store.items()}  # newest: the current frame
        S, T = acts.shape[:2]
        visual = torch.cat([hist["visual"][None].expand(S, -1, -1, -1, -1),
                            torch.as_tensor(frames["visual"], device=self.device)], dim=1)
        proprio = torch.cat([
            hist["proprio"][None].expand(S, -1, -1),
            self.preprocessor.normalize_proprios(
                torch.as_tensor(frames["proprio"], dtype=torch.float32)).to(self.device)], dim=1)
        act = torch.cat([hist["action"][:-1][None].expand(S, -1, -1), acts,
                         acts.new_zeros(S, 1, acts.shape[-1])], dim=1)
        out = []
        for i in range(0, S, 25):  # encode 25 sequences at a time
            vi = self.preprocessor.transform(self.preprocessor.preprocess_obs_visual(visual[i:i + 25]))
            z = self.wm.encode({"visual": vi, "proprio": proprio[i:i + 25]}, act[i:i + 25])
            errs = []
            for t in range(T):
                p = h - 1 + t  # the frame the transition starts from
                lo = max(0, p - n + 1)
                c = p - lo + 1
                idx = torch.arange(lo, lo + n, device=self.device).clamp_max(p)  # right-padded
                window = z[:, idx]
                pred = self._predict(window, torch.full((len(z),), c, device=self.device))
                z_next = self.wm.visual_prop(z)[:, p + 1].flatten(1)
                err = F.mse_loss(pred, z_next, reduction="none").mean(dim=1)
                errs.append(err.clamp_min(1e-12).log())
            out.append(torch.stack(errs, dim=1))
        return torch.cat(out)
