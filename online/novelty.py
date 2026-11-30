"""Episodic-novelty exploration: CEM, as GoalPolicy runs it, maximizing how far the rollout's
imagined frames lie from the frames the stream has seen, in the world model's own latent space
(APT, Liu & Abbeel 2021; NGU's episodic memory, Badia et al. 2020).

- The memory is the stream's chunk-start frames, as uint8 images and nothing else: every one
  since the run began, or the newest `memory` (>= k) of them. set_task keeps them, as a
  never-reset world is one episode.
- At each chunk start the policy adds the current frame, then encodes the whole memory under the
  current encoder, _ENCODE_FRAMES frames at a time. The model changes between chunks only, so one
  encode per chunk keeps every latent current as the encoder adapts.
- The novelty of a visual latent z is its Euclidean distance to its k-th nearest memory latent
  (the farthest while the memory holds fewer than k).
- A plan's score is the novelty summed over the rollout's predicted tokens. The rollout starts
  from the current frame alone, as the eval's CEM rolls out (_PredictionScoreCEM without real
  frames before it).
- Only a token's visual part counts: the proprio part is the agent's own position, whose novelty
  would reward wandering without touching the block.
Until the memory holds k frames the policy draws the random policy's actions, as the curiosity
policies do before min_replay; in a never-reset world (arena_clip) plans and draws alike are
projected to the actions the env executes (arena_projection). For the first `warmup` steps
(none by default) it plays contact (contact.yaml's ContactPolicy, the same seed), its chunk
starts joining the memory. observe returns the novelty of the newest real frame, the chunk's
end, against the memory before that frame joins it; online_train.py logs it as policy/novelty.
No heads and no training: the signal is the world model's encoder and predictor alone.
"""

from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from online.curiosity import _PredictionScoreCEM
from online.policies import _ChunkPolicy
from plan import DummyWandbRun
from utils import move_to_device

_ENCODE_FRAMES = 128  # frames per encoder call, as PredErrorPolicy's store encodes them (#21)


class NoveltyPolicy(_ChunkPolicy):
    """Contact play for the first `warmup` steps, then random draws until the memory holds k
    frames, then CEM maximizing the novelty summed over the rollout, replanned from the current
    frame at each chunk start and warm-started from the unexecuted tail, as GoalPolicy runs it.
    The CEM is the plan config's sub_planner, with its horizon in model steps. online_train.py
    calls observe after every chunk."""

    def __init__(
        self,
        wm,
        preprocessor,
        frameskip,
        action_dim,
        seed,
        plan_cfg,
        k,
        warmup,
        contact,
        memory=None,
        arena_clip=False,
        **kwargs,
    ):
        if memory is not None and not (isinstance(memory, int) and memory >= k):  # k to score
            raise ValueError(f"novelty: memory is null or an integer >= k ({k}); got {memory!r}")
        super().__init__(preprocessor, frameskip, arena_clip)
        path = Path(__file__).resolve().parents[1] / "conf" / plan_cfg
        plan = OmegaConf.load(path).planner
        sub = OmegaConf.to_container(plan.sub_planner)
        del sub["target"]
        sub["horizon"] //= frameskip  # env steps -> model steps, as GoalPolicy gets it
        self.cem = _PredictionScoreCEM(
            self._score,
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
        self.k = k
        self.warmup = warmup
        self.memory = memory
        self.action_dim = action_dim
        self.device = next(wm.parameters()).device
        self._act_rng = torch.Generator().manual_seed(seed)  # the draws, as RandomPolicy's
        self._frames = None  # the memory: (frames, h, w, 3) uint8
        self._latents = None  # the memory under the encoder of this chunk start: (frames, dim)
        self._memo, self._env_step = None, 0

    def set_task(self, task):
        super().set_task(task)
        self.contact.set_task(task)  # keep the memory and the memo: the target is irrelevant

    def act(self, env, obs):
        """Contact play for the first warmup steps, each chunk start joining the memory, then
        _ChunkPolicy's."""
        if self._env_step >= self.warmup * self.frameskip:
            return super().act(env, obs)
        if self._env_step % self.frameskip == 0:
            self._start_chunk(obs)
        self._env_step += 1
        return self.contact.act(env, obs)

    @torch.no_grad()
    def observe(self, obs_buffer, act_buffer):
        """The novelty of the newest real frame, the newest segment's end, against the memory
        encoded at this chunk's start (no update since), which the frame joins at the next.
        Nothing with an empty buffer."""
        if not obs_buffer:
            return {}
        obs = move_to_device({k: v[:, -1:] for k, v in obs_buffer[-1].items()}, self.device)
        z = self.wm.encode_obs(obs)["visual"].flatten(1)
        return {"policy/novelty": float(self._novelty(z))}

    def _start_chunk(self, obs):
        """Add the chunk-start frame to the memory, keep the newest `memory` (all for None), then
        encode the memory."""
        frame = torch.as_tensor(obs["visual"], device=self.device)[None]
        self._frames = frame if self._frames is None else torch.cat([self._frames, frame])
        self._frames = self._frames[-self.memory :] if self.memory else self._frames
        self._latents = self._encode_memory()

    @torch.no_grad()
    def _encode_memory(self):
        """Each memory frame's visual latent under the current encoder, by encode_obs, as the
        stream's frames are encoded (its memory layout picks the conv kernels: the encoder on
        the transform's channels-last output rounds differently), _ENCODE_FRAMES frames at a
        time: (frames, dim). The last call is padded with the newest frame: with one shape for
        every call, the allocator reuses its blocks."""
        n = len(self._frames)
        frames = torch.arange(-(-n // _ENCODE_FRAMES) * _ENCODE_FRAMES, device=self.device)
        latents = []
        for f in frames.clamp_max(n - 1).split(_ENCODE_FRAMES):
            visual = self.preprocessor.preprocess_obs_visual(self._frames[f, None])
            obs = {  # feed encode_obs a zero proprio; its latent is dropped
                "visual": self.preprocessor.transform(visual),
                "proprio": visual.new_zeros(len(f), 1, len(self.preprocessor.proprio_mean)),
            }
            latents.append(self.wm.encode_obs(obs)["visual"].flatten(1))
        return torch.cat(latents)[:n]

    def _novelty(self, z):
        """The Euclidean distance of each visual latent z (..., dim) to its k-th nearest memory
        latent, or its farthest while the memory holds fewer than k: (...)."""
        dist = torch.cdist(z.flatten(0, -2), self._latents)
        k = min(self.k, len(self._latents))
        return dist.kthvalue(k, dim=-1).values.view(z.shape[:-1])

    def _score(self, z_hat):
        """The novelty of each predicted token's visual part; z_hat is its visual_prop."""
        return self._novelty(z_hat[..., : self.wm.encoder.emb_dim])  # drop proprio: agent xy

    def _plan(self, obs):
        """Start the chunk, then the random policy's draw until the memory holds k frames, then
        CEM's plan."""
        self._start_chunk(obs)
        if len(self._frames) < self.k:
            action = torch.randn(1, 1, self.action_dim, generator=self._act_rng)
            return action if self._project is None else self._project(action)
        obs_0 = {k: v[None, None] for k, v in obs.items()}
        actions, _ = self.cem.plan(
            obs_0=obs_0, obs_g=obs_0, actions=self._memo, project=self._project
        )
        self._memo = actions.detach()[:, 1:] if self.reuse_actions else None
        return actions.detach()[:, :1].cpu()
