"""Episodic-novelty exploration: CEM, as GoalPolicy runs it, maximizing how far the rollout's
imagined frames lie from the frames the stream has seen, in the world model's own latent space.

- The memory is the stream's chunk-start frames, as uint8 images and nothing else, every one
  since the run began: set_task keeps them, as a never-reset world is one episode.
- At each chunk start the policy adds the current frame, then encodes the memory frames the
  novelty reads under the current encoder, _ENCODE_FRAMES frames at a time. The model changes
  between chunks only, so one encode per chunk keeps every latent current as the encoder adapts.
- A plan's score is the novelty summed over the rollout's predicted tokens. The rollout starts
  from the current frame alone, as the eval's CEM rolls out (_PredictionScoreCEM without real
  frames before it).
- Only a token's visual part counts: the proprio part is the agent's own position, whose novelty
  would reward wandering without touching the block.
The novelty of a visual latent z, by the memory's form:
- novelty (NoveltyPolicy, _Memory): its Euclidean distance to its k-th nearest latent of the
  whole memory (the farthest while the memory holds fewer than k): Proto-RL's form (Yarats et
  al. 2021).
- novelty_urlb (NoveltyURLBPolicy, _APTMemory): APT's particle-based bonus as URLB implements it
  (Liu & Abbeel 2021; Laskin et al. 2021: utils.PBE under agent/icm_apt.yaml, knn_k 12, knn_avg
  true, knn_rms false, knn_clip 0), log(1 + the mean of its distances to its k nearest latents
  of a batch of knn_batch memory frames, drawn anew at each chunk start.
For the first `warmup` steps the policy plays contact (contact.yaml's ContactPolicy, the same
seed), its chunk starts joining the memory; then it plans with CEM. In a never-reset world
(arena_clip) the plans are projected to the actions the env executes (arena_projection).
No heads and no training: the signal is the world model's encoder and predictor alone.
"""

import hydra
import torch

from online.explorers.curiosity import _PredictionScoreCEM, _score_cem, _ScorePolicy

_ENCODE_FRAMES = 128  # frames per encoder call, as PredErrorPolicy's store encodes them (#21)


class _Memory:
    """Every chunk-start frame of the stream (frames: (n, h, w, 3) uint8) and the visual latents
    the novelty reads (latents: (m, dim)): here all n frames' under the encoder of the newest
    chunk start, encoded anew at each add. The novelty is Proto-RL's k-th distance."""

    def __init__(self, wm, preprocessor):
        self.wm = wm
        self.preprocessor = preprocessor
        self.device = next(wm.parameters()).device
        self.frames = None
        self.latents = None
        self.cache_frozen = False
        self._cache = None

    def add(self, obs):
        """Add the chunk-start frame, then encode the frames the novelty reads (_draw)."""
        frame = torch.as_tensor(obs["visual"], device=self.device)[None]
        self.frames = frame if self.frames is None else torch.cat([self.frames, frame])
        indices = self._draw()
        if not self.cache_frozen:
            self.latents = self._encode(indices)
            return
        encoder = self.wm.encoder
        if encoder.training or any(
            p.requires_grad or not name.startswith("base_model.")
            for name, p in encoder.named_parameters()
        ):
            raise RuntimeError("novelty caching requires a frozen encoder in eval mode")
        newest = self._encode(indices.new_tensor([len(self.frames) - 1]))
        if self._cache is None:
            self._cache = newest.new_empty(128, newest.size(1))
        if len(self.frames) > len(self._cache):
            self._cache = torch.cat([self._cache, torch.empty_like(self._cache)])
        self._cache[len(self.frames) - 1] = newest[0]
        self.latents = self._cache[indices]

    def novelty(self, z, k):
        """The distance of each visual latent z (..., dim) to its k-th nearest latent, or its
        farthest while there are fewer than k: (...)."""
        return self._nearest(z, k)[..., -1]

    def _nearest(self, z, k):
        """The Euclidean distances of each visual latent z (..., dim) to its k nearest latents,
        ascending; all of them while there are fewer than k: (..., min(k, m))."""
        dist = torch.cdist(z.flatten(0, -2), self.latents)
        near = dist.topk(min(k, len(self.latents)), dim=-1, largest=False).values
        return near.view(*z.shape[:-1], -1)

    def _draw(self):
        """The frames the novelty reads: all of them, (n,)."""
        return torch.arange(len(self.frames), device=self.device)

    @torch.no_grad()
    def _encode(self, idx):
        """The visual latent of each frame idx (m,) under the current encoder, by encode_obs, as
        the stream's frames are encoded (its memory layout picks the conv kernels: the encoder on
        the transform's channels-last output rounds differently), _ENCODE_FRAMES frames at a
        time: (m, dim). The last call is padded with the last frame: with one shape for every
        call, the allocator reuses its blocks."""
        m = len(idx)
        pad = torch.arange(-(-m // _ENCODE_FRAMES) * _ENCODE_FRAMES, device=self.device)
        latents = []
        for f in idx[pad.clamp_max(m - 1)].split(_ENCODE_FRAMES):
            visual = self.preprocessor.preprocess_obs_visual(self.frames[f, None])
            obs = {  # feed encode_obs a zero proprio; its latent is dropped
                "visual": self.preprocessor.transform(visual),
                "proprio": visual.new_zeros(len(f), 1, len(self.preprocessor.proprio_mean)),
            }
            latents.append(self.wm.encode_obs(obs)["visual"].flatten(1))
        return torch.cat(latents)[:m]


class _APTMemory(_Memory):
    """_Memory as URLB's APT reads it (utils.PBE): the latents are those of a batch of `batch`
    frames, drawn uniformly without replacement at each add from its own generator, seeded by
    seed (all of them, in a drawn order, while it holds no more); the novelty is APT's bonus.
    The memory keeps every frame."""

    def __init__(self, wm, preprocessor, batch, seed):
        super().__init__(wm, preprocessor)
        self.batch = batch
        self._rng = torch.Generator().manual_seed(seed)

    def novelty(self, z, k):
        """log(1 + the mean distance of each visual latent z (..., dim) to its k nearest latents
        of the batch), as PBE with knn_avg, without knn_rms, and knn_clip 0: (...)."""
        return self._nearest(z, k).mean(dim=-1).log1p()

    def _draw(self):
        """batch frames, drawn without replacement: (min(batch, n),)."""
        idx = torch.randperm(len(self.frames), generator=self._rng)[: self.batch]
        return idx.to(self.device)


class NoveltyPolicy(_ScorePolicy):
    """Contact play for the first `warmup` steps, then CEM maximizing the novelty summed over the
    rollout, replanned from the current frame at each chunk start and warm-started from the
    unexecuted tail, as GoalPolicy runs it. The novelty is the memory's (_Memory: the k-th
    distance over the whole memory).
    The CEM is the plan config's sub_planner, with policy.cem's keys, its horizon in model steps
    (_score_cem). online_train.py calls observe after every chunk."""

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
        arena_clip=False,
        max_action=None,
        cem=None,
        **kwargs,
    ):
        super().__init__(wm, preprocessor, frameskip, arena_clip, max_action)
        self.cem, self.reuse_actions = _score_cem(
            _PredictionScoreCEM, wm, preprocessor, frameskip, action_dim, plan_cfg, cem,
            score_fn=self._score, seed=seed,
        )
        self.contact = hydra.utils.instantiate(contact, seed=seed)  # as a contact run builds it
        self.k = k
        self.warmup = warmup
        self._memory = _Memory(wm, preprocessor)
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
            self._memory.add(obs)
        self._env_step += 1
        return self.contact.act(env, obs)

    def _score(self, z_hat):
        """The novelty of each predicted token's visual part; z_hat is its visual_prop."""
        width = self.wm.encoder.emb_dim
        if getattr(self.wm.encoder, "feature_key", None) == "x_norm_patchtokens":
            # visual_prop concatenates proprio to each patch before flattening the frame.
            patches = z_hat.unflatten(-1, (-1, width + self.wm.proprio_dim))
            z = patches[..., :width].flatten(2)
        else:
            z = z_hat[..., :width]
        return self._memory.novelty(z, self.k)

    def _real_hist(self):
        """None: the novelty reads each token alone."""
        return None

    def _real_scores(self, z, horizon):
        """The novelty of each of the real tokens z's (b, m, 1, dim) last horizon: (b, horizon)."""
        return self._memory.novelty(self.wm.visual_only(z[:, -horizon:]).flatten(2), self.k)

    def _plan(self, obs):
        """Add the chunk-start frame to the memory, then CEM's plan."""
        self._memory.add(obs)
        self._set_real(obs)
        obs_0 = {k: v[None, None] for k, v in obs.items()}
        self.cem.record_score_map(obs_0, obs_0, self._project, real=self._real)  # the maps
        actions, _ = self.cem.plan(
            obs_0=obs_0, obs_g=obs_0, actions=self._memo, project=self._project
        )
        self._memo = actions.detach()[:, 1:] if self.reuse_actions else None
        self._first = actions.detach()[:, :1].cpu()
        return self._first


class NoveltyURLBPolicy(NoveltyPolicy):
    """NoveltyPolicy with APT's bonus as URLB implements it (_APTMemory): log(1 + the mean
    distance of a visual latent to its k nearest latents of a batch of knn_batch memory frames,
    drawn at each chunk start, after the frame joins, from the policy's own generator seeded by
    the run's seed. Every score of a chunk (its score map, each CEM iteration) reads that one
    batch. What still differs from URLB's APT (Laskin et al. 2021, agent/icm_apt.py):
    - URLB scores the batch's own states, each one its own nearest neighbour; this scores
      imagined tokens against the batch;
    - URLB uses the ICM trunk. Here each frame uses the world model's full visual latent;
    - URLB trains a DDPG actor-critic on the bonus; this plans on it with CEM."""

    def __init__(self, wm, preprocessor, seed, knn_batch, **kwargs):
        super().__init__(wm=wm, preprocessor=preprocessor, seed=seed, **kwargs)
        self._memory = _APTMemory(wm, preprocessor, knn_batch, seed)
        self._memory.cache_frozen = self.cem.fast_dino
