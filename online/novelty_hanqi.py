"""Novelty alternating with contact play (Hanqi, 2026-12-08): NoveltyPolicy's CEM for
explore_chunks chunks, then contact.yaml's ContactPolicy for contact_chunks chunks, counted
across targets, as ContactPredErrorPolicy alternates prederror with contact (online/curiosity.py).

- Every chunk start's frame joins the novelty memory, contact chunks' included. So the explore
  phases seek frames that neither phase has seen yet, contact's pushes among them.
- A contact chunk only appends its frame. The memory is encoded at the next explore chunk's start
  (NoveltyPolicy._start_chunk), under the encoder of that chunk.
- Each contact phase starts a new push from where the agent stands. A plan made before a contact
  phase is stale after it, so its unexecuted tail is dropped.
- Contact play ignores max_action, as prederror_contact's does: the cap binds the explore chunks
  alone.
- The alternation replaces the warm-up: warmup must be 0. The search (CEM or DNS, policy.cem)
  is NoveltyPolicy's.
"""

import torch

from online.novelty import NoveltyPolicy
from online.policies import _ChunkPolicy


class ContactNoveltyPolicy(NoveltyPolicy):
    """NoveltyPolicy alternating explore_chunks chunks of its own play (random draws until the
    memory holds k frames, then CEM) with contact_chunks chunks of contact play, from the first
    chunk. contact_first starts with contact instead."""

    def __init__(self, explore_chunks, contact_chunks, contact_first=False, **kwargs):
        if explore_chunks < 1 or contact_chunks < 1:
            raise ValueError("explore_chunks and contact_chunks must both be positive")
        if kwargs.get("warmup", 0) != 0:
            raise ValueError("the alternation replaces the warm-up: set warmup 0")
        super().__init__(**kwargs)
        self.explore_chunks = explore_chunks
        self.contact_chunks = contact_chunks
        self.contact_first = contact_first
        self._steps = 0  # env steps so far: NoveltyPolicy's counter stops after the warm-up
        self.in_contact = False  # the chunk in progress is contact play

    def _contact_chunk(self, chunk):
        """Whether chunk (counted from 0) is contact play. A contact phase's first chunk resets
        the contact policy's push, as ContactPredErrorPolicy's does."""
        offset = self.explore_chunks if self.contact_first else 0
        phase = (chunk + offset) % (self.explore_chunks + self.contact_chunks)
        if phase == self.explore_chunks:
            self.contact.set_task({"jumped": True})
        return phase >= self.explore_chunks

    def act(self, env, obs):
        """Contact play in contact chunks, its chunk-start frames joining the memory; else
        _ChunkPolicy's, whose _plan starts each explore chunk."""
        chunk, k = divmod(self._steps, self.frameskip)
        self._steps += 1
        if k == 0:
            self.in_contact = self._contact_chunk(chunk)
            if self.in_contact:
                self._memo = None
                self._add_frame(obs)
        if self.in_contact:
            return self.contact.act(env, obs)
        return _ChunkPolicy.act(self, env, obs)

    def _add_frame(self, obs):
        """Append the frame to the memory without encoding it."""
        frame = torch.as_tensor(obs["visual"], device=self.device)[None]
        self._frames = frame if self._frames is None else torch.cat([self._frames, frame])
