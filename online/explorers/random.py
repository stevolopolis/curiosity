"""RandomPolicy: N(0, 1) model actions (online/explorers/base.py has the interface)."""

import torch

from online.explorers.base import _ChunkPolicy


class RandomPolicy(_ChunkPolicy):
    """N(0, 1) model actions in normalized space, one draw per chunk."""

    def __init__(self, preprocessor, frameskip, action_dim, seed, **kwargs):
        super().__init__(preprocessor, frameskip)
        self.action_dim = action_dim
        self.generator = torch.Generator().manual_seed(seed)

    def _plan(self, obs):
        return torch.randn(1, 1, self.action_dim, generator=self.generator)
