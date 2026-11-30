"""NoveltyPolicy's memory holds the newest `memory` chunk-start frames, or every one for None,
and encodes what it holds; a memory that cannot hold k frames is refused."""

import numpy as np
import pytest
import torch

from online.novelty import NoveltyPolicy


@pytest.mark.parametrize("memory, kept", [(3, [2, 3, 4]), (None, [0, 1, 2, 3, 4])])
def test_memory_keeps_the_newest_frames(memory, kept):
    policy = NoveltyPolicy.__new__(NoveltyPolicy)  # _start_chunk alone: no world model
    policy.memory, policy.device, policy._frames = memory, torch.device("cpu"), None
    policy._encode_memory = lambda: policy._frames.clone()  # the frames it would encode
    for i in range(5):
        policy._start_chunk({"visual": np.full((2, 2, 3), i, np.uint8)})
    assert policy._frames[:, 0, 0, 0].tolist() == kept
    assert torch.equal(policy._latents, policy._frames)


@pytest.mark.parametrize("memory", [3, 0, -1, 66.0])
def test_memory_below_k_is_refused(memory):
    with pytest.raises(ValueError, match="memory is null or an integer >= k"):
        NoveltyPolicy(None, None, 5, 10, 0, None, k=10, warmup=0, contact=None, memory=memory)
