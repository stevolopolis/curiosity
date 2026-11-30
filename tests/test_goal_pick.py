"""FeasibleGoalPolicy.pick takes the start frame nearest the current frame in the world model's
visual latent space: the encoder decides, not the pixels, over every start frame."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from online.policies import FeasibleGoalPolicy


class _Preprocessor:  # transform_obs's types: float tensors, the (frames, 1) lead kept
    def transform_obs(self, obs):
        return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in obs.items()}


def _frame(value):
    return {"visual": np.full((2, 2, 3), value, np.uint8), "proprio": np.zeros(2, np.float32)}


@pytest.mark.parametrize("latent, nearest", [
    (lambda v: v, 150),  # the pixels: 5 is nearest 4, in the second 128-frame batch
    (lambda v: torch.where(v < 5, v, 1000 + v), 3),  # an encoder that sends 5 far: 2 is nearest
])
def test_pick_is_nearest_in_the_encoder_latent(latent, nearest):
    policy = FeasibleGoalPolicy.__new__(FeasibleGoalPolicy)  # pick alone: no CEM
    policy.preprocessor = _Preprocessor()
    encode = lambda obs: {"visual": latent(obs["visual"].mean(dim=(2, 3, 4)))[:, :, None]}
    policy.cem = SimpleNamespace(wm=SimpleNamespace(encode_obs=encode), device=torch.device("cpu"))
    values = [20 + i for i in range(200)]  # far from 4 either way
    values[3], values[150] = 2, 5
    assert policy.pick(_frame(4), [_frame(v) for v in values]) == nearest
