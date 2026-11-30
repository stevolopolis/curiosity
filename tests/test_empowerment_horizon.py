"""_gain_horizon is the Jacobian of the rollout's last predicted token with respect to the plan's
H actions, column h * action_dim + i for a_h's dim i, per sample."""

import torch

from online.empowerment import _gain_horizon


class _Model:  # wm.rollout's contract: z_obs_0's m + 1 frames, then a frame per later action
    def __init__(self, dim, action_dim):
        g = torch.Generator().manual_seed(0)
        self.A = torch.randn(dim, dim, generator=g) / dim**0.5
        self.B = torch.randn(action_dim, dim, generator=g)

    def rollout(self, obs_0, act, z_obs_0):
        z = z_obs_0["visual"]  # (b, m + 1, 2, dim): a visual token, then the action's
        for t in range(z.shape[1] - 1, act.shape[1]):
            token = torch.tanh(z[:, -1] @ self.A + act[:, t, None] @ self.B + z[:, 0])
            z = torch.cat([z, token[:, None]], dim=1)
        return None, z

    def visual_prop(self, z):  # as VWorldModel's with concat_dim=0: (b, t, tokens, dim)
        return z[:, :, :-1, :]


def test_gain_horizon_is_the_jacobian_of_the_last_token():
    b, m, H, d, dim = 3, 2, 4, 2, 5
    wm = _Model(dim, d)
    g = torch.Generator().manual_seed(1)
    z_0 = {"visual": torch.randn(b, m + 1, 2, dim, generator=g),
           "proprio": torch.randn(b, m + 1, 2, generator=g)}
    act = torch.randn(b, m + H, d, generator=g)
    G = _gain_horizon(wm, z_0, act, m)
    assert G.shape == (b, dim, H * d)
    for i in range(b):
        def last(plan):
            plan = torch.cat([act[i : i + 1, :m], plan.view(1, H, d)], dim=1)
            z_i = {k: v[i : i + 1] for k, v in z_0.items()}
            return wm.visual_prop(wm.rollout(None, plan, z_i)[1][:, -1:]).flatten()

        J = torch.autograd.functional.jacobian(last, act[i, m:].flatten())
        torch.testing.assert_close(G[i], J)
