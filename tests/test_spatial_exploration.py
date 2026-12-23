"""A frame has many spatial tokens, each with a copy of the same proprioception."""

from types import SimpleNamespace

import torch
from torch import nn

from online.explorers.novelty import _APTMemory, NoveltyURLBPolicy
from online.updaters import FullFinetuner


def test_predicted_novelty_uses_every_patch_and_no_proprioception():
    policy = object.__new__(NoveltyURLBPolicy)
    wm = nn.Linear(1, 1)
    wm.encoder = SimpleNamespace(emb_dim=2, feature_key="x_norm_patchtokens")
    wm.proprio_dim = 1
    policy.wm, policy.k = wm, 12
    policy._memory = _APTMemory(wm, None, 1024, 0)
    policy._memory.latents = torch.arange(13.)[:, None].expand(-1, 6)
    patches = torch.tensor([[[[1., 2.], [3., 4.], [5., 6.]]]])
    distances = (patches.flatten(2) - policy._memory.latents).norm(dim=-1)
    expected = distances.sort().values[..., :12].mean(-1, keepdim=True).log1p()
    for xy in (0., 100.):
        predicted = torch.cat([patches, torch.full_like(patches[..., :1], xy)], -1)
        torch.testing.assert_close(policy._score(predicted.flatten(2)), expected)


def test_uneven_microbatch_preserves_window_weights_and_one_step():
    class Model(nn.Module):
        num_hist, num_pred, train_decoder, vcreg = 3, 1, False, False

        def __init__(self):
            super().__init__()
            self.encoder = nn.Identity()
            self.encoder.base_model = nn.Linear(1, 1).requires_grad_(False)
            self.action_encoder = nn.Linear(1, 1)
            self.proprio_encoder = nn.Linear(1, 1)
            self.predictor = nn.Linear(1, 1, bias=False)

        def forward(self, obs, act):
            loss = self.predictor(obs["visual"]).square().mean()
            return None, None, None, loss, {"loss": loss}

    model = Model()
    with torch.no_grad():
        model.predictor.weight.fill_(1.)
    trainer = FullFinetuner(model, 1e-4, 1e-7, 1e-4, microbatch=2, persistent_optimizer=True)
    trainer._prepare_segment = lambda x, a: (x, a)
    frames = torch.arange(12.).view(3, 4, 1)
    terms = trainer.finetune([{"visual": frames}], [torch.zeros_like(frames)], merge=False)
    torch.testing.assert_close(torch.tensor(terms[0]["loss"]), frames.square().mean())
    torch.testing.assert_close(model.predictor.weight.grad.squeeze(), 2 * frames.square().mean())
    state = trainer._optimizer["predictor_optimizer"].state[model.predictor.weight]
    assert state["step"] == 1


def test_frame_attention_keeps_the_whole_current_frame_and_hides_future_frames():
    from models.vit import _frame_attention, generate_mask_matrix

    rng = torch.Generator().manual_seed(42)
    q, k, v = torch.randn(3, 2, 4, 15, 8, generator=rng)
    mask = generate_mask_matrix(5, 3).bool()
    logits = (q @ k.transpose(-2, -1)) / 8 ** 0.5
    expected = logits.masked_fill(~mask, -torch.inf).softmax(-1) @ v
    torch.testing.assert_close(_frame_attention(q, k, v, 5), expected)
    assert not torch.allclose(_frame_attention(q, k, v, 1), expected)


def test_cached_novelty_retains_the_same_sampled_frames_across_growth():
    wm = nn.Linear(1, 1).eval().requires_grad_(False)
    wm.encoder = nn.Identity().eval()
    wm.train_encoder = False
    old, new = [_APTMemory(wm, None, 12, 42) for _ in range(2)]
    new.cache_frozen = True
    for memory in (old, new):
        memory._encode = lambda idx: idx.float()[:, None]
    for i in range(140):
        for memory in (old, new):
            memory.add({"visual": torch.tensor([i])})
        torch.testing.assert_close(new.latents, old.latents)
