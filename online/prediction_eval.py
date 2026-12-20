"""The world model's own loss terms on held-out segments, per row of each segment, and the
held-out latents' collapse statistics."""

import numpy as np
import torch

from online.updaters import wm_windows


@torch.no_grad()
def wm_losses(trainer, obs, act):
    """The world model's own loss terms, averaged over the segment's (num_hist + num_pred)-frame
    windows, less the frozen decoder's decoder_* terms; with wm.train_decoder on, loss still adds
    decoder_loss_reconstructed. The dummy last action that finetune pads enters no term."""
    return _terms(trainer.wm, *wm_windows(trainer, obs, act))  # windows batched: equal sizes


def _terms(wm, obs, act):
    """wm's loss terms on the batched windows obs, act, less the decoder_* terms."""
    losses = wm(obs, act)[-1]
    return {k: float(v) for k, v in losses.items() if not k.startswith("decoder_")}


def latent_stats(z):
    """Collapse statistics of latents z (frames, dim), in float64. latent_std: the per-dimension
    std across frames, averaged over dims; 0 when every frame maps to one vector. latent_erank:
    the effective rank of the centred z, exp of the entropy of its normalized singular values
    (Roy & Vetterli 2007); from 1 (collapse) to dim, lowered by a dimensional collapse too."""
    z = z.double().cpu()
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum().clamp_min(torch.finfo(s.dtype).tiny)  # a zero matrix: p = 0, erank 1
    erank = torch.special.entr(p).sum().exp()  # entr(0) = 0
    return {"latent_std": float(z.std(0).mean()), "latent_erank": float(erank)}


@torch.no_grad()
def heldout_losses(trainer, probes):
    """The held-out rows (online/trajectory.py's), by stage, segment, then model step: the
    step's states and actions, and wm_losses' terms on the (num_hist + num_pred)-frame window
    that ends at the row's end frame, each window on its own; NaN for the segment's first rows,
    which end before a window fits. And per stage, latent_stats of the visual latents of its
    segments' frames, from the losses' own encode: the projection head's output for SmallResNetGeM,
    or the mean over patches for DINO-WM."""
    wm = trainer.wm
    n = wm.num_hist + wm.num_pred
    rows, latents = [], {}
    for stage, (obs_seqs, act_seqs, states, actions) in probes.items():
        s = int(stage[len("stage"):])
        frames, segments = [], []  # per window, the latents of its frames; per segment, theirs
        # Average spatial tokens only for the collapse diagnostics, never the losses.
        if hasattr(wm.encoder, "projection"):
            hook = wm.encoder.projection.register_forward_hook(lambda m, i, out: frames.append(out))
        else:
            hook = wm.encoder.register_forward_hook(
                lambda m, i, out: frames.append(out.mean(dim=1))
            )
        try:
            for i, (o, a) in enumerate(zip(obs_seqs, act_seqs)):
                obs, act = wm_windows(trainer, o, a)
                windows = [_terms(wm, {k: v[w : w + 1] for k, v in obs.items()}, act[w : w + 1])
                           for w in range(len(act))]
                segments.append(_frames(torch.cat(frames), n))
                frames.clear()
                for j in range(len(actions[i])):  # the row ending at frame j + 1
                    w = j + 2 - n  # its window's first frame
                    terms = windows[w] if w >= 0 else dict.fromkeys(windows[0], np.nan)
                    rows.append({"episode": i, "step": j, "stage": s, "states": states[i][j],
                                 "actions": actions[i][j], **terms})
        finally:  # never leave the hook on: finetune and the policies encode too
            hook.remove()
        latents[s] = latent_stats(torch.cat(segments))
    return rows, latents


def _frames(z, n):
    """A segment's latents, one per frame of each stride-1 n-frame window -> one per frame."""
    z = z.reshape(-1, n, z.shape[-1])  # (windows, n, dim)
    return torch.cat([z[:, 0], z[-1, 1:]])  # each window's first frame, then the last's rest
