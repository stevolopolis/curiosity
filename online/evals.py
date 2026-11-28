"""The world model's own loss terms on the update buffer and on held-out segments, and the
held-out latents' collapse statistics."""

import numpy as np
import torch

from planning.adajepa import AdaJEPATrainer


@torch.no_grad()
def wm_losses(trainer, obs, act):
    """The world model's own loss terms, averaged over the segment's (num_hist + num_pred)-frame
    windows, less the frozen decoder's decoder_* terms; loss still adds decoder_loss_reconstructed.
    The dummy last action that finetune pads enters no term."""
    wm = trainer.wm
    obs, act = trainer._prepare_segment(obs, act)
    n = wm.num_hist + wm.num_pred
    starts = range(act.shape[1] - n + 1)
    obs = {k: torch.cat([v[:, t : t + n] for t in starts]) for k, v in obs.items()}
    act = torch.cat([act[:, t : t + n] for t in starts])
    losses = wm(obs, act)[-1]  # windows batched: equal sizes
    return {k: float(v) for k, v in losses.items() if not k.startswith("decoder_")}


def buffer_losses(trainer, obs_seqs, act_seqs):
    """wm_losses on the merged buffer; empty until the buffer holds one full window."""
    (obs,), (act,) = AdaJEPATrainer._merge_segments(obs_seqs, act_seqs)
    if act.shape[1] + 1 < trainer.wm.num_hist + trainer.wm.num_pred:
        return {}
    return wm_losses(trainer, obs, act)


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


def heldout_losses(trainer, probes, shape_groups):
    """Each loss term's mean over the held-out segments, and latent_stats of the visual latents
    of the segments' frames, per shape and per group of shapes (the mean of its shapes' values);
    and z_loss per segment, per shape. The latents come from the losses' own encode: the output
    of SmallResNetGeM's projection head, the one visual token per frame."""
    wm = trainer.wm
    n = wm.num_hist + wm.num_pred
    means, z_losses, latents = {}, {}, {}
    for shape, (obs_seqs, act_seqs) in probes.items():
        windows = []  # per segment, the latents of its windows' frames: (windows * n, dim)
        hook = wm.encoder.projection.register_forward_hook(lambda m, i, out: windows.append(out))
        try:
            rows = [wm_losses(trainer, o, a) for o, a in zip(obs_seqs, act_seqs)]
        finally:  # never leave the hook on: finetune and the policies encode too
            hook.remove()
        means[shape] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        z_losses[shape] = [r["z_loss"] for r in rows]
        latents[shape] = latent_stats(torch.cat([_frames(z, n) for z in windows]))
    for group, shapes in shape_groups.items():
        for d in (means, latents):
            d[group] = {k: float(np.mean([d[s][k] for s in shapes])) for k in d[shapes[0]]}
    return means, z_losses, latents


def _frames(z, n):
    """A segment's latents, one per frame of each stride-1 n-frame window -> one per frame."""
    z = z.reshape(-1, n, z.shape[-1])  # (windows, n, dim)
    return torch.cat([z[:, 0], z[-1, 1:]])  # each window's first frame, then the last's rest
