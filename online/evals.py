"""The world model's own loss terms on the update buffer and on held-out segments, and the
held-out latents' collapse statistics."""

import numpy as np
import torch

from online.updaters import wm_windows
from planning.adajepa import AdaJEPATrainer


@torch.no_grad()
def wm_losses(trainer, obs, act):
    """The world model's own loss terms, averaged over the segment's (num_hist + num_pred)-frame
    windows, less the frozen decoder's decoder_* terms; with wm.train_decoder on, loss still adds
    decoder_loss_reconstructed. The dummy last action that finetune pads enters no term."""
    obs, act = wm_windows(trainer, obs, act)
    batch = getattr(trainer, "microbatch", None) or len(act)
    losses = {}
    for start in range(0, len(act), batch):
        end = min(start + batch, len(act))
        terms = trainer.wm({k: v[start:end] for k, v in obs.items()}, act[start:end])[-1]
        for key, value in terms.items():
            if not key.startswith("decoder_"):
                losses[key] = losses.get(key, 0.0) + float(value) * (end - start) / len(act)
    return losses


def buffer_losses(trainer, obs_seqs, act_seqs):
    """wm_losses on the merged buffer with the decoder's forward skipped, as the update skips it:
    its loss lacks decoder_loss_reconstructed, the other terms are wm_losses'. Empty until the
    buffer holds one full window."""
    (obs,), (act,) = AdaJEPATrainer._merge_segments(obs_seqs, act_seqs)
    wm = trainer.wm
    if act.shape[1] + 1 < wm.num_hist + wm.num_pred:
        return {}
    train_decoder, wm.train_decoder = wm.train_decoder, False  # skip the frozen decoder
    losses = wm_losses(trainer, obs, act)
    wm.train_decoder = train_decoder  # the held-out terms keep the decoder's
    return losses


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


def heldout_losses(trainer, probes):
    """Each loss term's mean over the held-out segments, and latent_stats of the visual latents
    of the segments' frames, per stage; and z_loss per segment, per stage. The latents come from
    the losses' own encoder output, spatially averaged to one vector per frame for these
    diagnostics only. Prediction losses retain every spatial token."""
    wm = trainer.wm
    n = wm.num_hist + wm.num_pred
    means, z_losses, latents = {}, {}, {}
    for stage, (obs_seqs, act_seqs) in probes.items():
        windows, frames = [], []  # hooks may emit several microbatches per segment
        hook = wm.encoder.register_forward_hook(
            lambda m, i, out: windows.append(out.mean(dim=1).detach().cpu())
        )
        try:
            rows = []
            for obs, act in zip(obs_seqs, act_seqs):
                windows.clear()
                rows.append(wm_losses(trainer, obs, act))
                frames.append(_frames(torch.cat(windows), n))
        finally:  # never leave the hook on: finetune and the policies encode too
            hook.remove()
        means[stage] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        z_losses[stage] = [r["z_loss"] for r in rows]
        latents[stage] = latent_stats(torch.cat(frames))
    return means, z_losses, latents


def _frames(z, n):
    """A segment's latents, one per frame of each stride-1 n-frame window -> one per frame."""
    z = z.reshape(-1, n, z.shape[-1])  # (windows, n, dim)
    return torch.cat([z[:, 0], z[-1, 1:]])  # each window's first frame, then the last's rest
