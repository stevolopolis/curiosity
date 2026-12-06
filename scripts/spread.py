# Spread of the kept candidates' end points per iteration, in the window 9901-10000 (rows of
# steps9501-10000): DNS parents (cem_elite: new parents) vs a standard run's elites. Per call and
# iteration: mean pairwise distance (px) between kept candidates' last finite model-step ends, and
# the same over all valid candidates; reported as medians over the window's calls.
import sys, numpy as np
sys.path.insert(0, "/scratch/hx2707/CVCourse/curiosity-exploration-videos")
from online.trajectory import load
def ends(pos):  # (samples, T, 2) -> last finite end (samples, 2)
    p = pos.astype(np.float32); fin = np.isfinite(p).all(-1)
    last = fin.sum(-1) - 1
    return p[np.arange(len(p)), np.maximum(last, 0)], last >= 0
def mpd(x):
    if len(x) < 2: return np.nan
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1)); n = len(x)
    return d.sum() / (n * (n - 1))
for run in sys.argv[1:]:
    t = load(f"{run}/trajectory/steps9501-10000.npz")
    step = np.asarray(t["step"])[np.asarray(t["planned"]).astype(bool)]
    sel = np.flatnonzero(step >= 9901)
    pos, score = t["cem_pos"], np.asarray(t["cem_score"])
    if "cem_elite" in t:
        elite = np.asarray(t["cem_elite"]).astype(bool)
    else:  # a pre-v2 record: the top 30 by score, as the standard CEM keeps
        top = np.argsort(-score, axis=-1, kind="stable")[..., :30]
        elite = np.zeros(score.shape, bool); np.put_along_axis(elite, top, True, -1)
    dns = np.asarray(t["cem_dns"]) if "cem_dns" in t else None
    keep_d, all_d, nkeep, inf_share = [], [], [], []
    for k in sel:
        for it in range(score.shape[1]):
            e, ok = ends(np.asarray(pos[k, it]))
            valid = ok & np.isfinite(score[k, it])
            if dns is not None: valid &= dns[k, it] != -np.inf
            kk = elite[k, it] & valid
            keep_d.append(mpd(e[kk])); all_d.append(mpd(e[valid])); nkeep.append(kk.sum())
            if dns is not None: inf_share.append(np.isposinf(dns[k, it][kk]).mean() if kk.any() else np.nan)
    keep_d, all_d = np.array(keep_d), np.array(all_d)
    first = np.array(keep_d).reshape(len(sel), -1)
    print(f"{run.split('/')[-1]}: calls {len(sel)}; kept per iteration median {np.median(nkeep):.0f} (min {min(nkeep)}, max {max(nkeep)}); "
          f"kept mean pairwise end distance median {np.nanmedian(keep_d):.1f} px vs all valid {np.nanmedian(all_d):.1f} px "
          f"(ratio {np.nanmedian(keep_d / all_d):.2f}); by iteration (median over calls): {np.round(np.nanmedian(first, 0), 1).tolist()}"
          + (f"; kept with cem_dns +inf share {np.nanmean(inf_share):.2f}" if dns is not None else ""))
