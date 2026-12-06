# Per window of 100 loop steps: the share of env steps the agent touches each object (contacts not
# NaN, as readout's contact chart), the agent's position spread (std, px) and its mean distance to
# the nearest wall. For a run over loop steps lo-hi.
import sys, glob, numpy as np
sys.path.insert(0, "/scratch/hx2707/CVCourse/curiosity-exploration-videos")
from online.trajectory import load
run, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = []
for f in sorted(glob.glob(f"{run}/trajectory/*.npz")):
    a, b = [int(x) for x in f.split("steps")[-1][:-4].split("-")]
    if b < lo or a > hi: continue
    t = load(f); s = np.asarray(t["step"]); m = (s >= lo) & (s <= hi)
    c = np.asarray(t["contacts"])[m]  # as readout's contact chart: [:, :, 0, 1:-1, 0]
    touch = ~np.isnan(c[:, :, 0, 1:-1, 0])  # (n, 5, objects): the agent touching object k
    ag = np.asarray(t["states"])[m][:, 1:, :2]  # (n, 5, 2) agent
    rows.append((s[m], touch, ag))
s = np.concatenate([r[0] for r in rows]); touch = np.concatenate([r[1] for r in rows]); ag = np.concatenate([r[2] for r in rows])
for w0 in range(lo, hi + 1, 100):
    m = (s >= w0) & (s < w0 + 100)
    if not m.any(): continue
    tt = touch[m].mean((0, 1)); a = ag[m].reshape(-1, 2)
    wall = np.minimum(a, 512 - a).min(1)
    print(f"steps {w0}-{w0+99}: contact share per object {np.round(tt, 3).tolist()}; agent mean {np.round(a.mean(0)).tolist()} std {np.round(a.std(0)).tolist()} px; "
          f"mean distance to nearest wall {wall.mean():.0f} px, share within 30 px of a wall {(wall < 30).mean():.2f}")
