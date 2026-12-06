"""Head calibration of the tuning runs: the error head's estimate vs the realized error (PR66 timing).

Reads trajectory/steps*.npz of each run (online.trajectory.load, run from the tuning sweep snapshot),
splits rows into contact play, explore CEM (planned) and explore random, and reports per 500-step file:
n, bias = mean(estimate - realized) in log units, Spearman rank correlation. Rows with a NaN on either
side (put-back windows) are dropped. Writes calibration.csv next to this script.
Usage: python calibration.py <run_dir> [<run_dir> ...]
"""
import csv, glob, os, re, sys
import numpy as np
from online.trajectory import load

P = "policy/prederror/"

def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

out = []
for run in sys.argv[1:]:
    files = sorted(glob.glob(f"{run}/trajectory/steps*.npz"), key=lambda f: int(re.search(r"steps(\d+)-", f).group(1)))
    for f in files:
        t = load(f)
        a, b = map(int, re.search(r"steps(\d+)-(\d+)", f).groups())
        est = np.asarray(t[P + "calibration/estimated_log_z_loss"], float)
        real = np.asarray(t[P + "calibration/realized_log_z_loss"], float)
        cp = np.asarray(t[P + "contact_play"]).astype(bool)
        pl = np.asarray(t["planned"]).astype(bool)
        ok = np.isfinite(est) & np.isfinite(real)
        for split, m in (("contact", cp), ("cem", ~cp & pl), ("random", ~cp & ~pl)):
            m = m & ok
            out.append(dict(run=os.path.basename(run), steps=f"{a}-{b}", split=split, n=int(m.sum()),
                            bias=float(np.mean(est[m] - real[m])) if m.any() else float("nan"),
                            spearman=spearman(est[m], real[m]),
                            est=float(np.mean(est[m])) if m.any() else float("nan"),
                            realized=float(np.mean(real[m])) if m.any() else float("nan")))

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.csv")
with open(path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("wrote", path, len(out), "rows")
# summary: first 2000 vs last 2000 steps, pooled
for run in dict.fromkeys(r["run"] for r in out):
    for split in ("contact", "cem", "random"):
        rows = [r for r in out if r["run"] == run and r["split"] == split and r["n"] > 0]
        if not rows:
            continue
        def pool(rs):
            n = sum(r["n"] for r in rs)
            return n, sum(r["bias"] * r["n"] for r in rs) / n if n else float("nan"), np.nanmean([r["spearman"] for r in rs])
        e = pool(rows[:4]); l = pool(rows[-4:])
        print(f"{run:45s} {split:8s} early n={e[0]:5d} bias={e[1]:+.3f} rho={e[2]:+.2f} | late n={l[0]:5d} bias={l[1]:+.3f} rho={l[2]:+.2f}")
