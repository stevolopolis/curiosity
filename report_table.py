"""The final report's six issue-12 rows per run, from analysis/readout.py's curves() (unchanged).

Per run: MPC success at step 10000 (/150) and at step 0; held-out z_visual_loss at step 10000; agent movement
per env step, mean and std (px), and contact ratio with object 1 and object 2, each averaged over the last
20 windows of 100 loop steps (loop steps 8001-10000) and over all 100 windows. Prints a TSV.
Usage (cwd = a sweep snapshot holding analysis/readout.py): python report_table.py <label>=<run_dir> ...
"""
import sys
sys.path.insert(0, ".")
import numpy as np
from analysis import readout as r

cols = ["run", "success0", "success10000", "heldout10000", "move_mean_last2k", "move_std_last2k",
        "contact1_last2k", "contact2_last2k", "move_mean_all", "move_std_all", "contact1_all", "contact2_all"]
print("\t".join(cols))
for arg in sys.argv[1:]:
    label, run = arg.split("=", 1)
    points, _ = r.curves(run)
    def series(m):
        xs, ys = [], []
        for _, (x, y) in sorted(points[m].items()):
            xs += x; ys += y
        return np.array(xs), np.array(ys, float)
    sx, sy = series("success"); hx, hy = series("heldout")
    row = [label, int(sy[sx == 0][0]), int(sy[sx == 10000][0]), float(hy[hx == 10000][0])]
    for part in ("last", "all"):
        for m in ("movement_mean", "movement_std", "contact1", "contact2"):
            x, y = series(m)
            if not len(y):
                row.append(float("nan")); continue
            row.append(float(y[x > 8000].mean() if part == "last" else y.mean()))
    print("\t".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in row), flush=True)
