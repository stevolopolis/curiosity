# Per run: success count at step 10000, and per shown goal S/F, env steps, final visual MSE.
import sys, numpy as np
sys.path.insert(0, "/scratch/hx2707/CVCourse/curiosity-exploration-videos")
from analysis import eval_latents as E
A = "/scratch/hx2707/CVCourse/runs/prederror-contact-head-tuning-analysis/latents"
B = "/scratch/hx2707/CVCourse/runs/prederror-contact-head-tuning"
first = True
for run in sys.argv[1:]:
    t = E.load(f"{B}/{run}_seed0/success/recorded/step10000.npz")
    if first:
        print(sorted(t.keys())); first = False
    lat = np.load(f"{A}/{run}_seed0_step10000.npz")
    key = "reached" if "reached" in t else "success"
    eps = np.unique(t["episode"])
    n_s = sum(bool(np.asarray(t[key])[t["episode"] == e].any()) for e in eps)
    cells = []
    for g in lat["goals"]:
        rows = E.goal_rows(t, int(g)); s = bool(np.asarray(t[key])[rows].any())
        m = lat["episode"] == g
        cells.append(f"{g} {'S' if s else 'F'}{m.sum() - 1} {lat['visual_mse'][m][-1]:.3f}".replace(" 0.", " ."))
    print(f"| {run} | {n_s} | {', '.join(cells)} |  (key {key}, {len(eps)} episodes)")
