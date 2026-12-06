# First real schema-v2 check on a planner-arm run: fields, shapes, horizons, elites, finite scores
# in the three windows.
import sys, glob, numpy as np
sys.path.insert(0, "/scratch/hx2707/CVCourse/curiosity-exploration-videos")
from online.trajectory import load
run = sys.argv[1]
files = sorted(glob.glob(f"{run}/trajectory/*.npz"))
print(len(files), "trajectory files; first", files[0].split("/")[-1], "last", files[-1].split("/")[-1])
for w in ("steps1-500", "steps4501-5000", "steps9501-10000"):
    f = f"{run}/trajectory/{w}.npz"
    t = load(f)
    if False:
        for k in sorted(t):
            v = np.asarray(t[k]); print(f"  {k}: {v.shape} {v.dtype}")
    print(w)
    for k in ("cem_horizon", "cem_elite", "cem_dns", "cem_carried", "cem_pos", "cem_score", "planned"):
        if k not in t:
            print(f"  {k}: absent"); continue
    planned = np.asarray(t["planned"]).astype(bool) if "planned" in t else None
    if planned is not None:
        print(f"  planned rows: {planned.sum()} / {len(planned)}")
        rows = slice(None)  # cem_* arrays hold the planned rows only
    if "cem_horizon" in t:
        h = np.asarray(t["cem_horizon"])[rows]; print(f"  cem_horizon shape {h.shape}, rows unique {np.unique(h, axis=0).tolist()}")
        if "cem_pos" in t:
            p = np.asarray(t["cem_pos"], np.float32)
            fin = np.isfinite(p).all(-1)  # (n, iters, samples, steps)
            ok = all((fin[:, i, :, :hi].all() and not fin[:, i, :, hi:].any()) for i, hi in enumerate(h[0]))
            print(f"  cem_pos finite exactly up to each iteration's horizon: {ok}")
    if "cem_elite" in t:
        e = np.asarray(t["cem_elite"])[rows]; print(f"  cem_elite shape {e.shape}; per-iteration count unique {np.unique(e.sum(-1))}")
    if "cem_score" in t:
        s = np.asarray(t["cem_score"])[rows]; print(f"  cem_score finite share {np.isfinite(s).mean():.4f}")
    if "cem_pos" in t:
        p = np.asarray(t["cem_pos"])[rows]; print(f"  cem_pos {p.shape}, finite share {np.isfinite(p).mean():.4f}")
    if "cem_plan_path" in t:
        # the plan's first model step against the executed path: the planned rows' states
        st = np.asarray(t["states"])[planned]  # (n, 6, 7): 5 env steps + start
        pp = np.asarray(t["cem_plan_path"])  # (n, 100, 2): env steps of the plan
        d = np.abs(pp[:, :5] - st[:, 1:6, :2]).max()
        print(f"  plan's first 5 env steps vs executed agent: max |diff| {d:.2e} px")
