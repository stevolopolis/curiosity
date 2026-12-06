# Negative control for the sidecar's goal_latent_dist check: compare ours[s] with theirs[s + k]
# (k env steps; 5 = one model step) under the rule |gap| <= REL * |theirs| + ABS.
import sys, numpy as np
sys.path.insert(0, "/scratch/hx2707/CVCourse/curiosity-exploration-videos")
from analysis import eval_latents as E
A = "/scratch/hx2707/CVCourse/runs/prederror-contact-head-tuning-analysis/latents"
B = "/scratch/hx2707/CVCourse/runs/prederror-contact-head-tuning"
runs = ["prederror_contact_headboth-square", "prederror_contact_headcontact-square",
        "prederror_contact_headboth-square_circle", "prederror_contact_headcontact-square_circle",
        "prederror_tuningbranch-square", "prederror_tuningbranch-square_circle"]
tot = {}
for run in runs:
    lat = np.load(f"{A}/{run}_seed0_step10000.npz")
    table = E.load(f"{B}/{run}_seed0/success/recorded/step10000.npz")
    alpha = float(lat["alpha"])
    for g in lat["goals"]:
        m = lat["episode"] == g
        ours = lat["visual_mse"][m] + alpha * lat["proprio_mse"][m]
        rows = E.goal_rows(table, int(g)); d = table["goal_latent_dist"]
        theirs = np.concatenate([d[rows[0]]] + [d[r][1:] for r in rows[1:]]).astype(np.float64)
        for k in (0, 1, -1, 5, -5):
            a, b = (ours[:len(ours) - k], theirs[k:]) if k >= 0 else (ours[-k:], theirs[:k])
            gap = np.abs(a - b); ok = gap <= E.REL * np.abs(b) + E.ABS
            t = tot.setdefault(k, dict(steps=0, passing=0, goals=0, goals_pass=0, min_gap=np.inf, max_gap=0.0))
            t["steps"] += len(ok); t["passing"] += int(ok.sum()); t["goals"] += 1
            t["goals_pass"] += int(ok.all()); t["min_gap"] = min(t["min_gap"], gap.min())
            t["max_gap"] = max(t["max_gap"], gap.max())
            if k and ok.all():
                print(f"  {run} goal {g} shift {k}: every step passes ({len(ok)} steps)")
for k, t in tot.items():
    print(f"shift {k:+d} env steps: {t['passing']}/{t['steps']} steps pass "
          f"({100*t['passing']/t['steps']:.1f}%), whole goals passing {t['goals_pass']}/{t['goals']}, "
          f"gap min {t['min_gap']:.2e} max {t['max_gap']:.2e}")
