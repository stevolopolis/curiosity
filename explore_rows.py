"""Explore-row (not contact play) contact ratio per object, and realized visual vs proprio log error
in CEM rows vs contact rows, per tuning run; first 2000 vs last 2000 loop steps.
Contact: contacts[:, :, 0, 1:-1, 0] not NaN, per env step (as analysis/readout.py rows 5-6).
Usage (cwd = tuning sweep snapshot, PYTHONPATH=.): python explore_rows.py <run_dir> ...
"""
import glob, os, re, sys
import numpy as np
from online.trajectory import load

P = "policy/prederror/calibration/"
for run in sys.argv[1:]:
    files = sorted(glob.glob(f"{run}/trajectory/steps*.npz"), key=lambda f: int(re.search(r"steps(\d+)-", f).group(1)))
    for part, fs in (("early", files[:4]), ("late", files[-4:])):
        touch, vis, pro = {"explore": [], "contact": []}, {"cem": [], "contact": []}, {"cem": [], "contact": []}
        for f in fs:
            t = load(f)
            cp = np.asarray(t["policy/prederror/contact_play"]).astype(bool)
            pl = np.asarray(t["planned"]).astype(bool)
            c = ~np.isnan(np.asarray(t["contacts"])[:, :, 0, 1:-1, 0])  # rows, env steps, objects
            touch["explore"].append(c[~cp].reshape(-1, c.shape[-1])); touch["contact"].append(c[cp].reshape(-1, c.shape[-1]))
            v = np.asarray(t[P + "realized_log_z_visual_loss"], float); p = np.asarray(t[P + "realized_log_z_proprio_loss"], float)
            for k, m in (("cem", ~cp & pl), ("contact", cp)):
                vis[k].append(v[m]); pro[k].append(p[m])
        te = np.concatenate(touch["explore"]).mean(0)
        tc = np.concatenate(touch["contact"]).mean(0) if sum(len(x) for x in touch["contact"]) else np.full_like(te, np.nan)
        out = [f"{os.path.basename(run):45s} {part:5s} explore-row contact {np.round(te, 2).tolist()} | contact-play {np.round(tc, 2).tolist()}"]
        for k in ("cem", "contact"):
            vv, pp = np.concatenate(vis[k]), np.concatenate(pro[k])
            if len(vv):
                out.append(f"{k} log err visual {np.nanmean(vv):+.2f} proprio {np.nanmean(pp):+.2f}")
        print(" | ".join(out))
