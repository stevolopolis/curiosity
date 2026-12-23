"""Compare the anti-collapse sweep's arms (#45) with each other, from the success files alone.

- per arm and seed: run mean (steps 250-5000), early mean (1000-2500), late mean (3000-5000);
- per arm: Spearman of success against step over 1000-5000, seeds pooled (the trend after the
  first rise);
- per pair of arms: a paired Wilcoxon over the 150 goals of each goal's late-span success rate
  (3000-5000, seeds pooled). Arms share each seed's contact stream and the goals, so the pairing
  is exact;
- the 10k confirmation runs, if given: means per 2500-step span.

usage: python analysis/compare_anti_collapse_hanqi.py <group dir> [<10k group dir>]
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ARMS = ["base", "lr_div3", "lr_div10", "stream_replay", "ema", "stream_replay_ema"]


def succ(run):
    rows = (json.loads(p.read_text()) for p in (run / "success").glob("step*.json"))
    return {r["step"]: np.array(r["successes"], bool) for r in rows}


def span(runs, lo, hi):
    return np.mean([s[k] for s in runs for k in s if lo <= k <= hi], axis=0)


group = Path(sys.argv[1])
arms = {a: [succ(d) for d in sorted(group.glob(f"contact-{a}-square_seed*"))] for a in ARMS}
print("| arm | seed run means 250-5000 | seed late means 3000-5000 | early | late | "
      "Spearman 1000-5000 (p) |")
print("|---|---|---|---|---|---|")
for a, runs in arms.items():
    run_means = [np.mean([s[k].sum() for k in s if 250 <= k <= 5000]) for s in runs]
    late = [np.mean([s[k].sum() for k in s if 3000 <= k <= 5000]) for s in runs]
    pts = [(k, s[k].sum()) for s in runs for k in s if 1000 <= k <= 5000]
    rho, p = spearmanr(*zip(*pts))
    print(f"| {a} | {', '.join(f'{m:.1f}' for m in run_means)} | "
          f"{', '.join(f'{m:.1f}' for m in late)} | {span(runs, 1000, 2500).sum():.1f} | "
          f"{span(runs, 3000, 5000).sum():.1f} | {rho:+.2f} ({p:.2g}) |")

print("\nlate span 3000-5000, paired over goals (seeds pooled): a - b in goals, two-sided p")
for a, b in itertools.combinations(ARMS, 2):
    x, y = span(arms[a], 3000, 5000), span(arms[b], 3000, 5000)
    p = wilcoxon(x, y, zero_method="zsplit").pvalue
    print(f"{a:>18s} - {b:<18s} {x.sum() - y.sum():+6.1f}  p={p:.2g}")

if len(sys.argv) > 2:
    print("\n10k runs: mean goals per span")
    for d in sorted(Path(sys.argv[2]).glob("contact-*-square_seed*")):
        s = succ(d)
        if not s:
            print(d.name, "no scores yet")
            continue
        cells = [f"{lo}-{hi}: {np.mean([s[k].sum() for k in s if lo <= k <= hi]):.1f}"
                 for lo, hi in ((250, 2500), (2750, 5000), (5250, 7500), (7750, 10000))
                 if any(lo <= k <= hi for k in s)]
        print(d.name, f"last {max(s)} |", " | ".join(cells))
        print("   ", [int(s[k].sum()) for k in sorted(s)])
