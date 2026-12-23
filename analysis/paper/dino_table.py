"""Table 1, Square-circle at 2,000 steps. Optionally check Figure 2's three-seed means."""

import argparse
import json
from pathlib import Path

from analysis.paper.oracle import _oracle, _run

POLICIES = {
    "prederror": "Prediction error",
    "disagree_ensemble_p2e_lr": "Disagreement",
    "novelty_urlb": "Novelty",
    "contact": "Contact",
    "random": "Random",
}


def _row(group, seed, *, dino=False):
    row = {}
    for policy, label in POLICIES.items():
        run = _run(group, policy, "square_circle", seed, dino=dino)
        row[label] = _oracle(run, "square_circle", 2000, dino=dino)
    return row


def _tabular(rows):
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             "Goals solved & " + " & ".join(POLICIES.values()) + r" \\", r"\midrule"]
    for model, row in rows.items():
        counts = [str(row[label]["solved"]) for label in POLICIES.values()]
        lines.append(" & ".join([model, *counts]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jepa", type=Path, help="group with JEPA seed 0")
    parser.add_argument("dino", type=Path, help="group with DINO-WM seed 0")
    parser.add_argument("--other-seeds", type=Path, help="group with JEPA seeds 1 and 2")
    parser.add_argument("--out", type=Path, default=Path("results/paper-figures"))
    args = parser.parse_args()
    rows = {"JEPA": _row(args.jepa, 0), "DINO-WM": _row(args.dino, 0, dino=True)}
    data = {"seed": 0, "step": 2000, "table": rows}
    if args.other_seeds:
        seeds = [rows["JEPA"], *(_row(args.other_seeds, seed) for seed in (1, 2))]
        data["figure2_jepa_percent"] = {
            label: 100 * sum(row[label]["solved"] for row in seeds) / 450
            for label in POLICIES.values()
        }
    args.out.mkdir(parents=True, exist_ok=True)
    tex = _tabular(rows)
    (args.out / "dino-table.tex").write_text(tex)
    (args.out / "dino-table.json").write_text(json.dumps(data, indent=2) + "\n")
    print(tex, end="")


if __name__ == "__main__":
    _main()
