# fig/pr74-cem-arms

PR #74's CEM-search readout, seed 0, 10000 loop steps. Owner: Hanqi.

`cem-arms-step10000.png`: the six-row suite figure, drawn by `cem_figure.py`, which runs `analysis/readout.py figure`
from the sweep snapshot `sweep/2026-12-05-fresh-explorers-standard` (54993db) unchanged, after appending the three
planner arms to readout's colour list (fixed4x #1baf7a, shrinking #6250d6, dns #e87ba4). Analysis on cpu_short.

Runs (L40S, torch_pr_1316_courant), `/scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search/<run>`:
| run | code (tag, commit) | job | step 0 | step 10000 | job wall time |
|---|---|---|---|---|---|
| contact-square_seed0 | sweep/2026-12-05-fresh-explorers-standard, 54993db | 25763613 | 32 | 84 | 1 h 21 min |
| prederror-square_seed0 | same | 25763611 | 32 | 30 | 3 h 08 min |
| prederror_fixed4x-square_seed0 | sweep/2026-12-05-fresh-explorers-cem-arms, 206239b | 25778747 | 32 | 34 | 3 h 49 min |
| prederror_shrinking-square_seed0 | same | 25778749 | 32 | 22 | 3 h 12 min |
| prederror_dns-square_seed0 | sweep/2026-12-06-fresh-explorers-cem-dns, fa9cb48 | 25796020 | 32 | 52 | 2 h 47 min |
| contact-square_circle_seed0 | standard | 25763614 | 24 | 38 | 1 h 34 min |
| prederror-square_circle_seed0 | standard | 25763612 | 24 | 20 | 3 h 11 min |
| prederror_fixed4x-square_circle_seed0 | cem-arms | 25778748 | 24 | 17 | 3 h 56 min |
| prederror_shrinking-square_circle_seed0 | cem-arms | 25778775 | 24 | 15 | 3 h 19 min |
| prederror_dns-square_circle_seed0 | cem-dns | 25796053 | 24 | 22 | 3 h 17 min |

Wall time covers training plus the step=watch evals of all 21 checkpoints and one recorded eval.
Eval: online_eval.py defaults (frozen MPCPlanner, seed 100, replay_env false, skip_done true), 150 stage-0 goals;
every run's recorded step-10000 eval MATCHes its default one; step 0 is bit-equal across runs of one environment.
