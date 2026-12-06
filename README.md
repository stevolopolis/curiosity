# fig/pr74-standard-runs

`standard-step10000.png`: the #12-style six-row suite figure of PR #74's four standard runs, drawn by
`analysis/readout.py figure` at sweep tag `sweep/2026-12-05-fresh-explorers-standard` (54993db), on
finished runs (all 21 checkpoints, 0 to 10000 every 500). Owner: Hanqi. Seed 0 only.

Runs (L40S, `torch_pr_1316_courant`), each `/scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search/<run>`:
| run | job | step-0 success | step-10000 success |
|---|---|---|---|
| contact-square_seed0 | 25763613 | 32/150 | 84/150 |
| prederror-square_seed0 | 25763611 | 32/150 | 30/150 |
| contact-square_circle_seed0 | 25763614 | 24/150 | 38/150 |
| prederror-square_circle_seed0 | 25763612 | 24/150 | 20/150 |

Eval: online_eval.py defaults (frozen MPCPlanner, adajepa_plan_cem_pushobj.yaml, seed 100, replay_env false,
skip_done true), the 150 stage-0 eval goals. Held-out: `<env>.oracle.heldout.json` (200 segments). No oracle
ceiling drawn: no fresh oracle eval was run. Videos: tag fig/2026-12-05-standard-videos-2.
