# fig/pr80-tuning-results

PR #80's readout: head-only-during-contact tuning, seed 0, 10000 loop steps. Owner: Hanqi.

- `tuning-step10000.png`: the six-row suite figure. Drawn by `tuning_figure.py`, which runs `analysis/readout.py figure`
  from the sweep snapshot `sweep/2026-12-05-prederror-contact-head` (a84b5c5) unchanged, after appending the two
  alternating arms to readout's colour list (headboth #eda100, headcontact #e87ba4). contact and prederror are PR #74's
  standard runs (tag `sweep/2026-12-05-fresh-explorers-standard`, 54993db); prederror_newcode (dashed) is arm (c).
- `calibration.py` -> `calibration.csv`: per 500-step trajectory file and split (contact play, explore CEM, explore random),
  n, bias = mean(estimated - realized log error), Spearman rank correlation, mean estimate, mean realized. Rows with a
  NaN on either side (windows crossing a put-back) are dropped. Random rows are the warm-up only (first ~25-32 rows).
- `explore_rows.py` -> `explore_rows.txt`: contact ratio per object in explore rows vs contact-play rows, and realized
  visual and proprio log error in CEM rows vs contact rows; first 2000 vs last 2000 loop steps.

Runs (L40S, torch_pr_1316_courant), `/scratch/hx2707/CVCourse/runs/prederror-contact-head-tuning/<run>`:
| run | job | step 0 | step 10000 |
|---|---|---|---|
| prederror_contact_headboth-square_seed0 | 25770142 | 32 | 85 |
| prederror_contact_headcontact-square_seed0 | 25770152 | 32 | 89 |
| prederror_tuningbranch-square_seed0 | 25770154 | 32 | 37 |
| prederror_contact_headboth-square_circle_seed0 | 25770143 | 24 | 29 |
| prederror_contact_headcontact-square_circle_seed0 | 25770153 | 24 | 38 |
| prederror_tuningbranch-square_circle_seed0 | 25770155 | 24 | 15 |

Eval: online_eval.py defaults (frozen MPCPlanner, seed 100, replay_env false, skip_done true), the 150 stage-0 goals;
recorded step-10000 eval MATCHes the default one on every run. Videos: tag fig/2026-12-06-tuning-videos.
Analysis ran on cpu_short (torch_pr_1314_general) with /scratch/hx2707/envs/curiosity-cpu.
