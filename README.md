# Random-goal regrade: 44 runs, play goals vs oracle-reached random goals

- `play_vs_random.png`, `scores.json`: per-arm means of checkpoints 5k-10k, out of 150 (`plot.py`).
- `per_run.txt`: per-seed random-goal means from the rescoring logs (`tab.py`, run in `jobs/random-goals/`).
- Goal sets: `conf/online/environment/{square,square_circle}.random.goals.json` on branch `codex/random-eval-goals-v2` (d740dc2). Scored with 70bd12d, `variant=random_goals_v1`, L40S.
