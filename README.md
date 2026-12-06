# fig/2026-12-06-cem-arms-videos

Exploration clips and final-evaluation GIFs for the six CEM planner-arm runs (prederror, seed 0,
10,000 loop steps): a 4x horizon, a shrinking horizon, and DNS search, each on square and
square_circle. Rendered by PR #78's `analysis/readout.py` and `analysis/eval_latents.py` on
cpu_short, read-only on the run dirs. Same layout and definitions as fig/2026-12-05-standard-videos-2.

## Source

- Runs: `/scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search/<run>_seed0`.
- fixed4x and shrinking: tag `sweep/2026-12-05-fresh-explorers-cem-arms` = 206239b (#77 at
  a9f1668). Training jobs: fixed4x-square 25778747, fixed4x-square_circle 25778748,
  shrinking-square 25778749, shrinking-square_circle 25778775.
- DNS: tag `sweep/2026-12-06-fresh-explorers-cem-dns` = fa9cb48 (#77 at 69f3f7c). Training jobs:
  dns-square 25796020, dns-square_circle 25796053.
- Renderer: fixed4x-square at 978a2a3 (cpu_short 25810785), fixed4x-square_circle at 978a2a3
  (25816413), shrinking-square and shrinking-square_circle at 5cc988b (25816681, 25816682),
  dns-square at 5cc988b (25816807), dns-square_circle at 5cc988b (25817656). The changes after
  978a2a3 touch only calls of mixed horizons, which the fixed4x runs do not have.
- Scripts: `scripts/tuning_run.sh <run> <job>` with BASE, TAG and OUT set (early and middle
  clips, then `scripts/final_eval.sh`: late clips, sidecar, eval GIF). Checks: `scripts/v2_check.py`,
  `scripts/spread.py`, `scripts/window_stats.py`, `scripts/goal_table.py`.
- Playback: 5 frames/s, 1 env step a frame = 0.5x real time.

## Clips (`clips/`)

Windows: loop steps 101-200, 4901-5000, 9901-10000. `<run>_seed0_cem_steps<a>-<b>.gif` (every
call's candidates, plan, executed path, contact ratio; 500 frames, 100 s) and
`<run>_seed0_iter_steps<a>-<b>.gif` (3 calls, each iteration held 1 s; 180 frames, 36 s).
- fixed4x: 20 model steps (100 env steps) every iteration.
- shrinking: 20, 15, 10, 5, then 5 model steps. The prederror score sums over the horizon, so
  candidates rank only against their own horizon's, and the score chart dashes each change.
- DNS (k 3): rings mark new parents (`cem_elite`); carried parents are not recorded. Sample 0
  is the elites' mean.

## Checks

- Schema v2 on all 6 runs (windows 1-500, 4501-5000, 9501-10000): every score finite; the plan's
  first model step against the executed path within 3.05e-5 px. fixed4x and shrinking: 30 elites
  per iteration. shrinking: `cem_horizon` [20,15,10,5,5,5,5,5,5,5], `cem_pos` finite exactly up
  to each iteration's horizon. DNS: 2-30 new parents per iteration.
- Eval replay parity 0 px on all 60 goals. These evals hold no `goal_latent_dist`, so the
  sidecar has no objective cross-check.

## DNS parents, late (loop steps 9901-10000, 100 calls; `scripts/spread.py`)

Mean pairwise distance between kept candidates' end points, median over calls, iterations 1 -> 10:

| run | kept | 1 | 10 | vs all valid |
|---|---|---|---|---|
| prederror_dns-square | new parents, median 14 | 57 px | 82 px | 1.14x |
| prederror-square (standard) | top 30 | 46 px | 15 px | 0.81x |
| prederror_dns-square_circle | new parents, median 16 | 60 px | 81 px | 1.13x |
| prederror-square_circle (standard) | top 30 | 34 px | 12 px | 0.69x |

DNS keeps its parents spread and widens them over the call; standard CEM narrows. The spread is
local (about 80 px of the 512 px arena).

## dns-square_circle's dip at step 5000 (`scripts/window_stats.py`)

Its eval fell to 5/150 at step 5000 and later recovered. In the 300 loop steps before that
checkpoint, the agent did not play with the square: loop steps 4601-4800 sat against the
bottom-left walls (28-42% of env steps within 30 px of a wall) with almost no contact; 4801-4900
touched both objects about 22%; 4901-5000 touched the circle 76% and the square 0.4%, with
the square stuck against the left wall (middle clip). Contact with the square stays near 1% through
loop step 5200. This matches the dip in time; it does not show the cause.

## Final evaluation (`eval/`, `latents/`)

| run | success /150 | shown goals: S/F, env steps, final visual MSE |
|---|---|---|
| prederror_fixed4x-square | 34 | 3 F100 .038, 4 F100 1.006, 5 S15 .007, 27 S90 .019, 47 S30 .009, 100 F100 .032, 104 F100 .054, 113 F100 .415, 134 F100 .040, 145 S45 .014 |
| prederror_shrinking-square | 22 | 3 F100 .171, 4 F100 .077, 5 F100 .029, 27 S70 .014, 47 F100 .054, 100 F100 .039, 104 F100 .098, 113 F100 .224, 134 F100 .054, 145 F100 .044 |
| prederror_dns-square | 52 | 3 S35 .032, 4 F100 .029, 5 S50 .041, 27 F100 .025, 47 F100 .044, 100 F100 .025, 104 S35 .015, 113 S35 .022, 134 F100 .046, 145 S35 .024 |
| prederror_fixed4x-square_circle | 17 | 3 F100 .052, 4 F100 .051, 5 F100 .372, 27 F100 .112, 47 S55 .021, 100 F100 .068, 104 F100 .206, 113 F100 .139, 134 F100 .027, 145 F100 .033 |
| prederror_shrinking-square_circle | 15 | 3 F100 .072, 4 F100 .029, 5 F100 .387, 27 F100 .347, 47 F100 .019, 100 S55 .015, 104 F100 .151, 113 F100 .357, 134 F100 .229, 145 F100 .048 |
| prederror_dns-square_circle | 22 | 3 F100 .115, 4 F100 .029, 5 F100 .442, 27 F100 .092, 47 S95 .008, 100 F100 .211, 104 F100 .362, 113 F100 .219, 134 F100 .060, 145 F100 .042 |

Seed 0 only. S/F: reached the goal or not; env steps: until reached, or the 100-step limit.
