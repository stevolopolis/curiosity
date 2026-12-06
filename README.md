# fig/2026-12-06-tuning-videos

Exploration clips and final-evaluation GIFs for the six prediction-error tuning runs (seed 0,
10,000 loop steps). Rendered by PR #78's `analysis/readout.py` and `analysis/eval_latents.py` on
cpu_short, read-only on the run dirs. Same layout and definitions as fig/2026-12-05-standard-videos-2.

## Source

- Code for the runs: tag `sweep/2026-12-05-prederror-contact-head` = a84b5c5 (code b18aece, #76).
- Runs (`/scratch/hx2707/CVCourse/runs/prederror-contact-head-tuning/<run>_seed0`) and their
  training jobs: prederror_contact_headboth-square 25770142, prederror_contact_headboth-square_circle
  25770143, prederror_contact_headcontact-square 25770152, prederror_contact_headcontact-square_circle
  25770153, prederror_tuningbranch-square 25770154, prederror_tuningbranch-square_circle 25770155.
- Renderer: runs 1-5 at 619fc23 (cpu_short 25804881, 25804882, 25804886, 25804890, 25805172);
  prederror_tuningbranch-square_circle at 6775852 (25807370). Between them only a docstring changed.
- Scripts: `scripts/tuning_run.sh <run> <job>` (early and middle clips, then
  `scripts/final_eval.sh`: late clips, sidecar, eval GIF). `debug/`: the checks below.
- Playback: 5 frames/s, 1 env step a frame = 0.5x real time.

## Clips (`clips/`)

Windows: loop steps 101-200, 4901-5000, 9901-10000, the same in every run.
- `<run>_seed0_cem_steps<a>-<b>.gif`: every CEM call's candidate paths coloured by score
  percentile, the plan, the executed path, and the contact ratio. 500 frames, 100 s.
  prederror_contact_* rows in a contact phase have no exploration CEM: they show the executed
  path and read "contact play, no exploration CEM".
- `<run>_seed0_iter_steps<a>-<b>.gif`: the iteration view of 3 CEM calls in the window, each
  iteration held 1 s with its elites ringed and sample 0 (the mean) crossed, then pooled with
  the plan, then the executed step. 180 frames, 36 s.

## Final evaluation (`eval/`, `latents/`)

`<run>_seed0_eval_step10000.gif`: the recorded step-10000 eval, goal ids
3,4,5,27,47,100,104,113,134,145, 101 states per goal slot, 1010 frames, 202 s, with four plots
under one cursor: visual latent MSE to goal, proprio latent MSE to goal, distance to goal (px),
angle error (degrees). Latent MSE: current observation against goal observation, both encoded by
the eval's checkpoint, meaned over latent dims, raw (confirmed by Hanqi, 2026-12-05).

Checks (`latents/<run>_seed0_step10000.npz` keeps them per goal):
- Replaying the eval's actions gives its recorded states exactly (0 px) on all 60 goals.
- These evals record the planner's `goal_latent_dist`. visual + alpha x proprio matches it at
  every env step within 1e-3 relative + 5e-4 absolute; the largest absolute gap is 2.93e-4
  (the eval encodes on the GPU, the sidecar on the CPU).
- Negative control (`debug/shift_control.py`): the sidecar shifted by 1 env step or 1 model
  step, each way, passes on about 1.2% of steps and on no whole goal (0/60 for every shift).

| run | success /150 | shown goals: S/F, env steps, final visual MSE |
|---|---|---|
| prederror_contact_headboth-square | 85 | 3 S40 .015, 4 F100 .083, 5 S15 .012, 27 S30 .031, 47 S30 .010, 100 F100 .025, 104 S35 .003, 113 F100 .035, 134 S30 .016, 145 S25 .020 |
| prederror_contact_headcontact-square | 89 | 3 S35 .027, 4 F100 .091, 5 S10 .028, 27 S30 .004, 47 F100 .034, 100 F100 .026, 104 S25 .020, 113 F100 .021, 134 S30 .007, 145 S35 .001 |
| prederror_tuningbranch-square | 37 | 3 S45 .028, 4 F100 .058, 5 S50 .013, 27 S30 .010, 47 F100 .062, 100 F100 .071, 104 S30 .020, 113 F100 .029, 134 F100 .041, 145 F100 .037 |
| prederror_contact_headboth-square_circle | 29 | 3 S85 .017, 4 S30 .011, 5 F100 .427, 27 F100 .053, 47 F100 .018, 100 F100 .067, 104 F100 .168, 113 F100 .209, 134 S25 .004, 145 F100 .048 |
| prederror_contact_headcontact-square_circle | 38 | 3 F100 .104, 4 F100 .034, 5 F100 .025, 27 S45 .016, 47 S10 .010, 100 S100 .026, 104 F100 .201, 113 F100 .254, 134 S25 .003, 145 F100 .046 |
| prederror_tuningbranch-square_circle | 15 | 3 F100 .034, 4 F100 .085, 5 F100 .479, 27 F100 .167, 47 F100 .027, 100 F100 .310, 104 F100 .251, 113 F100 .245, 134 F100 .045, 145 F100 .106 |

Seed 0 only. S/F: reached the goal or not; env steps: until reached, or the 100-step limit.
