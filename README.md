# fig/2026-12-05-standard-videos-2

The complete set: it supersedes fig/2026-12-05-standard-videos, which lacked
prederror-square_circle's late clip and eval.

Exploration clips and final-evaluation GIFs for the four fresh standard runs (seed 0, 10,000
loop steps). Rendered by PR #78's `analysis/readout.py` and `analysis/eval_latents.py` on
cpu_short, read-only on the run dirs.

## Source

- Code for the runs: tag `sweep/2026-12-05-fresh-explorers-standard` = 54993db.
- Runs (`/scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search/<run>_seed0`) and their
  training jobs: prederror-square 25763611, prederror-square_circle 25763612, contact-square
  25763613, contact-square_circle 25763614.
- Renderer: early and middle clips at 5f0fda8 (cpu_short 25781873); late clips and eval GIFs
  at bf34f96 (jobs 25783820, 25783821, 25783831; prederror-square_circle 25786798). Between them only eval-video labels changed.
- Playback: 5 frames/s, 1 env step a frame = 0.5x real time (simulator 10 env steps/s).

## Clips (`clips/`)

Windows: loop steps 101-200, 4901-5000, 9901-10000, the same in every run.
- `<run>_seed0_cem_steps<a>-<b>.gif`: every CEM call's 200 x 10 candidate paths coloured by
  score percentile, the plan, the executed path, and the contact ratio (trailing 100 loop
  steps). 500 frames, 100 s. Contact runs have no exploration CEM: executed paths only,
  labelled "contact: no exploration CEM".
- `<run>_seed0_iter_steps<a>-<b>.gif` (prederror only): 3 calls (the window's first, middle,
  last), each iteration held 1 s with its elites ringed and sample 0 (the mean) crossed, then
  pooled with the plan, then the executed model step. 180 frames, 36 s.
- Check: in every prederror window, all 100 rows are CEM calls, and the plan's first model
  step matches the executed agent path within 3.1e-5 px.

## Final evaluation (`eval/`, `latents/`)

`<run>_seed0_eval_step10000.gif`: the recorded step-10000 eval (`success/recorded/step10000.npz`,
checkpoint `model_step10000.pth`), goal ids 3,4,5,27,47,100,104,113,134,145 in that order, 101
states per goal slot, 1010 frames, 202 s. The eval's own goal CEM, orange goal outlines, a
green border once reached, and four plots under one cursor:
1. visual latent MSE to goal;
2. proprio (agent state) latent MSE to goal;
3. distance to goal, px (agent and each object);
4. object angle error to goal, degrees.

The latent MSE is the current observation against the goal observation, both encoded by the
eval's checkpoint, meaned over latent dims, visual and proprio apart, raw (no alpha). This
definition was confirmed by Hanqi, 2026-12-05. It is not a prediction error.
`latents/<run>_seed0_step10000.npz` holds the values with the checkpoint's sha256, the eval
file's sha256 and the code commit. Replaying the eval's actions gave its recorded states exactly
(0 px) on all 40 goals. After an episode ends, its last state is held: the header says "held"
and the plots fade.

| run | success /150 | shown goals: S/F, env steps, final visual MSE |
|---|---|---|
| contact-square | 84 | 3 S40 .034, 4 F100 .943, 5 S10 .012, 27 S30 .025, 47 F100 .046, 100 F100 .246, 104 S30 .013, 113 F100 .010, 134 S35 .024, 145 S25 .030 |
| prederror-square | 30 | 3 F100 .038, 4 F100 .870, 5 S40 .037, 27 F100 .017, 47 S30 .014, 100 F100 .013, 104 F100 .093, 113 F100 .083, 134 F100 .078, 145 S30 .025 |
| prederror-square_circle | 20 | 3 F100 .043, 4 S60 .029, 5 F100 .027, 27 F100 .077, 47 F100 .017, 100 F100 .195, 104 F100 .304, 113 F100 .322, 134 F100 .037, 145 F100 .028 |
| contact-square_circle | 38 | 3 F100 .018, 4 F100 .079, 5 F100 .331, 27 F100 .279, 47 S10 .003, 100 F100 .388, 104 F100 .295, 113 S80 .009, 134 F100 .053, 145 F100 .029 |

Seed 0 only. Several failed goals end with a low visual MSE: the encoder sees the scene as near
the goal while the success check does not.
