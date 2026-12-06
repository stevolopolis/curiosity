# fig/pr78-first-real-sample

First real CEM exploration clips from the fresh campaign, rendered by PR #78's readout.py
(commit 260103e) while the run was still training (its first trajectory file, loop steps 1-500).

- Run: /scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search/prederror-square_seed0
  (job 25763611, L40S, tag sweep/2026-12-05-fresh-explorers-standard = 54993db), policy prederror,
  standard CEM (200 samples x 10 iterations, 5 model steps), square, seed 0, max_action 50.
- Window: loop steps 101-200. CEM starts at loop step 35; steps 1-34 are random actions until the
  head's replay holds 32 transitions.
- Playback: 5 frames/s, 1 env step a frame = 0.5x real time (simulator 10 env steps/s).
- prederror-square_seed0_cem_steps101-200.gif: every call pooled (2,000 candidate paths), plan,
  contact ratio. 500 frames, 100 s.
- prederror-square_seed0_iter_steps101-200.gif: calls at loop steps 101, 151, 200, each iteration
  held 1 s (elites ringed, sample 0 crossed, score chart), then pooled with the plan, then the
  executed model step. 180 frames, 36 s.
- Check: on all 100 calls in the window the plan's first model step equals the executed agent
  path within 3e-5 px.
