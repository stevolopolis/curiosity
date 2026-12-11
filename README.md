# DINO-WM contact adaptation (PR #68): Square and Square Circle

- **Figure:** `dino_vs_resnet_contact.png`. Numbers: `scores.json`. Drawn by `plot.py`.
- **Metric:** stage-0 goals reached, out of the same 150 play goals.
- **Planner:** identical MPC for both models (`adajepa_plan_cem_pushobj.yaml`): CEM with 200 samples, top 30, 10 iterations, horizon 25, 20 replans of 5 actions.
- **DINO-WM:** the released PushT checkpoint, adapted with contact play for 5000 steps.
  - Seed 0; snapshot 963cf01 (tag `sweep/2026-12-05-dino-wm-contact-5k`).
  - Scored checkpoints: 0 / 2500 / 5000.
  - Square was scored on H200; Square Circle on L40S.
  - Square Circle step 5000: the 36 h training job timed out before scoring it; scored afterwards by job 26217598 (L40S, 12 h, exit 0).
- **ResNet AdaJEPA:** contact play, 10000 steps, 5 seeds, scored every 500 steps on L40S.
  - Seed 0: `runs/fresh-explorers-cem-search`; seeds 1-4: `runs/anchor-seeds`.

| | step 0 | step 2500 | step 5000 | step 10000 |
|---|---|---|---|---|
| Square: DINO-WM | 11 | 85 | 94 | - |
| Square: ResNet (5-seed mean) | 32.0 | 76.2 | 78.4 | 81.2 |
| Square Circle: DINO-WM | 14 | 88 | 105 | - |
| Square Circle: ResNet (5-seed mean) | 24.0 | 20.4 | 31.8 | 43.8 |
