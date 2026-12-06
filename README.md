> Supersedes tag fig/2026-12-06-cem-campaign-report-4 (d6838c5), after the final monitoring review: the step-0 equality check is limited to step-0 success and margins; DNS is the largest observed square increase (fixed4x 34 is also above 30), not the only one. Nothing else changed.

# Fresh explorers, CEM search and head-only-during-contact tuning: final report

Owner: Hanqi. Run and written by the run-report session, 2026-12-05 to 2026-12-06 (times Eastern).
Every number below comes from fresh runs launched in this campaign; no earlier run is reused.
One seed (seed 0) per run. PRs: #74 (standard explorers and CEM search), #80 (tuning), #76 (tuning code),
#77 (CEM search code), #78 (videos).

## Question

1. Replicate the standard explorers (contact, prederror) from scratch.
2. Can a different CEM search make prediction-error exploration (prederror) collect better data?
   Arms: a 4x longer fixed horizon (fixed4x), a horizon that shrinks over CEM iterations (shrinking), and
   dominated novelty search (DNS) in place of top-k elites. Empowerment was dropped (Hanqi, 2026-12-05).
3. Does prederror improve if its error head trains only on contact play? (Alternation of 25 chunks of
   prederror play and 25 chunks of scripted contact play; the head trains in both phases (a, "headboth")
   or in contact phases only (b, "headcontact"); (c) plain prederror on the same code.)

Recipe for every run: `env_suite/adapting_10k` (updater full, lr x0.01, stream replay of 64 windows),
`max_action: 50`, 10000 loop steps, checkpoint and held-out eval every 500, from the released
`pushobj_shape_shift` world model. Eval: frozen MPCPlanner on the 150 stage-0 eval goals, seed 100,
replay_env false, skip_done true; the final checkpoint (step 10000), no best-checkpoint pick.

**Scoring rule.** Every success number here uses the OLD raw-angle rule: the env's `eval_state` as it
stood in the frozen snapshots, before Steven's open PRs #83/#84 (which check each shape only up to its
rotational symmetry). Under the old rule a square turned 90° from its goal looks identical but fails.
These scores are not corrected and must not be mixed with scores under #83/#84. Some failed goals
with low latent distance may be such rotated squares, so a low latent error on a failed goal does not
by itself mean the planner missed. The frozen jobs and their numbers stay as they are.

## Results: the six issue-12 rows

Movement and contact are the mean over the last 20 windows of 100 loop steps (loop steps 8001-10000);
`report_table.tsv` also has the whole-run mean. Success is out of 150 goals.

**1. MPC success at step 10000** (step 0: square 32, square_circle 24)

| arm | square | square_circle |
|---|---|---|
| contact | 84 | 38 |
| prederror (standard CEM, 5 model steps) | 30 | 20 |
| prederror_fixed4x (20 model steps) | 34 | 17 |
| prederror_shrinking (20, 15, 10, 5) | 22 | 15 |
| prederror_dns (k = 3) | 52 | 22 |
| (a) alternation, head trains in both phases | 85 | 29 |
| (b) alternation, head trains in contact phases only | 89 | 38 |
| (c) plain prederror on #76's code | 37 | 15 |

**2. Held-out visual prediction error at step 10000** (z_visual_loss on the oracle-played held-out set; step 0, the released model, from the suite figure's
level line: square 0.0242, square_circle 0.222)

| arm | square | square_circle |
|---|---|---|
| contact | 0.0058 | 0.035 |
| prederror | 0.023 | 0.095 |
| prederror_fixed4x | 0.019 | 0.083 |
| prederror_shrinking | 0.026 | 0.080 |
| prederror_dns | 0.012 | 0.102 |
| (a) headboth | 0.0059 | 0.043 |
| (b) headcontact | 0.0056 | 0.039 |
| (c) plain prederror, #76 code | 0.013 | 0.080 |

**3. Agent movement per env step, mean** (px)

| arm | square | square_circle |
|---|---|---|
| contact | 9.5 | 10.0 |
| prederror | 9.2 | 11.6 |
| prederror_fixed4x | 9.6 | 7.3 |
| prederror_shrinking | 10.0 | 12.0 |
| prederror_dns | 11.5 | 12.0 |
| (a) headboth | 10.5 | 11.7 |
| (b) headcontact | 9.8 | 11.7 |
| (c) plain prederror, #76 code | 11.1 | 9.9 |

**4. Agent movement per env step, std** (px)

| arm | square | square_circle |
|---|---|---|
| contact | 3.0 | 3.8 |
| prederror | 4.4 | 4.5 |
| prederror_fixed4x | 4.1 | 3.5 |
| prederror_shrinking | 4.1 | 3.7 |
| prederror_dns | 4.5 | 4.4 |
| (a) headboth | 4.0 | 4.2 |
| (b) headcontact | 3.7 | 4.2 |
| (c) plain prederror, #76 code | 4.5 | 4.25 |

**5. Contact ratio, object 1 (the square)** (share of env steps touching it)

| arm | square | square_circle |
|---|---|---|
| contact | 0.57 | 0.19 |
| prederror | 0.01 | 0.12 |
| prederror_fixed4x | 0.14 | 0.05 |
| prederror_shrinking | 0.03 | 0.02 |
| prederror_dns | 0.73 | 0.12 |
| (a) headboth | 0.41 | 0.11 |
| (b) headcontact | 0.40 | 0.17 |
| (c) plain prederror, #76 code | 0.06 | 0.04 |

**6. Contact ratio, object 2 (the circle)** (square has no object 2)

| arm | square | square_circle |
|---|---|---|
| contact | - | 0.24 |
| prederror | - | 0.11 |
| prederror_fixed4x | - | 0.02 |
| prederror_shrinking | - | 0.04 |
| prederror_dns | - | 0.29 |
| (a) headboth | - | 0.24 |
| (b) headcontact | - | 0.17 |
| (c) plain prederror, #76 code | - | 0.01 |

(a) and (b) include their contact-play chunks in rows 3-6.

## Findings

- **Sensitivity.** (c) and the standard prederror run share every setting and seed and differ by 7 goals
  (square) and 5 (square_circle), with very different behaviour in square (held-out 0.013 vs 0.023;
  block contact early in many windows vs almost none). Two runs show that results move with execution
  and numerical differences; they do not estimate a noise distribution or give a significance
  threshold. Every comparison below is between single seed-0 runs; more seeds are needed to settle any
  of them.
- **Contact is the strongest explorer.** No prederror variant comes within 30 goals of it in square or
  closer than 16 in square_circle. Of the alternating arms (half their data is contact play), (b) matches
  it in both environments and (a) in square only (29 vs 38 in square_circle).
- **CEM search.** At seed 0, DNS gives the largest observed increase, and only in square: 52 vs 30
  (fixed4x 34, shrinking 22). Its p = 0.019 (sign test, gained 43, lost 23) is against the released model at step 0, not
  against standard prederror, and it says nothing about other training seeds. It touches the block in most windows (0.73), more than contact
  (0.57), and halves held-out error, yet stays 32 goals below contact. Its new parents spread out as CEM
  iterates (end-point spread 57 to 82 px over iterations 1-10 in the last window; standard CEM's elites
  narrow from 46 to 15 px): a local spread, about 80 px across in the 512 px arena (spread numbers:
  exploration-videos' scripts/spread.py, tag fig/2026-12-06-cem-arms-videos). In square_circle DNS gives nothing (22 vs 20)
  (its parents spread there too, 60 to 81 px; standard CEM's elites narrow from 34 to 12 px). It dropped
  to 5/150 at step 5000 and recovered. Square contact was low before that checkpoint (per 100 loop steps
  from 4601: 6%, 2%, 23%, then 0.4% in the last 100) and stayed about 1% through loop step 5200
  (scripts/window_stats.py in the same tag; in the last window the square sat against the left wall while
  the agent pushed the circle). This matches the dip in time but does not prove the cause. (The video
  tag's README says "about 1%" for the whole stretch; these per-window numbers correct it.) A longer horizon does not help: fixed4x 34 / 17
  at 40-46 min more GPU time; shrinking 22 / 15, and in square its held-out error ends above the released
  model's.
- **Tuning.** At seed 0, alternation scores far above plain prederror (square +48 to +59 goals); no
  convincing improvement over contact is established. (b) 89 / 38 vs (a) 85 / 29: 4 apart in square,
  9 in square_circle; one seed cannot tell whether either gap is real.
- **Calibration** (the head's estimate minus the realized log error, PR66 timing, CEM rows, last 2000
  steps; square / square_circle): bias (a) +0.44 / +0.17, (b) +0.96 / +0.33, (c) +0.04 / 0.00; rank
  correlation (a) 0.46 / 0.60, (b) 0.22 / 0.38, (c) 0.78 / 0.80. The alternating heads over-rate CEM's
  picks, most when frozen during exploration. Plain prederror's head is well calibrated on these
  sampled late-run transitions, the ones CEM selected, even though its data teaches goal-reaching
  poorly. This does not rule out a miscalibrated head as a cause: its errors on the candidates CEM did
  not pick, earlier in training, or in particular states and actions were not measured.

## Hypotheses per metric, and what happened

1. *Success:* prederror variants would not reach contact; alternation would land near contact. Held.
   DNS's square gain was not predicted.
2. *Held-out error:* in square it tracks success across arms (DNS: lower error than any non-contact
   arm, still twice contact's). In square_circle it does not: DNS has the highest error (0.102) yet beats
   fixed4x, shrinking and (c) on success, and shrinking and (c) have the lowest prederror error (0.080)
   and the lowest success (15). Held-out error on the oracle-played set is a weak proxy for MPC success.
3-4. *Movement:* prederror moves more erratically than contact (std 4.1-4.5 vs 3.0 in square); its mean
   is not clearly higher (square 9.2-11.5 vs 9.5). It does not separate the prederror arms. fixed4x in
   square_circle slows (7.3 px), with windows near 1 px around loop steps 8800-9200 in the suite
   figure's movement row: the agent pinned against something (to check in the clips).
5-6. *Contact:* prederror rarely touches the block, except DNS. Held for the other arms. In
   square_circle every prederror arm touches the square less than contact; DNS touches the circle more.
   Hypothesis for the remaining gap to contact: contact's scripted pushes cover the block's motions more
   evenly than DNS's local pushing. Not yet measured.

## Compute (separate from accuracy)

One L40S per run (`torch_pr_1316_courant`); wall time covers training, the step=watch evals of all 21
checkpoints and one recorded eval. Mean GPU use 89-95% on every run.

| arm | square | square_circle |
|---|---|---|
| contact | 1 h 21 min | 1 h 34 min |
| prederror | 3 h 08 min | 3 h 11 min |
| prederror_fixed4x | 3 h 49 min | 3 h 56 min |
| prederror_shrinking | 3 h 12 min | 3 h 19 min |
| prederror_dns | 2 h 47 min | 3 h 17 min |
| (a) headboth | 2 h 47 min | 3 h 07 min |
| (b) headcontact | 2 h 45 min | 2 h 58 min |
| (c) plain prederror, #76 code | 2 h 58 min | 3 h 09 min |

Total about 47 GPU hours, plus CPU analysis and renders on `cpu_short`.

## Checks

- Every run: COMPLETED 0:0; train, eval and recorded-eval exits 0; the recorded step-10000 eval
  MATCHes the default one on success and margins.
- Step 0 is identical (success and margins, bit for bit) across all 8 runs of one environment, across
  the four sweep commits (54993db, 206239b, fa9cb48, a84b5c5), so all curves start from one point and the code changes alter no step-0 eval result. This covers the
  checked step-0 success and margins only; it does not prove the code changes leave adapted checkpoints unchanged.
- First 500 steps of each prederror-family run checked by hand: planner on 466-468 of 500 rows (225 in
  the alternating arms, whose other rows are contact play) with finite scores;
  executed path = the plan's first model step within 3.1e-5 px; plan lengths as configured (fixed4x 20
  model steps; shrinking 20, 15, 10, 5, then 5); DNS 0 invalid candidates; alternation 250/250 rows;
  `head_contact_only: true` in (b); calibration finite on 484-499 of 500 rows in (a) and (b), and in (c)
  the missing rows are exactly the put-back windows.
- DNS: read-only review found 2 P2s in #77's first DNS (a parent counted twice in its niche; NaN
  descriptors kept as parents); fixed in 69f3f7c (suite 179 passed); smoke at 69f3f7c passed (smallest
  finite competition 1.42, 0.0 before). Tuning code (#76): review no P1/P2; suite 162-163 passed.
- Eval GIFs: replay parity 0 px on every shown goal of every run. On the tuning runs the latent sidecar
  matches the eval's goal_latent_dist (max gap 2.9e-4); a control shifted by one env or model step
  passes on 0/60 goals, i.e. all 60 fail, as they should. The gap is likely the GPU/CPU device. A matched
  CPU check (exploration-videos, job 25829915, 6 square_circle goals with the largest gaps) ran the
  eval's own `goal_latent_dist` on the CPU with the same checkpoint and goal frame. It equals the
  sidecar within 2.7e-7, changes by at most 4.8e-7 between 1-frame and 256-frame batches, and still
  misses the stored GPU values by 0.9-2.9e-4. That rules out code, reduction and batching. The device
  itself was not compared, and neither was the eval's own render (states match to 0 px; its pixels
  were not stored). Script: runs/prederror-contact-head-tuning-analysis/debug/matched_check.py.
  The CEM runs' eval code predates goal_latent_dist, so their sidecars rest on replay parity alone.

## Not done

- **No oracle ceiling** in the success row: no fresh oracle eval was run (not in the authorized scope).
- One seed only. wandb offline (no wandb login for Hanqi on the launch machine).
- **No rescore under #83/#84.** Feasibility (assessed, not run): each eval's `success/step<k>.npz`
  holds a row per goal and replan, with every env-step state, up to the goal's old-rule success or the
  last replan. MPC checks success at each replan's end (`evaluator.step_actions`), so re-checking
  those end states with #84's `eval_state` ("ever met") gives what a corrected eval would score. For
  square and circle the new rule accepts everything the old one did, so no goal is lost to the missing
  rows after an old success. It is CPU-only and needs no training or eval. It would still be a
  separately labelled offline rescore, not an identical corrected rerun. skip_done stops a goal at its
  first success, which changes the batch of goals CEM plans for. CEM keeps every goal's random draws,
  but the GPU's floating point over a smaller batch can differ. Not run: #83/#84 are open and
  unmerged, and nobody has authorized it.

## Manifest

Owner: Hanqi. Repo `stevolopolis/curiosity`. Released world model
`/scratch/hx2707/CVCourse/adajepa_release/checkpoints/pushobj_shape_shift/checkpoints/model_latest.pth`,
sha256 6a0a75a94eefa4ca1e261cd1010c2c886e1465ce77035ec8a802eb75db3ead95.
Held-out sets (sha256 prefix): square.oracle.heldout.json f6cc0071970b5dd0, square_circle.oracle.heldout.json
ae331e46c3d47c03. Eval goals: square.goals.json a508be0942fda33d, square_circle.goals.json f008b38f48b232e3.
GIF goal IDs [3, 4, 5, 27, 47, 100, 104, 113, 134, 145] = random.Random(20261205).sample(range(150), 10).

Code (sweep tags; frozen snapshot worktrees under `/scratch/hx2707/CVCourse/sweeps/`):

| tag | commit | snapshot | runs |
|---|---|---|---|
| sweep/2026-12-05-fresh-explorers-standard | 54993db | fresh-explorers-standard | contact, prederror |
| sweep/2026-12-05-fresh-explorers-cem-arms | 206239b (#77 at a9f1668) | fresh-explorers-cem-arms | fixed4x, shrinking |
| sweep/2026-12-06-fresh-explorers-cem-dns | fa9cb48 (#77 at 69f3f7c) | fresh-explorers-cem-dns | dns |
| sweep/2026-12-05-prederror-contact-head | a84b5c5 (#76 at b18aece) | prederror-contact-head | (a), (b), (c) |

Configs: `+experiment=fresh_explorers_cem/<arm>` (CEM matrix) or `+experiment=prederror_contact_head/<arm>`
(tuning), `environment=<env> seed=0 ckpt_base_path=<released> hydra.run.dir=<run dir>`. Each run's resolved
config is its `.hydra/config.yaml`. Launcher (not in the repo):
`/scratch/hx2707/CVCourse/jobs/fresh-explorers/train_eval.sbatch`; logs under `.../fresh-explorers/logs/`.

Runs (CEM matrix under `/scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search/`, tuning under
`/scratch/hx2707/CVCourse/runs/prederror-contact-head-tuning/`; sha256 prefixes of `.hydra/config.yaml` and
`success/step10000.npz`):

| run | job | config | success/step10000 |
|---|---|---|---|
| contact-square_seed0 | 25763613 | 9e9fb89cb638325e | 8c4fc4f0b9c2b9b8 |
| contact-square_circle_seed0 | 25763614 | 2a9a0b638f3baddc | b3b269829a10ae14 |
| prederror-square_seed0 | 25763611 | a432bb7b4d30400a | c235cd9b120d1b5b |
| prederror-square_circle_seed0 | 25763612 | 6f173e614378fe53 | b8fc250f4a87b4e3 |
| prederror_fixed4x-square_seed0 | 25778747 | 7fb07af7a0dc1504 | f25a6cd082543ed7 |
| prederror_fixed4x-square_circle_seed0 | 25778748 | b8f19ef0fe1d65c3 | d265c250915dec79 |
| prederror_shrinking-square_seed0 | 25778749 | cfb1830ece4b98aa | f4a46c0c77812142 |
| prederror_shrinking-square_circle_seed0 | 25778775 | b36a2bc9359ace2e | afe77f56b773add6 |
| prederror_dns-square_seed0 | 25796020 | 6045785d4882c08c | b4a27a306e4028f2 |
| prederror_dns-square_circle_seed0 | 25796053 | 2b79764bdbd3c6f7 | 0a10f1b929902131 |
| prederror_contact_headboth-square_seed0 | 25770142 | abcea46acee17804 | f8b2b2e91b57e496 |
| prederror_contact_headboth-square_circle_seed0 | 25770143 | 7f2e0edf7ed03a28 | 82d8b8b740437da0 |
| prederror_contact_headcontact-square_seed0 | 25770152 | 2554517e5c82d386 | a4696bceb975ea9a |
| prederror_contact_headcontact-square_circle_seed0 | 25770153 | 83d351952bcdde13 | 59b50e9f209d22c0 |
| prederror_tuningbranch-square_seed0 | 25770154 | d3ba5271f8f17eed | eb3027bec6b7a0e7 |
| prederror_tuningbranch-square_circle_seed0 | 25770155 | ad6e7391670b1252 | 80aaae06a34251a9 |

Figures and analysis (orphan tags): `fig/pr74-standard-runs`, `fig/pr74-cem-arms`, `fig/pr80-tuning-results`,
and this report's tag. Videos: `fig/2026-12-05-standard-videos-2`, `fig/2026-12-06-tuning-videos`,
`fig/2026-12-06-cem-arms-videos` (302cae0). Analysis scripts: `report_table.py` (this table,
from `analysis/readout.py`'s `curves`), `cem_figure.py`, `tuning_figure.py`, `calibration.py`,
`explore_rows.py`; env `/scratch/hx2707/envs/curiosity-cpu`, run on `cpu_short` (`torch_pr_1314_general`).
Untouched and not reused: jobs 25759090 and 25759383 and their outputs.
