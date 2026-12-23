# Experiments

Every experiment run in this repo, grouped by the question it answers, whether or not the report
uses it. `REPRODUCE.md` says how to run and redraw the report's.

- **Scores** are planning successes out of 150 goals at the last checkpoint (step 10,000), the
  mean over seeds, recomputed from the stored `success/` files on 2026-12-22. "Contact goals" are
  an environment's own goals; "oracle goals" are pairs the simulator's planner reaches within 25
  env steps (`goal_set=oracle_short`).
- **Noise.** One stored checkpoint (#55's contact run on `square`) solved 82 contact goals on an
  L40S and 93 on an H200, a day apart and on two versions of the eval code. Read one-seed
  differences under about 15 goals as ties.
- **Where a run is.** `eval_outputs/online/<run folder>/<arm>-<environment>_seed<k>/`. The folders
  and sweep tags keep an arm's old name: [AGENTS.md](AGENTS.md)'s old-to-new table. The configs
  are kept as launched, in `conf/online/experiment/<configs>/`. To launch one again, check out its
  sweep tag: some settings changed name since.
- Environments: S = `square`, SC = `square_circle`, T = `square_teleport`.

| Run folder | Configs | Sweep tag | PR |
|---|---|---|---|
| `online-explorers-prior-work-forms` | `explorers_prior_work_forms` | `sweep/2026-12-07-prior-work-forms` | #97 |
| `online-explorers-long-plan-execution` | `explorers_long_plan_execution` | `sweep/2026-12-07-long-plan-execution` | #108 |
| `online-explorers-rotated-control` | `explorers_rotated_control` | `sweep/2026-12-09-rotated-control` | #112 |
| `online-explorers-capped-three-seeds` | `explorers_capped_three_seeds` | `sweep/2026-12-05-explorers-capped-three-seeds` | #61 |
| `online-explorers-10k-replay-default` | `env_suite` | `sweep/2026-12-04-explorers-10k-replay-default` | #55 |
| `explore-cem-action-cap` | `env_suite`, `max_action=50` | none | #57 |
| `online-explorer-cem-horizon-grid` | `explorer_cem_horizon_grid` | `sweep/2026-12-06-explorer-cem-horizon-grid` | #89 |

## 1. Which policy collects the best data? (in the report)

Three seeds. Seed 0 of S and SC is #97's; every other run is #108's, under the same settings.

| Arm | S oracle | S contact | SC oracle | SC contact | T oracle | T contact |
|---|---|---|---|---|---|---|
| `contact` (heuristic) | 102.7 | 88.7 | 58.0 | 48.7 | 78.3 | 84.0 |
| `novelty` (novelty) | 91.0 | 79.0 | 42.7 | 31.7 | 84.3 | 69.7 |
| `disagree` (disagreement) | 95.3 | 73.3 | 44.3 | 34.3 | 63.7 | 62.0 |
| `prederror` (prediction error) | 63.0 | 43.7 | 30.7 | 25.0 | 51.3 | 45.0 |
| `random` | 24.0 | 18.7 | 14.0 | 9.7 | 17.0 | 16.3 |

- Contact play gives the best model, except on the teleport environment's oracle goals, where
  novelty leads.

**Rotated control** (#112, not in the report): right of the midline the agent's action turns by an
angle that depends on the block's. Three seeds; `random` was not run.

| Arm | oracle | contact |
|---|---|---|
| `contact` | 70.7 | 81.7 |
| `novelty` | 61.0 | 61.0 |
| `disagree` | 55.7 | 55.7 |
| `prederror` | 41.0 | 48.7 |

**Other environments** (#55, seed 0, contact goals, an earlier version of the arms without the
50 px action cap):

| Arm | `square` | `square_circle` | `square_growing` | `square_circle_kick` | `square_circle_triangle` |
|---|---|---|---|---|---|
| `contact` | 82 | 35 | 93 | 26 | 31 |
| `novelty_kth` | 69 | 22 | 96 | 22 | 20 |
| `disagree_wm_lr` | 53 | 30 | 70 | 11 | 17 |
| `prederror` | 32 | 15 | 68 | 19 | 20 |
| `empowerment` | 35 | 10 | 53 | 3 | 13 |

## 2. Which form of each objective works?

Contact goals, S / SC. (n) is the number of seeds.

| Objective | Variant | S / SC | PR |
|---|---|---|---|
| Novelty | APT mean over neighbours (`novelty`, the report's) | 79.0 / 31.7 (3) | #97, #108 |
| | 10th nearest neighbour, no contact warm-up (`novelty_kth`) | 78.0 / 21.0 (3) | #61 |
| | 3rd nearest neighbour, no contact warm-up (`novelty_k3`) | 68.0 / 24.0 (3) | #61 |
| | times prediction error (`novelty_prederror`) | 76 / 34 (1) | #97 |
| | times disagreement (`novelty_disagree`) | 75 / 26 (1) | #97 |
| Disagreement | Plan2Explore's learning rate (`disagree`, the report's) | 73.3 / 34.3 (3) | #97, #108 |
| | the world model's learning rate (`disagree_wm_lr`) | 63 / 29 (1) | #97 |
| | the same, before the prior-work forms | 64.0 / 22.0 (3) | #61 |
| Prediction error | the report's (`prederror`) | 43.7 / 25.0 (3) | #97, #108 |
| | 32 of the head's 256 samples always the newest (`prederror_recent_mix`) | 43.7 / 27.7 (3) | #108 |
| | head without the action (`prederror_no_action`) | 38 / 28 (1) | #97 |
| | both (`prederror_no_action_recent_mix`) | 55.5 / 26.5 (2) | #108 |
| | before the prior-work forms, no contact warm-up | 34.3 / 19.3 (3) | #61 |
| | the same, head replay of 10,000 (`prederror_replay10k`) | 33.3 / 18.3 (3) | #61 |
| Empowerment | (`empowerment`) | 39.3 / 16.7 (3) | #61 |

- No variant of an objective beats the report's form by more than the noise.
- On the growing square (#61, 3 seeds): `novelty_kth` 109.0, 3rd neighbour 102.3, disagreement 77.3,
  prediction error 66.7, empowerment 48.3.

## 3. Does planning further ahead help exploration?

Seed 0, contact goals, S / SC / T (#108). A plan is 5 or 20 model steps; `do5` and `do20` execute
that many before planning again.

| Objective | plan 5 | `plan20_do5` | `plan20_do20` |
|---|---|---|---|
| Prediction error | 44 / 24 / 51 | 26 / 31 / 47 | 25 / 30 / 49 |
| Disagreement | 75 / 32 / 59 | 79 / 31 / 73 | 73 / 31 / 73 |

- **Action cap** (#57 against #55, S, seed 0, uncapped to capped at 50 px): `novelty_kth` 69 to
  78, disagreement 53 to 50, prediction error 32 to 29, empowerment 35 to 30.
- **Horizon, spread and execution grid** (#89): stopped early. 38 of its 216 trainings started, 5
  finished, none was evaluated. Its configs set `execute_full_plan`, which only the code at its
  sweep tag reads; later code ignores it.
- **Dominated novelty search** in place of CEM (Hanqi; in the report): #118 to #122, configs
  `paper_dns` and `paper_dns_prior`, tags `sweep/2026-12-19-online-paper-dns` and `-prior`.
  Earlier search variants: #74 and #77.

## 4. Does the evaluation's planner matter?

The same checkpoints scored again under other planner settings.

- **Longer plans hurt** (#104, `eval_objective_horizon`; appendix of the report). Seed 0, contact
  goals, S / SC, every column from the same rerun (`latents`, `h10`, `h20`). All 18 runs of #97
  fall.

| Arm | 5 steps (default) | 10 steps | 20 steps |
|---|---|---|---|
| `contact` | 88 / 43 | 37 / 13 | 14 / 1 |
| `novelty` | 83 / 35 | 17 / 5 | 9 / 1 |
| `disagree` | 75 / 32 | 16 / 7 | 9 / 1 |
| `prederror` | 44 / 24 | 11 / 7 | 7 / 3 |

- **Objective weight** (#104, `alpha0`, `alpha-dims`): no arm gains more than the noise.
- **Search budget** (#55, contact's model, S): 80 to 90 across eight budgets, the default's 82
  among them.
- **Adapting during the evaluation** (#55, contact's model, S): 92.

## 5. How should the world model be updated?

One change at a time on contact play; results in the PRs, #45's also here.

- #25: six changes to `updater=full`, tags `sweep/2026-11-29-adaptor-recipe*`. Its configs live at
  the tags alone.
- #45 (Hanqi): which update stays stable over 5,000 steps. Lower learning rates and replay from the
  whole stream do; averaging the weights alone does not. Configs `anti_collapse`, tags
  `sweep/2026-11-29-anti-collapse`, `sweep/2026-12-02-anti-collapse-10k` and
  `sweep/2026-12-03-anti-collapse-encoder`.
- #44 (Hanqi): the average of the weights over the updates, `updater=full_ema_hanqi`, #45's `ema`.

#45's numbers, as its PR gives them: S, contact goals, the mean over checkpoints 3,000 to 5,000,
three seeds, scored with an older success rule (a square's raw angle), so not comparable with the
tables above. The released model solves 32. "Falls": its mean over steps 3,000 to 5,000 is
significantly below its mean over 1,000 to 2,500.

| Arm | Change from `base` | Goals | Falls? |
|---|---|---|---|
| `lr_div10` | every learning rate / 10 | 71.0 | no |
| `stream_replay_ema` | whole-stream replay and averaged weights | 70.0 | no |
| `stream_replay` | whole-stream replay | 68.8 | no |
| `lr_div3` | every learning rate / 3 | 67.3 | no |
| `ema` | averaged weights | 59.3 | yes |
| `base` | none: a tenth of `train.py`'s learning rates, the last 66 chunks | 50.4 | yes |

- `lr_div10` and `stream_replay` together became the default of `updater=full` in #54.
- So the configs give other settings on main than when they ran: `base`, `lr_div10`,
  `stream_replay` and `lr_div10_stream_replay` are now one recipe, the default, and the others
  start from it. To launch an arm as it ran, check out its tag.

## 6. Does another world model change the ranking?

- Spatial DINO-WM (Hanqi; in the report): #123 and #124, tags `sweep/2026-12-20-paper-dino*`.
- First DINO-WM contact runs: #65, #68.

## 7. Does mixing contact play into curiosity help?

Prediction error or novelty alternating with contact play (Hanqi). Results are in the PRs, where
posted; #110's and #113's also here.

- #66, #67: contact refreshes. #69, #70, #76, #80, #94: the error head trained during contact
  only. #90, #91: shares of contact play under dominated novelty search. #93: contact-like
  candidates in the CEM. #109: error-head architectures. #110: novelty with a contact share.
- #76 replaces #66 and #69: the same code, rewritten for the npz logs. #80 replaces #67 and #70:
  their arms run again on #76's code, for 10,000 steps.
- #113: random goals the oracle reaches within 50 env steps, and 44 runs graded on them.

**Novelty with a contact share, on contact and on random goals** (#110, #113). An arm's cycle is
25 chunks of its own play, then its share of contact play; (n) is the number of seeds.

| Arm | S contact | S random | SC contact | SC random |
|---|---|---|---|---|
| `novelty_contact75`: novelty, 75 contact chunks (5) | 85.9 | 68.4 | 34.1 | 24.3 |
| `novelty_contact50`: novelty, 25 contact chunks (3) | 83.7 | 68.5 | 27.8 | 20.4 |
| `novelty_kth` alone (3) | 74.9 | 62.1 | 23.1 | 14.1 |
| `contact` alone (5) | 80.8 | 56.2 | 37.2 | 23.3 |
| `prederror_contact_dns50`: prediction error with dominated novelty search, 25 contact chunks (3) | 77.2 | 63.8 | 23.3 | 19.3 |

- Novelty mixed with 75% contact beats contact alone on S; on SC there is no clear difference.
- The numbers are Hanqi's: means over checkpoints 5,000 to 10,000, scored with the older success
  rule (a square's raw angle), so not comparable with the tables above.
- The code is not on main. It is on the branch `codex/random-eval-goals-v2`, which contains
  #110's; tags `sweep/2026-12-09-novelty-contact-dns`, `sweep/2026-12-09-novelty-contact75` and
  `sweep/2026-12-09-random-eval-goals-2`.

## 8. The first studies

Early code and settings: not comparable with the tables above.

- #11: exploration arms, frozen or adapting. #20: dominated novelty search against contact.
- #31, #39, #52: rounds 0 to 2 of the policy search over five environments. Runs in
  `online-explorers-env-suite`; configs in `env_suite` and at the tags.
- #38 (Hanqi): a distractor world, the noisy TV, on main as the gym id `pushobj_noisy_tv`
  (`env/pusht/noisy_tv.py`). The block takes a new random colour every env step once the agent has
  left it alone for 2 s. No run has used it, and none can select it yet: a run's gym id is its
  checkpoint's, and `plan.py` accepts `pusht` and `pushobj` alone.
- #41: why contact's success rises, then falls.
