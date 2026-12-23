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
- **Where a run is.** `eval_outputs/online/<run folder>/<arm>-<environment>_seed<k>/`. The configs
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
| `novelty_urlb` (novelty) | 91.0 | 79.0 | 42.7 | 31.7 | 84.3 | 69.7 |
| `disagree_ensemble_p2e_lr` (disagreement) | 95.3 | 73.3 | 44.3 | 34.3 | 63.7 | 62.0 |
| `prederror` (prediction error) | 63.0 | 43.7 | 30.7 | 25.0 | 51.3 | 45.0 |
| `random` | 24.0 | 18.7 | 14.0 | 9.7 | 17.0 | 16.3 |

- Contact play gives the best model, except on the teleport environment's oracle goals, where
  novelty leads.

**Rotated control** (#112, not in the report): right of the midline the agent's action turns by an
angle that depends on the block's. Three seeds; `random` was not run.

| Arm | oracle | contact |
|---|---|---|
| `contact` | 70.7 | 81.7 |
| `novelty_urlb` | 61.0 | 61.0 |
| `disagree_ensemble_p2e_lr` | 55.7 | 55.7 |
| `prederror` | 41.0 | 48.7 |

**Other environments** (#55, seed 0, contact goals, an earlier version of the arms without the
50 px action cap):

| Arm | `square` | `square_circle` | `square_growing` | `square_circle_kick` | `square_circle_triangle` |
|---|---|---|---|---|---|
| `contact` | 82 | 35 | 93 | 26 | 31 |
| `novelty` | 69 | 22 | 96 | 22 | 20 |
| `disagree_ensemble` | 53 | 30 | 70 | 11 | 17 |
| `prederror` | 32 | 15 | 68 | 19 | 20 |
| `empowerment` | 35 | 10 | 53 | 3 | 13 |

## 2. Which form of each objective works?

Contact goals, S / SC. (n) is the number of seeds.

| Objective | Variant | S / SC | PR |
|---|---|---|---|
| Novelty | APT mean over neighbours (`novelty_urlb`, the report's) | 79.0 / 31.7 (3) | #97, #108 |
| | 10th nearest neighbour, no contact warm-up (`novelty`) | 78.0 / 21.0 (3) | #61 |
| | 3rd nearest neighbour, no contact warm-up (`novelty_k3`) | 68.0 / 24.0 (3) | #61 |
| | times prediction error (`novelty_prederror`) | 76 / 34 (1) | #97 |
| | times disagreement (`novelty_disagree`) | 75 / 26 (1) | #97 |
| Disagreement | Plan2Explore's learning rate (`disagree_ensemble_p2e_lr`, the report's) | 73.3 / 34.3 (3) | #97, #108 |
| | the world model's learning rate (`disagree_ensemble`) | 63 / 29 (1) | #97 |
| | the same, before the prior-work forms | 64.0 / 22.0 (3) | #61 |
| Prediction error | the report's (`prederror`) | 43.7 / 25.0 (3) | #97, #108 |
| | 32 of the head's 256 samples always the newest (`prederror_recent_mix`) | 43.7 / 27.7 (3) | #108 |
| | head without the action (`prederror_no_action`) | 38 / 28 (1) | #97 |
| | both (`prederror_no_action_recent_mix`) | 55.5 / 26.5 (2) | #108 |
| | before the prior-work forms, no contact warm-up | 34.3 / 19.3 (3) | #61 |
| | the same, head replay of 10,000 (`prederror_replay10k`) | 33.3 / 18.3 (3) | #61 |
| Empowerment | (`empowerment`) | 39.3 / 16.7 (3) | #61 |

- No variant of an objective beats the report's form by more than the noise.
- On the growing square (#61, 3 seeds): novelty 109.0, 3rd neighbour 102.3, disagreement 77.3,
  prediction error 66.7, empowerment 48.3.

## 3. Does planning further ahead help exploration?

Seed 0, contact goals, S / SC / T (#108). A plan is 5 or 20 model steps; `do5` and `do20` execute
that many before planning again.

| Objective | plan 5 | `plan20_do5` | `plan20_do20` |
|---|---|---|---|
| Prediction error | 44 / 24 / 51 | 26 / 31 / 47 | 25 / 30 / 49 |
| Disagreement | 75 / 32 / 59 | 79 / 31 / 73 | 73 / 31 / 73 |

- **Action cap** (#57 against #55, S, seed 0, uncapped to capped at 50 px): novelty 69 to 78,
  disagreement 53 to 50, prediction error 32 to 29, empowerment 35 to 30.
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
| `novelty_urlb` | 83 / 35 | 17 / 5 | 9 / 1 |
| `disagree_ensemble_p2e_lr` | 75 / 32 | 16 / 7 | 9 / 1 |
| `prederror` | 44 / 24 | 11 / 7 | 7 / 3 |

- **Objective weight** (#104, `alpha0`, `alpha-dims`): no arm gains more than the noise.
- **Search budget** (#55, contact's model, S): 80 to 90 across eight budgets, the default's 82
  among them.
- **Adapting during the evaluation** (#55, contact's model, S): 92.

## 5. How should the world model be updated?

One objective at a time on contact play; results in the PRs.

- #25: six changes to `updater=full`, tags `sweep/2026-11-29-adaptor-recipe*`. Its configs live at
  the tags alone.
- #45: which update stays stable over 5,000 steps. A lower learning rate and replay from the whole
  stream do; both became the default in #54.
- #44: an average of the weights over the updates (`full_ema_hanqi`).

## 6. Does another world model change the ranking?

- Spatial DINO-WM (Hanqi; in the report): #123 and #124, tags `sweep/2026-12-20-paper-dino*`.
- First DINO-WM contact runs: #65, #68.

## 7. Does mixing contact play into curiosity help?

Prediction error or novelty alternating with contact play (Hanqi). Results, where posted, are in
the PRs.

- #66, #67: contact refreshes. #69, #70, #76, #80, #94: the error head trained during contact
  only. #90, #91: shares of contact play under dominated novelty search. #93: contact-like
  candidates in the CEM. #109: error-head architectures. #110: novelty with a contact share.
- #113: random goals the oracle reaches, and 44 runs graded on them.

## 8. The first studies

Early code and settings: not comparable with the tables above.

- #11: exploration arms, frozen or adapting. #20: dominated novelty search against contact.
- #31, #39, #52: rounds 0 to 2 of the policy search over five environments. Runs in
  `online-explorers-env-suite`; configs in `env_suite` and at the tags.
- #38: a distractor environment (noisy TV). #41: why contact's success rises, then falls.
