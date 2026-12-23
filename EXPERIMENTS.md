# Experiments

Every experiment behind CurioJEPA, grouped by the question it answers, including those the report
leaves out. [REPRODUCE.md](REPRODUCE.md) has the commands behind the report's figures and tables.

| Question | Short answer |
|---|---|
| [1. Which policy collects the best data?](#1-which-policy-collects-the-best-data-in-the-report) | the contact heuristic, then novelty and disagreement; novelty leads on the teleport environment's oracle goals |
| [2. Which form of each objective works?](#2-which-form-of-each-objective-works) | the ones in the report; no variant clearly beats them |
| [3. Does planning further ahead help exploration?](#3-does-planning-further-ahead-help-exploration) | not clearly |
| [4. Does the evaluation's planner matter?](#4-does-the-evaluations-planner-matter) | yes: longer plans score much lower |
| [5. How should the world model be updated?](#5-how-should-the-world-model-be-updated) | with low learning rates, on data from the whole run |
| [6. Does another world model change the ranking?](#6-does-another-world-model-change-the-ranking) | with DINO-WM, every policy but random scores about the same |
| [7. Does mixing contact play into curiosity help?](#7-does-mixing-contact-play-into-curiosity-help) | yes on `square`; no clear difference on `square_circle` |

## How to read this page

- **Scores** are planning successes out of 150 goals at the last checkpoint (step 10,000), averaged
  over seeds. "Contact goals" are an environment's own goals, taken from scripted contact play.
  "Oracle goals" are start-goal pairs that a planner using the simulator itself reaches within 25
  env steps (`goal_set=oracle_short`).
- **Noise.** One checkpoint, evaluated twice on different GPUs and versions of the evaluation code,
  solved 82 goals once and 93 the other time. Read differences under about 15 goals between single
  runs as ties.
- **Arms** are the policies being compared, by their config names in `conf/online/policy/`. Some had
  other names when they ran, which the sweep tags keep: [AGENTS.md](AGENTS.md) has the table. The
  curiosity policies plan with the cross-entropy method (CEM), as the evaluation does.
- **Environments:** S = `square`, SC = `square_circle`, T = `square_teleport`.
- **To rerun an experiment,** check out its sweep tag, the commit that its batch of runs (a sweep)
  was launched from, and use its configs in `conf/online/experiment/<configs>/`. At a tag, use the
  old policy names. A run is saved in `eval_outputs/online/<folder>/<arm>-<environment>_seed<k>/`;
  our own runs are too large for git and are not included.
- **Numbers like [#97]** link to the pull request with an experiment's full record.

| Run folder | Configs | Sweep tag | PR |
|---|---|---|---|
| `online-explorers-prior-work-forms` | `explorers_prior_work_forms` | `sweep/2026-12-07-prior-work-forms` | [#97] |
| `online-explorers-long-plan-execution` | `explorers_long_plan_execution` | `sweep/2026-12-07-long-plan-execution` | [#108] |
| `online-explorers-rotated-control` | `explorers_rotated_control` | `sweep/2026-12-09-rotated-control` | [#112] |
| `online-explorers-capped-three-seeds` | `explorers_capped_three_seeds` | `sweep/2026-12-05-explorers-capped-three-seeds` | [#61] |
| `online-explorers-10k-replay-default` | `env_suite` | `sweep/2026-12-04-explorers-10k-replay-default` | [#55] |
| `explore-cem-action-cap` | `env_suite`, `max_action=50` | none | [#57] |
| `online-explorer-cem-horizon-grid` | `explorer_cem_horizon_grid` | `sweep/2026-12-06-explorer-cem-horizon-grid` | [#89] |

## 1. Which policy collects the best data? (in the report)

Three seeds: seed 0 of S and SC from [#97], every other run from [#108], with the same settings.

| Arm | S oracle | S contact | SC oracle | SC contact | T oracle | T contact |
|---|---|---|---|---|---|---|
| `contact` (heuristic) | 102.7 | 88.7 | 58.0 | 48.7 | 78.3 | 84.0 |
| `novelty` (novelty) | 91.0 | 79.0 | 42.7 | 31.7 | 84.3 | 69.7 |
| `disagree` (disagreement) | 95.3 | 73.3 | 44.3 | 34.3 | 63.7 | 62.0 |
| `prederror` (prediction error) | 63.0 | 43.7 | 30.7 | 25.0 | 51.3 | 45.0 |
| `random` | 24.0 | 18.7 | 14.0 | 9.7 | 17.0 | 16.3 |

- Contact play gives the best model, except on the teleport environment's oracle goals, where
  novelty leads.

**Rotated control** ([#112], not in the report): right of the midline the agent's action turns by an
angle that depends on the block's. Three seeds; `random` was not run.

| Arm | oracle | contact |
|---|---|---|
| `contact` | 70.7 | 81.7 |
| `novelty` | 61.0 | 61.0 |
| `disagree` | 55.7 | 55.7 |
| `prederror` | 41.0 | 48.7 |

**Other environments** ([#55], seed 0, contact goals; an earlier version of the arms, without the 50
px limit on an action):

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
| Novelty | mean distance to the nearest neighbours, as in [APT](https://arxiv.org/abs/2103.04551) (`novelty`, used in the report) | 79.0 / 31.7 (3) | [#97], [#108] |
| | 10th nearest neighbour, no contact warm-up (`novelty_kth`) | 78.0 / 21.0 (3) | [#61] |
| | 3rd nearest neighbour, no contact warm-up (`novelty_k3`) | 68.0 / 24.0 (3) | [#61] |
| | times prediction error (`novelty_prederror`) | 76 / 34 (1) | [#97] |
| | times disagreement (`novelty_disagree`) | 75 / 26 (1) | [#97] |
| Disagreement | [Plan2Explore](https://arxiv.org/abs/2005.05960)'s learning rate (`disagree`, used in the report) | 73.3 / 34.3 (3) | [#97], [#108] |
| | the world model's learning rate (`disagree_wm_lr`) | 63 / 29 (1) | [#97] |
| | the same, in an earlier implementation | 64.0 / 22.0 (3) | [#61] |
| Prediction error | used in the report (`prederror`) | 43.7 / 25.0 (3) | [#97], [#108] |
| | the head, the network that estimates the error, always trains on the 32 newest transitions (`prederror_recent_mix`) | 43.7 / 27.7 (3) | [#108] |
| | head without the action (`prederror_no_action`) | 38 / 28 (1) | [#97] |
| | both (`prederror_no_action_recent_mix`) | 55.5 / 26.5 (2) | [#108] |
| | an earlier implementation, no contact warm-up | 34.3 / 19.3 (3) | [#61] |
| | the same, head replay of 10,000 (`prederror_replay10k`) | 33.3 / 18.3 (3) | [#61] |
| Empowerment | (`empowerment`) | 39.3 / 16.7 (3) | [#61] |

- No variant clearly beats the report's form. The largest gain is prediction error with both
  changes: 12 goals on S and 2 on SC, over two seeds.
- On the growing square ([#61], 3 seeds): `novelty_kth` 109.0, 3rd neighbour 102.3, disagreement
  77.3, prediction error 66.7, empowerment 48.3.

## 3. Does planning further ahead help exploration?

Not clearly. Only prediction error on S changes by more than the noise, and it gets worse. Seed 0,
contact goals, S / SC / T ([#108]). A plan is 5 or 20 model steps; `do5` and `do20` execute that
many before planning again.

| Objective | plan 5 | `plan20_do5` | `plan20_do20` |
|---|---|---|---|
| Prediction error | 44 / 24 / 51 | 26 / 31 / 47 | 25 / 30 / 49 |
| Disagreement | 75 / 32 / 59 | 79 / 31 / 73 | 73 / 31 / 73 |

- **Action cap** ([#57] against [#55], S, seed 0, uncapped to capped at 50 px): `novelty_kth` 69 to
  78, disagreement 53 to 50, prediction error 32 to 29, empowerment 35 to 30.
- **Horizon, spread and execution grid** ([#89]): stopped early and never evaluated, so it has no
  results. Its configs set `execute_full_plan`, which only the code at its sweep tag reads.
- **Dominated novelty search** (DNS) in place of CEM, in the report: [#120] and [#121], configs
  `paper_dns` and `paper_dns_prior`, tags `sweep/2026-12-19-online-paper-dns` and
  `sweep/2026-12-19-online-paper-dns-prior`. An earlier comparison of DNS with longer and shrinking
  plans: [#74].

## 4. Does the evaluation's planner matter?

The same checkpoints, evaluated again with other planner settings.

- **Longer plans hurt** ([#104], configs `eval_objective_horizon`; in the report's appendix). Seed
  0, contact goals, S / SC. All 18 runs of [#97] score lower with longer plans.

| Arm | 5 steps (default) | 10 steps | 20 steps |
|---|---|---|---|
| `contact` | 88 / 43 | 37 / 13 | 14 / 1 |
| `novelty` | 83 / 35 | 17 / 5 | 9 / 1 |
| `disagree` | 75 / 32 | 16 / 7 | 9 / 1 |
| `prederror` | 44 / 24 | 11 / 7 | 7 / 3 |

- **Objective weight** ([#104]): dropping the agent's position from the planner's distance to the
  goal (`alpha0`), or weighting it by its number of dimensions (`alpha-dims`), gains no arm more
  than the noise.
- **Search budget** ([#55], contact's model, S): 80 to 90 goals with eight settings of CEM's
  samples, its iterations and the number of replans, 82 with the default.
- **Adapting during the evaluation** ([#55], contact's model, S): 92.

## 5. How should the world model be updated?

With low learning rates, on data from the whole run. These experiments change one setting at a time,
with contact play collecting the data.

- [#25]: six changes to `updater=full`. Its configs are only at the tags
  `sweep/2026-11-29-adaptor-recipe*`.
- [#45]: which update stays stable over 5,000 steps? Lower learning rates and replay from the whole
  stream do; averaging the weights alone does not. Configs `anti_collapse`, tags
  `sweep/2026-11-29-anti-collapse`, `sweep/2026-12-02-anti-collapse-10k` and
  `sweep/2026-12-03-anti-collapse-encoder`.
- [#44]: averaging the weights over the updates (`updater=full_ema_hanqi`), `ema` in the table
  below.

Results of [#45]: S, contact goals, the mean over checkpoints 3,000 to 5,000 and three seeds. The
released model solves 32. "Falls" means that an arm's mean over steps 3,000 to 5,000 is
significantly below its mean over 1,000 to 2,500. These scores use an earlier success rule, which
counted a square turned by 90 degrees as a miss, so they are not comparable with the tables above.

| Arm | Change from `base` | Goals | Falls? |
|---|---|---|---|
| `lr_div10` | every learning rate / 10 | 71.0 | no |
| `stream_replay_ema` | whole-stream replay and averaged weights | 70.0 | no |
| `stream_replay` | whole-stream replay | 68.8 | no |
| `lr_div3` | every learning rate / 3 | 67.3 | no |
| `ema` | averaged weights | 59.3 | yes |
| `base` | none: a tenth of `train.py`'s learning rates, on the last 66 training steps' data | 50.4 | yes |

- `lr_div10` and `stream_replay` together became the default of `updater=full` in [#54].
- The configs build on that default, so in the current code they no longer give the settings above.
  `base`, `lr_div10`, `stream_replay` and `lr_div10_stream_replay` are now all the default; `ema`
  and `stream_replay_ema` are the default with averaged weights; `lr_div3` and
  `lr_div10_encoder_base` keep only their own learning rates. To run an arm as above, check out its
  tag.

## 6. Does another world model change the ranking?

With DINO-WM, which plans on image patches rather than one vector per frame, every policy but random
scores about the same. Goals solved after 2,000 steps on SC, seed 0, oracle goals (Table 1 of the
report):

| World model | `prederror` | `disagree` | `novelty` | `contact` | `random` |
|---|---|---|---|---|---|
| AdaJEPA's | 41 | 26 | 29 | 41 | 31 |
| DINO-WM | 118 | 124 | 125 | 124 | 99 |

- Records: [#123] and [#124], tags `sweep/2026-12-20-paper-dino*`. The commands are in
  [REPRODUCE.md](REPRODUCE.md#table-1-dino-wm).
- An earlier trial of DINO-WM with contact play in six environments has no recorded results: [#68].

## 7. Does mixing contact play into curiosity help?

On S, yes: novelty mixed with 75% contact play beats contact play alone. On SC there is no clear
difference. These arms alternate a curiosity objective with scripted contact play. Their code is on
the branches of the linked pull requests, not in the main branch.

- **Prediction error with contact play:** alternating the two, and training the error predictor
  during contact play only ([#80], which reruns [#67] and [#70] for longer; a stricter form in
  [#94]).
- **How much contact play:** 10% or 50% of the steps, with DNS ([#91]).
- **Contact-like plans** among the planner's first candidates ([#93]).
- **Other architectures** for the error predictor ([#109]).
- **Novelty with contact play** ([#110]), also evaluated on randomly drawn goals that the oracle
  reaches within 50 env steps ([#113]). Results below.

**Novelty with contact play, on contact goals and on random goals.** Each arm repeats 25 steps of
its own play, then the contact play named in its row; (n) is the number of seeds. Novelty here is
the k-th neighbour form, `novelty_kth`.

| Arm | S contact | S random | SC contact | SC random |
|---|---|---|---|---|
| `novelty_contact75`: novelty, then 75 contact steps (5) | 85.9 | 68.4 | 34.1 | 24.3 |
| `novelty_contact50`: novelty, then 25 contact steps (3) | 83.7 | 68.5 | 27.8 | 20.4 |
| `novelty_kth` alone (3) | 74.9 | 62.1 | 23.1 | 14.1 |
| `contact` alone (5) | 80.8 | 56.2 | 37.2 | 23.3 |
| `prederror_contact_dns50`: prediction error with DNS, then 25 contact steps (3) | 77.2 | 63.8 | 23.3 | 19.3 |

- Scores are means over checkpoints 5,000 to 10,000 with the earlier success rule of section 5, so
  they are not comparable with the tables of sections 1 to 4.
- The code is on the branch `codex/random-eval-goals-v2`. The sweep tags are
  `sweep/2026-12-09-novelty-contact-dns`, `sweep/2026-12-09-novelty-contact75` and
  `sweep/2026-12-09-random-eval-goals-2`.

## 8. Early studies

These used early code and settings, so their results are not comparable with the tables above.

- [#11]: the first exploration policies, with the world model frozen or adapting.
- [#20]: an early form of dominated novelty search against contact play.
- [#31], [#39], [#52]: three rounds of comparing policies over five environments. Runs in
  `online-explorers-env-suite`; configs in `env_suite` and at the tags.
- [#41]: why the success of contact play rises, then falls.

## 9. An environment without experiments

The noisy TV ([#38], `env/pusht/noisy_tv.py`, gym id `pushobj_noisy_tv`) is a distractor: once the
agent has left the first block alone for more than 2 s, the block takes a new random colour at every
env step. No experiment uses it, and online runs cannot select it yet: they take their simulator
from the model checkpoint's config.

[#11]: https://github.com/stevolopolis/curiosity/pull/11
[#20]: https://github.com/stevolopolis/curiosity/pull/20
[#25]: https://github.com/stevolopolis/curiosity/pull/25
[#31]: https://github.com/stevolopolis/curiosity/pull/31
[#38]: https://github.com/stevolopolis/curiosity/pull/38
[#39]: https://github.com/stevolopolis/curiosity/pull/39
[#41]: https://github.com/stevolopolis/curiosity/pull/41
[#44]: https://github.com/stevolopolis/curiosity/pull/44
[#45]: https://github.com/stevolopolis/curiosity/pull/45
[#52]: https://github.com/stevolopolis/curiosity/pull/52
[#54]: https://github.com/stevolopolis/curiosity/pull/54
[#55]: https://github.com/stevolopolis/curiosity/pull/55
[#57]: https://github.com/stevolopolis/curiosity/pull/57
[#61]: https://github.com/stevolopolis/curiosity/pull/61
[#67]: https://github.com/stevolopolis/curiosity/pull/67
[#68]: https://github.com/stevolopolis/curiosity/pull/68
[#70]: https://github.com/stevolopolis/curiosity/pull/70
[#74]: https://github.com/stevolopolis/curiosity/pull/74
[#80]: https://github.com/stevolopolis/curiosity/pull/80
[#89]: https://github.com/stevolopolis/curiosity/pull/89
[#91]: https://github.com/stevolopolis/curiosity/pull/91
[#93]: https://github.com/stevolopolis/curiosity/pull/93
[#94]: https://github.com/stevolopolis/curiosity/pull/94
[#97]: https://github.com/stevolopolis/curiosity/pull/97
[#104]: https://github.com/stevolopolis/curiosity/pull/104
[#108]: https://github.com/stevolopolis/curiosity/pull/108
[#109]: https://github.com/stevolopolis/curiosity/pull/109
[#110]: https://github.com/stevolopolis/curiosity/pull/110
[#112]: https://github.com/stevolopolis/curiosity/pull/112
[#113]: https://github.com/stevolopolis/curiosity/pull/113
[#120]: https://github.com/stevolopolis/curiosity/pull/120
[#121]: https://github.com/stevolopolis/curiosity/pull/121
[#123]: https://github.com/stevolopolis/curiosity/pull/123
[#124]: https://github.com/stevolopolis/curiosity/pull/124
