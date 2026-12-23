# Reproducing the report

How to get each figure and table of the report *CurioJEPA: Enabling JEPA to Explore by Itself*
with this repo, and the numbers of its Policy Variants appendix. [EXPERIMENTS.md](EXPERIMENTS.md)
covers every other experiment.

- **Drawing needs no model and no GPU.** Figures 1, 2, 3, 5 and 6 are drawn from the runs' npz logs
  and configs, two kinds of json made from them ([Draw](#draw)), and the environments' configs and
  goals in git. From the same logs, the commands below give the report's figures pixel for pixel.
- **Retraining matches only statistically.** GPU updates are not deterministic, so your models will
  differ from ours. A success eval also varies by GPU type on one checkpoint: the contact run on
  square, seed 0, step 10,000, solved 92 of the 150 contact goals on an H200
  (`success/step10000.npz`) and 88 on an L40S (`success/latents/step10000.npz`, the same
  settings). Compare means over seeds, not single runs.

Commands run from the repo root in `environment.yaml`'s env. `checkpoints/pushobj_shape_shift` is
the AdaJEPA release ([README.md](README.md#released-checkpoints-and-eval-data)). Our run logs
(`eval_outputs/`) and the statistics made from them (`results/`) are too large for git and are not
included: train the runs first, then draw.

A run's folder is named after its `wandb.group`. To train a run again beside an earlier one, add
`wandb.group=<new name>`: a rerun into a used folder stops, but only after Hydra has rewritten the
folder's `.hydra/config.yaml`.

## The runs

Figures 1, 2, 3, 5 and 6 draw the same 45 runs: 5 policies x 3 environments x seeds 0-2, 10,000
training steps each.

| in the report | in the configs |
|---|---|
| Prediction error, Disagreement, Novelty | `prederror`, `disagree`, `novelty` |
| Contact heuristic, Random | `contact`, `random` |
| Square, Square-teleport, Square-circle | `square`, `square_teleport`, `square_circle` |

They come from two sweeps, each launched from a tagged commit. A run is in
`eval_outputs/online/<group>/<policy>-<environment>_seed<k>/`. At the tags and in these folders,
`disagree` is `disagree_ensemble_p2e_lr` and `novelty` is `novelty_urlb`:

| runs | group | sweep tag | PR |
|---|---|---|---|
| seed 0 of square and square_circle (10) | `online-explorers-prior-work-forms` | `sweep/2026-12-07-prior-work-forms` | [#97] |
| the rest (35) | `online-explorers-long-plan-execution` | `sweep/2026-12-07-long-plan-execution` | [#108] |

- `conf/online/experiment/report.yaml` is one config for all 45. Composed for each run, it equals
  the run's own `.hydra/config.yaml` except for `wandb.group`, the `policy.name` of `disagree` and
  `novelty`, and, in the 10 runs of the first sweep, keys added to the code later, here at their
  defaults (`policy.execute_steps: 1`, `policy.recent_batch: 0`, the names of the environment's
  oracle goal files).
- The current training and evaluation code gives the same results, bit for bit, as the second
  sweep's tag in the runs we compared on one GPU. For the first sweep's own code, check out its
  tag.
- `square` and `square_teleport` start from the release. `square_circle` starts from step 10,000
  of a contact run, `online-explorers-10k-replay-default/contact-square_circle_seed0` (tag
  `sweep/2026-12-04-explorers-10k-replay-default`):

  ```bash
  python online_train.py +experiment=env_suite/adapting_10k policy=contact \
    environment=square_circle seed=0 ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift
  ```

## Train and evaluate

One run, into `eval_outputs/online/report/<policy>-<environment>_seed<k>/`:

```bash
python online_train.py +experiment=report policy=novelty environment=square seed=0 \
  ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift
# square_circle starts from the contact run instead:
#   C=online-explorers-10k-replay-default/contact-square_circle_seed0
#   ckpt_base_path=$PWD/eval_outputs/online/$C model_epoch=step10000

# MPC success of its 11 checkpoints on the oracle goals, beside the training or after it
python online_eval.py run_dir=$PWD/eval_outputs/online/report/novelty-square_seed0 \
  step=watch goal_set=oracle_short variant=oracle-short-goals
```

All 45 on Slurm, each job a training, its evals and a check of their files
(`launch/train-evals.sbatch`; its header has the options):

```bash
mkdir -p eval_outputs/logs
for arm in prederror disagree novelty contact random; do
  for env in square square_teleport square_circle; do
    for seed in 0 1 2; do
      sbatch --account=<account> --job-name=$arm-$env-s$seed \
        launch/train-evals.sbatch $arm $env $seed
    done
  done
done
```

## Draw

First make the figures' two inputs from the runs: the list of runs with their path statistics,
`results/path-stats/shortlist/<env>.json`, and the heatmaps' estimation error,
`results/score-map-accuracy/long-plan/square/all.json`.

```bash
run() {  # <policy> <environment> <seed>: its folder, as trained above
  echo eval_outputs/online/report/$1-$2_seed$3
  # the original runs: group online-explorers-prior-work-forms for seed 0 of square and
  # square_circle, online-explorers-long-plan-execution for the rest; there disagree is
  # disagree_ensemble_p2e_lr and novelty is novelty_urlb
}
for env in square square_teleport square_circle; do
  args=()
  for seed in 0 1 2; do  # <label>=<run>: readout.py colours by label
    args+=(prederror=$(run prederror $env $seed) novelty=$(run novelty $env $seed)
      disagree=$(run disagree $env $seed)
      contact=$(run contact $env $seed) random=$(run random $env $seed))
  done
  python analysis/readout.py pathstats results/path-stats/shortlist/$env.png "${args[@]}"
done
for env in square square_circle; do  # square_circle: for the heatmap section's text alone
  args=()
  for arm in prederror disagree novelty; do
    for seed in 0 1 2; do args+=($arm:$env=$(run $arm $env $seed)); done
  done
  python analysis/readout.py scoremap results/score-map-accuracy/long-plan/$env/all.png \
    "${args[@]}"
done
```

Then draw:

```bash
python analysis/paper/figures.py  # all five, to results/paper-figures/; or name some: paths success
```

Each figure is a pdf, a png and a json of the values it draws. `--data <dir>` reads the runs and
the inputs from another folder; `--out <dir>` writes elsewhere.

## Figures and tables

| in the report | draw | reads |
|---|---|---|
| Figure 1, agent and object paths | `figures.py paths` | seed 0's `trajectory/`, steps 9,001-10,000 |
| Figure 2, MPC success | `figures.py success` | `success/oracle-short-goals/step<k>.npz` of the 45 runs |
| Figure 3, teleports | `figures.py teleports` | the path statistics of square_teleport |
| Figure 4, DNS paths | see [below](#figure-4-dns-search) | `trajectory/` of the prediction-error runs on square_teleport, with CEM and with DNS |
| Figure 5, curiosity heatmaps | `figures.py scoremap` | `trajectory/` of the 9 curiosity runs on square; the estimation error |
| Figure 6, interaction statistics | `figures.py pathstats` | the path statistics |
| Table 1, DINO-WM | see [below](#table-1-dino-wm) | `success/` at step 2,000, seed 0 on square_circle |

Figure 5's `scoremap.json` also holds, under `checks`, numbers of the section on the heatmaps, per
policy, seed and probe window, e.g. how often CEM's best candidate beats the predicted heatmap's
best cell (`analysis/paper/heatmaps.py` defines them).

### Figure 4: DNS search

These runs repeat the three curiosity policies with dominated novelty search (DNS) in place of CEM
during exploration (`policy.cem.dns_k: 3`); everything else is as in the runs above, which are the
CEM side of the comparison. One run, into `eval_outputs/online/online-paper-dns/`:

```bash
python online_train.py +experiment=paper_dns/prederror environment=square_teleport seed=0 \
  ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift
```

- `paper_dns/` holds the configs, one per policy. `paper_dns_prior/` has the same policies on the
  first sweep's settings, for seed 0 of `square` and `square_circle`. Their sweep tags are
  `sweep/2026-12-19-online-paper-dns` and `sweep/2026-12-19-online-paper-dns-prior`.
- To compare the two searches goal by goal, evaluate every run on both the contact and the oracle
  goals. The first command expects the CEM runs in the original groups' folders:

  ```bash
  python -m analysis.dns_pairs eval_outputs/online eval_outputs/online/online-paper-dns dns.csv
  python -m analysis.dns_figure dns.csv dns.pdf
  ```
- The script that draws Figure 4's path panels is not included. `figures.py paths` draws the same
  kind of panel for the runs above.

### Table 1: DINO-WM

The DINO-WM row runs the same five policies on the released DINO-WM PushT model instead of
AdaJEPA's. The code supports it through two settings: `updater.microbatch`, which splits an update
into smaller batches to fit in memory (with a frozen encoder only), and the planner's `fast_dino`,
which runs the predictor in half precision. The sweep tags are `sweep/2026-12-20-paper-dino*`; the
launch commands are not included.

The JEPA row is the runs above: seed 0 on `square_circle` at step 2,000, on the oracle goals.

```bash
solved() {  # <success npz> ...: the goals each file solved, of 150
  python -c 'import sys, numpy as np
for f in sys.argv[1:]: print(int(np.load(f)["success"].sum()), f)' "$@"
}
P=eval_outputs/online/online-explorers-prior-work-forms
L=eval_outputs/online/online-explorers-long-plan-execution
for arm in prederror disagree_ensemble_p2e_lr novelty_urlb contact random; do  # the folders' names
  solved $P/$arm-square_circle_seed0/success/oracle-short-goals/step2000.npz  # 41 26 29 41 31
done
```

## Policy Variants (appendix)

Goals solved of 150 at step 10,000: the first three rows on the oracle goals
(`success/oracle-short-goals/`), the last on the contact goals.

| variant | runs | solved |
|---|---|---|
| the prediction-error head's batch always holds the 32 newest transitions | `prederror_recent_mix-<env>_seed{0,1,2}`, [#108] | means of 3 seeds on square, square_teleport, square_circle: 55.0, 48.0, 32.0; `prederror` 63.0, 51.3, 30.7 |
| the prediction-error head reads the next latent alone | `prederror_no_action-square_seed0`, [#97] | 58; `prederror` 52 |
| 20-step plans, executing 5 or 20 steps | `{prederror,disagree_ensemble_p2e_lr}_plan20_do{5,20}-square_seed0`, [#108] | prediction error 48, 36; disagreement 96, 84, and 91 with 5-step plans |
| evals planning 5, 10 or 20 steps | the 18 runs of [#97] (9 policies, square and square_circle, seed 0), evaluated in [#104], tag `sweep/2026-12-07-eval-objective-horizon` | on square: `contact` 88, 37, 14; `novelty` 83, 17, 9 |

```bash
O=success/oracle-short-goals/step10000.npz
solved $L/prederror_recent_mix-*_seed[012]/$O $L/prederror-*_seed[012]/$O $P/prederror-*_seed0/$O
solved $P/prederror_no_action-square_seed0/$O $P/disagree_ensemble_p2e_lr-square_seed0/$O
solved $L/{prederror,disagree_ensemble_p2e_lr}_plan20_do{5,20}-square_seed0/$O
solved $P/*_seed0/success/{latents,h10,h20}/step10000.npz  # planning 5, 10 and 20 model steps
```

To train a variant, and to score a run at a longer planning horizon (the second row's config is
`explorers_prior_work_forms/prederror_no_action`):

```bash
python online_train.py +experiment=explorers_long_plan_execution/prederror_plan20_do5 \
  environment=square seed=0 ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift
python online_eval.py run_dir=<run dir> step=10000 +experiment=eval_objective_horizon/h10
```

[#97]: https://github.com/stevolopolis/curiosity/pull/97
[#104]: https://github.com/stevolopolis/curiosity/pull/104
[#108]: https://github.com/stevolopolis/curiosity/pull/108
