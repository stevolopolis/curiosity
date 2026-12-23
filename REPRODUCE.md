# Reproducing the report

How to get each figure and table of the report *CurioJEPA: Enabling JEPA to Explore by Itself*
with this repo, and the numbers of its Policy Variants appendix. [EXPERIMENTS.md](EXPERIMENTS.md)
covers every other experiment.

- **Drawing needs no model and no GPU.** Every figure, and Table 1, is made from the runs' npz logs
  and configs and the environments' configs and goals in git. From the same logs, the commands
  below give the report's figures pixel for pixel, and the table's counts.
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
training steps each. Figure 4 and Table 1 compare some of them with runs that use another planner
or another world model; [Figure 4](#figure-4-dns-search) and [Table 1](#table-1-dino-wm) say how to
train those.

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

To train and evaluate a single run, into
`eval_outputs/online/report/<policy>-<environment>_seed<k>/`:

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

Or all 45 on Slurm (leave out any run you already trained), each job a training, its evals and a
check of their files (`launch/train-evals.sbatch`; its header has the options):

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

Draw once every run has finished. For Figures 1, 2, 3, 5 and 6, first make two inputs from the
runs: the list of runs with their path statistics, `results/path-stats/shortlist/<env>.json`, and
the heatmaps' estimation error, `results/score-map-accuracy/long-plan/square/all.json`.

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

Each of these five figures has a PDF, a PNG and a JSON of the values it draws.
`--data <dir>` reads the runs and inputs from another folder. `--out <dir>` writes elsewhere.
Figure 4 and Table 1 have scripts of their own, below.

## Figures and tables

| in the report | draw | reads |
|---|---|---|
| Figure 1, agent and object paths | `figures.py paths` | seed 0's `trajectory/`, steps 9,001-10,000 |
| Figure 2, MPC success | `figures.py success` | `success/oracle-short-goals/step<k>.npz` of the 45 runs |
| Figure 3, teleports | `figures.py teleports` | the path statistics of square_teleport |
| [Figure 4](#figure-4-dns-search), DNS paths | `python -m analysis.paper.dns_paths` | `trajectory/` of the prediction-error runs on square_teleport, with CEM and with DNS |
| Figure 5, curiosity heatmaps | `figures.py scoremap` | `trajectory/` of the 9 curiosity runs on square; the estimation error |
| Figure 6, interaction statistics | `figures.py pathstats` | the path statistics |
| [Table 1](#table-1-dino-wm), DINO-WM | `python -m analysis.paper.dino_table` | `success/` at step 2,000, seed 0 on square_circle, with AdaJEPA's model and with DINO-WM |

Figure 5's `scoremap.json` also holds, under `checks`, numbers of the section on the heatmaps, per
policy, seed and probe window, e.g. how often CEM's best candidate beats the predicted heatmap's
best cell (`analysis/paper/heatmaps.py` defines them).

### Figure 4: DNS search

Figure 4 compares two planners for prediction-error exploration on square_teleport: CEM, as in the
runs above, and dominated novelty search (DNS). It draws seeds 0–2 of each.

Train and evaluate the DNS side from the same release as the CEM runs. DNS changes exploration alone
(`policy.cem.dns_k=3`); the evaluation still uses CEM.

```bash
for seed in 0 1 2; do
  python online_train.py +experiment=paper_dns/prederror environment=square_teleport \
    seed="$seed" ckpt_base_path="$PWD/checkpoints/pushobj_shape_shift"
  run="$PWD/eval_outputs/online/online-paper-dns/prederror-square_teleport_seed$seed"
  python online_eval.py run_dir="$run" step=10000 goal_set=oracle_short variant=oracle-short-goals
done
```

Then draw the figure from the two groups' folders:

```bash
python -m pip install reportlab==4.4.3  # only for this PDF
root=eval_outputs/online
python -m analysis.paper.dns_paths "$root/report" "$root/online-paper-dns" --oracle
```

- `results/paper-figures/dns-prediction-error-paths.pdf` shows online steps 9,001–10,000.
  Paths break at teleports. Contact counts all 5,000 simulator steps per panel.
- The accompanying JSON gives the contact percentages by seed and their means. With `--oracle`
  it also recounts the 10,000-step MPC successes from the final states. Omit it to draw from
  just the training configs and the two trajectory files per run.

The original logs are in the groups `online-explorers-long-plan-execution` (CEM) and `paper-dns`
(DNS). The figure uses `sweep/2026-12-19-online-paper-dns`. The other DNS config family,
`paper_dns_prior`, uses the first sweep's settings for seed 0 of square and square_circle
(`sweep/2026-12-19-online-paper-dns-prior`). The separate `analysis.dns_pairs` and
`analysis.dns_figure` commands compare success across checkpoints and require both goal sets.

### Table 1: DINO-WM

Table 1 runs the same five policies with the DINO-WM PushT model in place of AdaJEPA's, and counts
the oracle goals solved (of 150) on square_circle, seed 0, step 2,000. The script checks the main
training settings, the evaluation settings, the episode seeds and the goal pairs. It scores the
last simulator state of each episode and checks it against the saved outcome.

#### Training the DINO-WM row

Download `outputs.zip` from the [DINO-WM checkpoints][dino-release] and unpack it here.
Use the released PushT weights with the pixel decoder disabled in a separate config.
The encoder loads DINOv2 ViT-S/14 through Torch Hub. Allow that download or use a populated
`TORCH_HOME`.

```bash
python - <<'PY'
import hashlib
from pathlib import Path
import yaml

src = Path("outputs/pusht")
dst = Path("checkpoints/dino-pusht")
weights = src / "checkpoints/model_latest.pth"
expected = "e909f0cec958fc0b49a79f2e85730ae6b5f83dee61a224705f91883eb3bb74c5"
if hashlib.sha256(weights.read_bytes()).hexdigest() != expected:
    raise ValueError("Unexpected DINO-WM PushT checkpoint")
cfg = yaml.safe_load((src / "hydra.yaml").read_text())
cfg["has_decoder"] = cfg["model"]["train_decoder"] = False
dst.mkdir(parents=True)
(dst / "checkpoints").mkdir()
(dst / "checkpoints/model_latest.pth").symlink_to(weights.resolve())
(dst / "hydra.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
```

First train a separate DINO-WM contact model for 10,000 steps. All five policies start from
that same checkpoint, including the contact row. Each update processes four windows at a time
with the encoder frozen. Run these commands in Bash with fresh output folders.

```bash
set -e
export NVIDIA_TF32_OVERRIDE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SDL_VIDEODRIVER=dummy
D="$PWD/eval_outputs/online/paper-dino"
start="$D/start-square_circle_seed0"
python online_train.py policy=contact environment=square_circle +experiment=env_suite/adapting_10k \
  seed=0 ckpt_base_path="$PWD/checkpoints/dino-pusht" +updater.microbatch=4 \
  wandb.group=paper-dino-start hydra.run.dir="$start"

for arm in prederror disagree novelty contact random; do
  run="$D/$arm-square_circle_seed0"
  extra=(record_trajectory=false probe.rows=0)
  case "$arm" in
    novelty) extra=() ;;
    prederror|disagree) extra+=(+policy.cem.fast_dino=true) ;;
  esac
  python online_train.py +experiment=explorers_prior_work_forms/"$arm" environment=square_circle \
    seed=0 ckpt_base_path="$start" model_epoch=step10000 +updater.microbatch=4 \
    wandb.group=paper-dino hydra.run.dir="$run" steps=2000 "${extra[@]}"
  python online_eval.py run_dir="$run" step=2000 goal_set=oracle_short variant=fast-oracle \
    +planner.sub_planner.fast_dino=true
done
```

The original novelty run kept diagnostic maps and used full precision for exploration.
We read its 2,000-step checkpoint from a 10,000-step run. The commands stop there for every
policy. Prediction error and disagreement used the accelerated planner during exploration.
All five DINO-WM evaluations used it with the same CEM budget and seed 100 as JEPA. It uses
FP16 predictor inference and frame-causal attention.

| phase | original sweep tag |
|---|---|
| contact start | `sweep/2026-12-05-dino-wm-contact-5k` (10,000 steps for this start) |
| novelty training | `sweep/2026-12-20-paper-dino-prior` |
| other four trainings | `sweep/2026-12-20-paper-dino-fast-prior` |
| short oracle evaluation | `sweep/2026-12-20-paper-dino-fast-latest` |

#### Making the table

```bash
root=eval_outputs/online
python -m analysis.paper.dino_table "$root/report" "$root/paper-dino" --other-seeds "$root/report"
```

- `results/paper-figures/dino-table.tex` is the table body (requires `booktabs`).
  `dino-table.json` gives counts and GPU types. This script and Figure 4's both accept
  `--out <dir>`.
- Omit `--other-seeds` if you only need Table 1. It adds Figure 2's JEPA percentages over
  seeds 0–2 to the JSON. For the original logs, use `online-explorers-prior-work-forms` for
  JEPA seed 0 and `online-explorers-long-plan-execution` for the other seeds.

[dino-release]: https://github.com/gaoyuezhou/dino_wm#pre-trained-model-checkpoints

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
solved() {  # <success npz> ...: the goals each file solved, of 150
  python -c 'import sys, numpy as np
for f in sys.argv[1:]: print(int(np.load(f)["success"].sum()), f)' "$@"
}
P=eval_outputs/online/online-explorers-prior-work-forms
L=eval_outputs/online/online-explorers-long-plan-execution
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
