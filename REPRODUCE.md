# Reproducing the report

The commands behind every figure and table of the report *CurioJEPA: Enabling JEPA to Explore by
Itself*. For every other experiment, see [EXPERIMENTS.md](EXPERIMENTS.md).

| In the report | Runs it needs | Drawn in |
|---|---|---|
| Figure 1, agent and object paths | the 45 main runs (it shows seed 0) | [Step 3](#step-3-draw-figures-1-2-3-5-and-6) |
| Figure 2, planning success | the 45 main runs | [Step 3](#step-3-draw-figures-1-2-3-5-and-6) |
| Figure 3, teleports | the 45 main runs (`square_teleport`) | [Step 3](#step-3-draw-figures-1-2-3-5-and-6) |
| Figure 4, paths with another planner | main runs, and 3 more | [Figure 4](#figure-4-dns-search) |
| Figure 5, curiosity heatmaps | the 45 main runs (curiosity policies on `square`) | [Step 3](#step-3-draw-figures-1-2-3-5-and-6) |
| Figure 6, interaction statistics | the 45 main runs | [Step 3](#step-3-draw-figures-1-2-3-5-and-6) |
| Table 1, DINO-WM | main runs, and 6 more | [Table 1](#table-1-dino-wm) |
| Policy Variants (appendix) | main runs, and more | [Policy variants](#policy-variants-appendix) |

## Before you start

- **Setup:** follow [Installation](README.md#installation) in the README, with the pretrained model
  in `checkpoints/pushobj_shape_shift`. Run every command from the repo root.
- **Our run logs are not included**, as they are too large for git. Train the runs first, then draw.
  Drawing needs no GPU.
- **Logging:** training logs to Weights & Biases. Run `wandb login` first, or turn it off with
  `export WANDB_MODE=disabled`.
- **Cost of the 45 main runs:** about 120 GPU-hours of training, plus the evaluations, and 100 GB of
  disk. One run took 0.5 to 1.3 hours with `contact` or `random`, 2 to 3.5 with `prederror` or
  `novelty`, and 4 to 7 with `disagree`, on an L40S, A100 or H200.
- **Expect the same trends, not the same numbers.** GPU training is not deterministic, and one
  checkpoint can score differently on two GPU types: one of ours solved 92 of 150 goals on an H200
  and 88 on an L40S. Compare means over seeds.

The main runs are 5 policies x 3 environments x seeds 0 to 2, at 10,000 training steps each:

| In the report | In the code |
|---|---|
| Prediction error, Disagreement, Novelty | `prederror`, `disagree`, `novelty` |
| Contact heuristic, Random | `contact`, `random` |
| Square, Square-teleport, Square-circle | `square`, `square_teleport`, `square_circle` |

## Step 1: Train the starting model for `square_circle`

`square` and `square_teleport` start from the pretrained model. `square_circle` starts from that
model after 10,000 steps of the contact heuristic, so train this run first:

```bash
python online_train.py +experiment=env_suite/adapting_10k policy=contact \
  environment=square_circle seed=0 ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift
```

## Step 2: Train and evaluate the main runs

On Slurm, submit one job per run. Each job trains the run, scores its 11 checkpoints and checks the
score files. `launch/train-evals.sbatch` names our cluster's GPU types in its `--constraint` line,
so change that line to match yours.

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

Without Slurm, train and evaluate one run at a time:

```bash
python online_train.py +experiment=report policy=novelty environment=square seed=0 \
  ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift
# for square_circle, start from step 1's model instead:
#   C=online-explorers-10k-replay-default/contact-square_circle_seed0
#   ckpt_base_path=$PWD/eval_outputs/online/$C model_epoch=step10000

python online_eval.py run_dir=$PWD/eval_outputs/online/report/novelty-square_seed0 \
  step=watch goal_set=oracle_short variant=oracle-short-goals
```

Runs are saved in `eval_outputs/online/report/<policy>-<environment>_seed<k>/`. To repeat one,
delete its folder first.

## Step 3: Draw Figures 1, 2, 3, 5 and 6

Once every run has finished, compute two inputs: statistics of the paths, and how far each policy's
predicted heatmap is from the true one (Figure 5b; a heatmap gives the curiosity score across the
arena). Keep the output paths, as `figures.py` reads them:

```bash
run() {  # <policy> <environment> <seed>: its folder, as trained above
  echo eval_outputs/online/report/$1-$2_seed$3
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

Then draw the figures, each as a PDF, a PNG and a JSON of its values, into `results/paper-figures/`:

```bash
python analysis/paper/figures.py  # or name some: paths success teleports scoremap pathstats
```

- The names are, in order, Figures 1, 2, 3, 5 and 6.
- `--data <dir>` reads the runs and statistics from another folder. `--out <dir>` writes elsewhere.
- `scoremap.json` also holds the other numbers of the section on the heatmaps, under `checks`.

## Figure 4: DNS search

Figure 4 shows the paths of prediction-error exploration on `square_teleport` with two planners:
CEM, as in the main runs, and dominated novelty search (DNS). First train and evaluate the three DNS
runs. The evaluation still plans with CEM.

```bash
for seed in 0 1 2; do
  python online_train.py +experiment=paper_dns/prederror environment=square_teleport \
    seed="$seed" ckpt_base_path="$PWD/checkpoints/pushobj_shape_shift"
  run="$PWD/eval_outputs/online/online-paper-dns/prederror-square_teleport_seed$seed"
  python online_eval.py run_dir="$run" step=10000 goal_set=oracle_short variant=oracle-short-goals
done
```

Then draw:

```bash
python -m pip install reportlab==4.4.3  # only for this PDF
root=eval_outputs/online
python -m analysis.paper.dns_paths "$root/report" "$root/online-paper-dns" --oracle
```

- The figure is `results/paper-figures/dns-prediction-error-paths.pdf`, with its contact percentages
  in a JSON beside it.
- `--oracle` also counts the goals solved at step 10,000. Without it, the script needs no
  evaluation.

## Table 1: DINO-WM

Table 1 repeats the five policies on `square_circle` with the DINO-WM PushT model in place of
AdaJEPA's, and counts the goals solved (of 150) at step 2,000, with seed 0.

### Prepare the DINO-WM model

Download `outputs.zip` from the [DINO-WM checkpoints][dino-release] and unpack it in the repo root.
This makes a copy of its PushT model without the image decoder:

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

### Train and evaluate the DINO-WM runs

As with AdaJEPA's model, first train a starting model for 10,000 steps with the contact heuristic.
All five policies start from it. Run in Bash:

```bash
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

- `updater.microbatch=4` splits each update into batches of four, to fit in GPU memory.
- `fast_dino` runs the predictor in half precision. Our `novelty` run explored in full precision,
  and so does this one.

### Make the table

```bash
root=eval_outputs/online
python -m analysis.paper.dino_table "$root/report" "$root/paper-dino" --other-seeds "$root/report"
```

- This writes the table, `dino-table.tex`, and its counts, `dino-table.json`, to
  `results/paper-figures/`.
- `--other-seeds` adds the AdaJEPA success rates over three seeds that the note under Table 1 gives.
  You can leave it out.

## Policy variants (appendix)

Goals solved (of 150) at step 10,000. The first three rows use the oracle goals, as the figures do.
The last uses the contact goals, taken from scripted contact play ([the
difference](docs/environments.md#goal-and-held-out-files)).

| Variant | Runs | Solved |
|---|---|---|
| The prediction-error head always trains on the 32 newest transitions | `prederror_recent_mix`, 3 environments x 3 seeds | on `square`, `square_teleport`, `square_circle`: 55.0, 48.0, 32.0; without it 63.0, 51.3, 30.7 |
| The prediction-error head does not see the action | `prederror_no_action`, `square`, seed 0 | 58; with it 52 |
| 20-step plans, executing 5 or 20 steps | `prederror_plan20_do{5,20}`, `disagree_plan20_do{5,20}`, `square`, seed 0 | prediction error 48, 36; disagreement 96, 84, and 91 with 5-step plans |
| Evaluation with plans of 5, 10 or 20 steps | the policies of `explorers_prior_work_forms`, `square`, seed 0 | `contact` 88, 37, 14; `novelty` 83, 17, 9 |

Train and evaluate a variant with its config. `prederror_no_action` is in
`explorers_prior_work_forms/`, the other two in `explorers_long_plan_execution/`. In
`square_circle`, start from step 1's model, as in step 2:

```bash
python online_train.py +experiment=explorers_long_plan_execution/prederror_plan20_do5 \
  environment=square seed=0 ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift
RUN=$PWD/eval_outputs/online/online-explorers-long-plan-execution/prederror_plan20_do5-square_seed0
python online_eval.py run_dir=$RUN step=10000 goal_set=oracle_short variant=oracle-short-goals
```

For the last row, evaluate a main run three times:

```bash
RUN=$PWD/eval_outputs/online/report/contact-square_seed0  # or novelty-square_seed0
python online_eval.py run_dir=$RUN step=10000  # plans of 5 steps
python online_eval.py run_dir=$RUN step=10000 +experiment=eval_objective_horizon/h10
python online_eval.py run_dir=$RUN step=10000 +experiment=eval_objective_horizon/h20
```

Count the goals that each evaluation solved:

```bash
solved() {  # <success npz> ...
  python -c 'import sys, numpy as np
for f in sys.argv[1:]: print(int(np.load(f)["success"].sum()), f)' "$@"
}
solved $RUN/success/step10000.npz $RUN/success/*/step10000.npz
```

## The original runs

The report's figures come from several batches of runs (sweeps), each launched from a tagged commit.
From their logs, the commands above draw the report's figures pixel for pixel.

| Runs | Folder in `eval_outputs/online/` | Sweep tag | PR |
|---|---|---|---|
| main runs, seed 0 of `square` and `square_circle` (10) | `online-explorers-prior-work-forms` | `sweep/2026-12-07-prior-work-forms` | [#97] |
| the other main runs (35) | `online-explorers-long-plan-execution` | `sweep/2026-12-07-long-plan-execution` | [#108] |
| starting model of `square_circle` | `online-explorers-10k-replay-default` | `sweep/2026-12-04-explorers-10k-replay-default` | [#55] |
| Figure 4, DNS | `paper-dns` | `sweep/2026-12-19-online-paper-dns` | [#120] |
| Table 1, starting model | | `sweep/2026-12-05-dino-wm-contact-5k` (this one ran 10,000 steps) | [#123] |
| Table 1, `novelty` | `paper-dino` | `sweep/2026-12-20-paper-dino-prior` | [#123] |
| Table 1, the other policies | `paper-dino` | `sweep/2026-12-20-paper-dino-fast-prior` | [#123] |
| Table 1, evaluation | `paper-dino` | `sweep/2026-12-20-paper-dino-fast-latest` | [#124] |
| Policy variants, longer evaluation plans | `online-explorers-prior-work-forms` | `sweep/2026-12-07-eval-objective-horizon` | [#104] |

- **Old names:** in these folders and at these tags, `disagree` is called `disagree_ensemble_p2e_lr`
  and `novelty` is called `novelty_urlb`.
- **Same settings:** `conf/online/experiment/report.yaml` gives the settings of all 45 main runs. It
  differs from their saved configs only in names and in options added later, which are at their
  defaults.
- **Same results:** the current code trained and evaluated bit for bit like the second sweep's tag,
  in the runs we compared on one GPU.

[dino-release]: https://github.com/gaoyuezhou/dino_wm#pre-trained-model-checkpoints
[#55]: https://github.com/stevolopolis/curiosity/pull/55
[#97]: https://github.com/stevolopolis/curiosity/pull/97
[#104]: https://github.com/stevolopolis/curiosity/pull/104
[#108]: https://github.com/stevolopolis/curiosity/pull/108
[#120]: https://github.com/stevolopolis/curiosity/pull/120
[#123]: https://github.com/stevolopolis/curiosity/pull/123
[#124]: https://github.com/stevolopolis/curiosity/pull/124
