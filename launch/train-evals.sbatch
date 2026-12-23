#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200|a100|l40s
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=eval_outputs/logs/%x-%j.out
# One run of the report (conf/online/experiment/report.yaml) on one GPU: the training into
# eval_outputs/online/report/<arm>-<env>_seed<seed>/, the success evals of its 11 checkpoints, and
# a check of every success file. The first goal set's evals run beside the training, as each
# checkpoint is saved, the next one's after it (two beside it do not fit an L40S's 46 GB).
#
# usage, from the repo root with environment.yaml's env active:
#   mkdir -p eval_outputs/logs
#   sbatch --account=<account> launch/train-evals.sbatch <arm> <env> <seed> [hydra override ...]
#   arm: prederror | disagree_ensemble_p2e_lr | novelty_urlb | contact | random
#   env: square | square_teleport | square_circle
# The job runs the checkout it is submitted from: leave that on the launch's commit until it ends.
# --constraint names the NYU Torch GPUs the env's torch has kernels for, --time covers the slowest
# arm (contact and random take 6 h at most); sbatch options override both. Environment variables:
#   RELEASE    the released model's dir (checkpoints/pushobj_shape_shift)
#   CONTACT    square_circle's start, a contact run with its checkpoint at step 10000
#              (eval_outputs/online/online-explorers-10k-replay-default/contact-square_circle_seed0)
#   GOAL_SETS  the goal sets scored ("contact oracle_short"; the report's figures read the second)
set -u
ARM=$1 ENVIRONMENT=$2 SEED=$3
shift 3
cd "$SLURM_SUBMIT_DIR" || exit 1
ONLINE=$PWD/eval_outputs/online
RUN=$ONLINE/report/$ARM-${ENVIRONMENT}_seed$SEED
START=(ckpt_base_path="$(realpath "${RELEASE:-checkpoints/pushobj_shape_shift}")")
if [ "$ENVIRONMENT" = square_circle ]; then
  CONTACT=${CONTACT:-$ONLINE/online-explorers-10k-replay-default/contact-square_circle_seed0}
  START=(ckpt_base_path="$(realpath "$CONTACT")" model_epoch=step10000)
fi
GOAL_SETS=${GOAL_SETS:-contact oracle_short}
export OMP_NUM_THREADS=4 SDL_VIDEODRIVER=dummy  # the other CPUs run the true heatmaps' env copies
echo "commit=$(git rev-parse HEAD) run=$RUN start=[${START[*]}] goal_sets=[$GOAL_SETS]" \
  "overrides=[$*] gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) $(date '+%F %T %Z')"
[ ! -e "$RUN" ] || { echo "$RUN exists: remove it or change the seed"; exit 1; }

_score() {  # <goal set>: its evals, until the run is done and every checkpoint is scored
  local args=()
  [ "$1" = contact ] || args=(goal_set="$1" variant="${1//_/-}-goals")
  for _ in 1 2 3 4 5; do  # again if it fails, e.g. out of memory as the training starts
    python online_eval.py run_dir="$RUN" step=watch "${args[@]}" && return
    sleep 60
  done
  return 1
}

python online_train.py +experiment=report policy="$ARM" environment="$ENVIRONMENT" seed="$SEED" \
  "${START[@]}" "$@" &
TRAIN=$!
until [ -f "$RUN/.hydra/config.yaml" ] || ! kill -0 $TRAIN 2>/dev/null; do sleep 10; done
(for g in $GOAL_SETS; do _score "$g" || exit 1; done) &  # the evals read the run's config
EVALS=$!
wait $TRAIN || { echo "training failed $(date '+%F %T %Z')"; exit 1; }  # Slurm then ends the evals
wait $EVALS || { echo "evals failed $(date '+%F %T %Z')"; exit 1; }
python launch/check_success.py "$RUN" $GOAL_SETS && echo "done $(date '+%F %T %Z')"
