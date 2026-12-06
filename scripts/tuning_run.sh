#!/bin/bash
#SBATCH --account=torch_pr_1314_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/hx2707/CVCourse/runs/prederror-contact-head-tuning-analysis/scripts/%x-%j.out
# usage: sbatch -J <name> tuning_run.sh <run name, e.g. prederror_contact_headboth-square> <training job id>
# One tuning run: early and middle clips (101-200, 4901-5000; cem view and iteration view), then
# final_eval.sh (late clips, latent sidecar, eval GIF). Env BASE, TAG, OUT override the tuning runs'.
set -euo pipefail
NAME=$1; JOB=$2; POL=${NAME%%-*}
cd /scratch/hx2707/CVCourse/curiosity-exploration-videos
export SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=2
PY=/scratch/hx2707/envs/curiosity-cpu/bin/python
export BASE=${BASE:-/scratch/hx2707/CVCourse/runs/prederror-contact-head-tuning}
export TAG=${TAG:-"sweep/2026-12-05-prederror-contact-head (a84b5c5)"}
export OUT=${OUT:-/scratch/hx2707/CVCourse/runs/prederror-contact-head-tuning-analysis}
RUN=$BASE/${NAME}_seed0; C=$OUT/clips
SRC="tag $TAG, job $JOB; renderer $(git rev-parse --short HEAD)"
mkdir -p $C
for w in 101-200 4901-5000; do
  $PY analysis/readout.py video $C/${NAME}_seed0_cem_steps$w.gif $RUN=$POL --cem --chart contact \
    --steps $w --stride 1 --fps 5 --source "$SRC" > $C/${NAME}_seed0_cem_steps$w.log 2>&1 &
  $PY analysis/readout.py video $C/${NAME}_seed0_iter_steps$w.gif $RUN=$POL --iterations \
    --steps $w --fps 5 --source "$SRC" > $C/${NAME}_seed0_iter_steps$w.log 2>&1 &
done
wait
bash /scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search-analysis/scripts/final_eval.sh $NAME $JOB
bad=$(grep -L ": frames 0-" $C/${NAME}_seed0_*.log $OUT/eval/${NAME}_seed0_*.log || true)
[ -z "$bad" ] || { echo "FAILED: $bad"; exit 1; }
tail -qn1 $C/${NAME}_seed0_*steps{101-200,4901-5000}.log
