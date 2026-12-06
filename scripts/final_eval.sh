#!/bin/bash
#SBATCH --account=torch_pr_1314_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search-analysis/scripts/%x-%j.out
# usage: sbatch -J <name> final_eval.sh <run name, e.g. prederror-square> <training job id>
#   env BASE=<runs dir> TAG='<tag (commit)>' OUT=<analysis dir> override the standard runs' (tuning runs:
#   BASE=/scratch/hx2707/CVCourse/runs/prederror-contact-head-tuning, their tag, their own OUT).
# One standard run: its late clip 9901-10000 (prederror: also the iteration view), the step-10000
# eval's latent sidecar (kept if already written), and the eval GIF with the four plots.
set -euo pipefail
NAME=$1; JOB=$2; POL=${NAME%%-*}
cd /scratch/hx2707/CVCourse/curiosity-exploration-videos
export SDL_VIDEODRIVER=dummy TORCH_HOME=/scratch/hx2707/.cache/torch
PY=/scratch/hx2707/envs/curiosity-cpu/bin/python
BASE=${BASE:-/scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search}
RUN=$BASE/${NAME}_seed0
A=${OUT:-/scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search-analysis}
EV=$RUN/success/recorded/step10000.npz
LAT=$A/latents/${NAME}_seed0_step10000.npz
GOALS=3,4,5,27,47,100,104,113,134,145
H=$(git rev-parse --short HEAD)
TAG=${TAG:-sweep/2026-12-05-fresh-explorers-standard (54993db)}
SRC="tag $TAG, job $JOB; renderer $H"
mkdir -p $A/clips $A/eval $A/latents
clip() {  # the late clips, one after the other, beside the sidecar
  OMP_NUM_THREADS=2 $PY analysis/readout.py video $A/clips/${NAME}_seed0_cem_steps9901-10000.gif \
    $RUN=$POL --cem --chart contact --steps 9901-10000 --stride 1 --fps 5 --source "$SRC" \
    > $A/clips/${NAME}_seed0_cem_steps9901-10000.log 2>&1
  if [[ $POL == prederror* ]]; then
    OMP_NUM_THREADS=2 $PY analysis/readout.py video $A/clips/${NAME}_seed0_iter_steps9901-10000.gif \
      $RUN=$POL --iterations --steps 9901-10000 --fps 5 --source "$SRC" \
      > $A/clips/${NAME}_seed0_iter_steps9901-10000.log 2>&1
  fi
}
clip & c=$!
if [ ! -f $LAT ]; then
  OMP_NUM_THREADS=6 $PY analysis/eval_latents.py $RUN $EV $GOALS $LAT --device cpu 2>&1 \
    | grep -E "^goal|^wrote|Error" | tee ${LAT%.npz}.log
fi
OMP_NUM_THREADS=6 $PY analysis/readout.py video $A/eval/${NAME}_seed0_eval_step10000.gif $EV=$POL \
  --goal --cem --chart distance --goals $GOALS --latents $LAT --stride 1 --fps 5 --source "$SRC" \
  > $A/eval/${NAME}_seed0_eval_step10000.log 2>&1
wait $c
tail -qn1 $A/eval/${NAME}_seed0_eval_step10000.log $A/clips/${NAME}_seed0_*steps9901-10000.log
