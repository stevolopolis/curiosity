#!/bin/bash
# Early and middle window clips for the 4 standard runs, renderer at the worktree's HEAD.
set -euo pipefail
cd /scratch/hx2707/CVCourse/curiosity-exploration-videos
export OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
PY=/scratch/hx2707/envs/curiosity-cpu/bin/python
B=/scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search
OUT=/scratch/hx2707/CVCourse/runs/fresh-explorers-cem-search-analysis/clips
H=$(git rev-parse --short HEAD)
mkdir -p $OUT
declare -A JOB=([prederror-square]=25763611 [prederror-square_circle]=25763612 [contact-square]=25763613 [contact-square_circle]=25763614)
jobs=(); fail_early=0
for name in prederror-square prederror-square_circle contact-square contact-square_circle; do
  pol=${name%%-*}
  for w in 101-200 4901-5000; do
    src="tag sweep/2026-12-05-fresh-explorers-standard (54993db), job ${JOB[$name]}; renderer $H"
    $PY analysis/readout.py video $OUT/${name}_seed0_cem_steps$w.gif $B/${name}_seed0=$pol --cem --chart contact --steps $w --stride 1 --fps 5 --source "$src" > $OUT/${name}_seed0_cem_steps$w.log 2>&1 &
    jobs+=($!)
    if [ $pol = prederror ]; then
      $PY analysis/readout.py video $OUT/${name}_seed0_iter_steps$w.gif $B/${name}_seed0=$pol --iterations --steps $w --fps 5 --source "$src" > $OUT/${name}_seed0_iter_steps$w.log 2>&1 &
      jobs+=($!)
    fi
    # at most 2 renders at a time
    while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n || fail_early=1; done
  done
done
wait; fail=$fail_early; bad=$(grep -L ": frames 0-" $OUT/*.log || true); [ -n "$bad" ] && { echo "FAILED: $bad"; fail=1; }
tail -qn1 $OUT/*.log; exit $fail
