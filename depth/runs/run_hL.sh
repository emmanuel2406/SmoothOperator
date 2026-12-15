#!/bin/zsh
# Deep Gaussian hierarchies (hierL_cond.py): binary branching, 128 points per class, gap ratio 3, 32 dimensions,
# float64 distances, events predictor only. Usage: [M=points per class] [RATIO=gap ratio, 3] [KAPPA="0.5 1"] [N=512] [PRED=events] [SUF=tag suffix] run_hL.sh LEVELS SEED [SEED ...]. One run at a time, each under
# mem_watch.sh at 9.5 GB. Resumable: finished outputs are skipped.
cd "$(dirname "$0")/.."            # run from depth/
PY=.venv/bin/python; L=$1; shift; M=${M:-128}; R=${RATIO:-3}; KP=(${=KAPPA:-0.5 1})
log() { echo "=== $1 $(date)" >> out/queue_hL.log; }
while [ -f out/HOLD ]; do sleep 20; done                  # a desk job (queue_r1.sh) holds the machine
if pgrep -f "bin/python[0-9.]* +(jac_tail|fmnist_net|fmnist_cond|copy_onset|mem_check|sd_onset|sd_eval|hier_cond|hier4_cond|hierL_cond)\.py" > /dev/null; then
  log "another heavy job is running, not starting"; exit 1
fi
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
for s in "$@"; do
  tag=hierL${L}_b2M${M}_ratio${R}_d32_s$s${SUF:-}
  [ -f out/$tag.json ] && continue
  log "$tag start"
  runs/mem_watch.sh 9.5 out/$tag.log $PY hierL_cond.py --levels $L --M $M --ratio $R --seed $s --fp64 --predictors ${PRED:-events} --dense ${DENSE:-0} --n ${N:-512} --kappa $KP --tag $tag; rc=$?
  log "$tag exit $rc"; (( rc != 0 )) && exit $rc
done
log "levels $L M $M ratio $R seeds $* done"
