#!/bin/zsh
# Four-level Gaussian hierarchies (hier4_cond.py), queued after the F9 trained-net queue (run_f9c.sh).
# 2 super-groups x 2 groups x 2 classes x 128 points in 32 dimensions, gap ratio 3 (gaps 1 : 3 : 9 : 27), three seeds.
# One at a time, each under mem_watch.sh at 9.5 GB. Resumable: finished outputs are skipped.
cd "$(dirname "$0")/.."            # run from depth/
PY=.venv/bin/python
log() { echo "=== $1 $(date)" >> out/queue_h4.log; }
run() {
  tag=$1; shift; log "$tag start"
  runs/mem_watch.sh 9.5 out/$tag.log "$@"; rc=$?; log "$tag exit $rc"
  (( rc != 0 )) && { log "h4 stopped"; exit $rc; }
}

log "h4 waiting for the F9 queue"
while pgrep -f run_f9c.sh > /dev/null; do sleep 120; done
sleep 30
if pgrep -f "jac_tail.py|fmnist_net.py|copy_onset.py|mem_check.py|sd_onset.py|sd_eval.py|hier_cond.py" > /dev/null; then
  log "another heavy job is running, not starting"; exit 1
fi
log "h4 start"

export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
for s in 0 1 2; do
  tag=hier4_S2G2C2M128_ratio3_d32_s$s
  [ -f out/$tag.json ] || run $tag $PY hier4_cond.py --ratio 3 --d 32 --seed $s --tag $tag
done
log "h4 ALL DONE"
