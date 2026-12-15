#!/bin/zsh
# Corollaries 15.2 and 15.3 on the F9 seed nets. For gen100s1 now and gen100s2 once run_f9.sh has its F8 tails: F8 tails
# at the 4 default onsets (gen100s1 only), the fine grid of 5 onsets into jac_fine.json, and the 4-draw copy onset test
# into copy_onset.json. CPU. Resumable: jac_tail.py and copy_onset.py skip nets already in their output.
cd "$(dirname "$0")/.."            # run from depth/
export OMP_NUM_THREADS=3
PY=.venv/bin/python
log() { echo "=== $1 $(date)" >> out/queue_f9b.log; }
log "f9b start"
if grep -q "jac f9 start" out/queue_f9.log 2>/dev/null; then
  until grep -q "jac f9 exit" out/queue_f9.log; do sleep 120; done
else
  log "jac_tail gen100s1"; $PY jac_tail.py gen100s1 >> out/jac_tail.log 2>&1; log "jac_tail gen100s1 exit $?"
fi
for s in 1 2; do
  nm=gen100s$s
  [ $s = 2 ] && until grep -q "jac f9 exit" out/queue_f9.log 2>/dev/null; do sleep 120; done
  log "fine $nm"; JAC_R0W=0.0015,0.002,0.0045,0.007,0.012 JAC_OUT=jac_fine $PY jac_tail.py $nm >> out/jac_fine3.log 2>&1
  log "fine $nm exit $?"
  log "copy_onset $nm"; $PY copy_onset.py $nm >> out/copy_onset3.log 2>&1; log "copy_onset $nm exit $?"
done
log "f9b ALL DONE"
