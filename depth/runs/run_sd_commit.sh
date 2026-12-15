#!/bin/zsh
# Commit levels for the Stable Diffusion row (PLAN.md E1), run alone under the 10 GB limit. mem_watch.sh kills any step
# whose footprint passes 9.5 GB. 1. Prompt switching on dragon x donkey, which has no level, and on cat x dog as a check
# of my 25-step setup against the team's 2.12. 2. The commit levels. 3. Prompt switching on labrador x poodle and
# helicopter x cat. 4. The commit levels again. Resumable per pair and seed.
cd "$(dirname "$0")/.."            # run from depth/
PY=.venv/bin/python
SEEDS=(${=SEEDS:-0 1 2 3 4 5 6 7})
log() { echo "=== $1 $(date)" >> out/queue_sd.log; }
run() {
  tag=$1; shift; log "$tag start"
  runs/mem_watch.sh 9.5 out/$tag.log "$@"; rc=$?; log "$tag exit $rc"
  (( rc != 0 )) && { log "sdc stopped"; exit $rc; }
}
switch() {  # sd_onset.py exits 5 after non-finite latents; a fresh process resumes from the finished seeds
  tag=$1; shift
  for try in {1..40}; do
    log "$tag start"
    runs/mem_watch.sh 9.5 out/$tag.log $PY sd_onset.py --mode switch --pairs "$@" --seeds $SEEDS; rc=$?; log "$tag exit $rc"
    (( rc == 5 )) || break
  done
  (( rc != 0 )) && { log "sdc stopped"; exit $rc; }
}
if pgrep -f "jac_tail.py|fmnist_net.py|copy_onset.py|mem_check.py|sd_onset.py|sd_eval.py" > /dev/null; then
  log "another heavy job is running, not starting"; exit 1
fi
switch sdc_switch2 dragon_donkey cat_dog
run sdc_commit2 $PY sd_eval.py commit
switch sdc_switch4 lab_poodle heli_cat
run sdc_commit4 $PY sd_eval.py commit
log "sdc ALL DONE"
