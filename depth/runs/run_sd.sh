#!/bin/zsh
# The Stable Diffusion row (PLAN.md E1 and E4), run alone under the 10 GB limit. mem_watch.sh kills any step whose
# footprint passes 9.5 GB. 1. The onset sweep on the three pairs with team commit levels. 2. Prompt switching on dragon x
# donkey, which has none, and on cat x dog as a check of my 25-step levels against the team's. 3. The commit levels.
# 4. The onset sweep on dragon x donkey. Scores after 1 and 4. Resumable.
cd "$(dirname "$0")/.."            # run from depth/
PY=.venv/bin/python
SEEDS=(${=SEEDS:-0 1 2 3 4 5 6 7})
log() { echo "=== $1 $(date)" >> out/queue_sd.log; }
run() {
  tag=$1; shift; log "$tag start"
  runs/mem_watch.sh 9.5 out/$tag.log "$@"; rc=$?; log "$tag exit $rc"
  (( rc != 0 )) && { log "sd stopped"; exit $rc; }
}
if pgrep -f "jac_tail.py|fmnist_net.py|copy_onset.py|mem_check.py|sd_onset.py" > /dev/null; then
  log "another heavy job is running, not starting"; exit 1
fi
run sd_onset3 $PY sd_onset.py --mode onset --pairs cat_dog lab_poodle heli_cat --seeds $SEEDS
run sd_score $PY sd_eval.py onset
run sd_switch $PY sd_onset.py --mode switch --pairs dragon_donkey cat_dog --seeds $SEEDS
run sd_commit $PY sd_eval.py commit
run sd_onset4 $PY sd_onset.py --mode onset --pairs dragon_donkey --seeds $SEEDS
run sd_score $PY sd_eval.py onset
log "sd ALL DONE"
