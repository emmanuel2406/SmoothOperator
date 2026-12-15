#!/bin/zsh
# PLAN.md F9, resumed after the Stable Diffusion queue (run_sd_commit.sh). The steps of run_f9.sh and run_f9b.sh that are
# not done, one at a time, each under mem_watch.sh at 9.5 GB. gen100s2 retrains from step 0, since training keeps no
# optimizer state. Resumable: finished outputs are skipped.
cd "$(dirname "$0")/.."            # run from depth/
PY=.venv/bin/python
log() { echo "=== $1 $(date)" >> out/queue_f9c.log; }
run() {
  tag=$1; shift; log "$tag start"
  runs/mem_watch.sh 9.5 out/$tag.log "$@"; rc=$?; log "$tag exit $rc"
  (( rc != 0 )) && { log "f9c stopped"; exit $rc; }
}
has_net() { $PY -c "import json,sys; d=json.load(open('out/$1.json')); sys.exit(0 if '$2' in d else 1)" 2>/dev/null }
trained() { $PY -c "import torch,sys; sys.exit(0 if torch.load('out/fmnist_net_$1.pt', map_location='cpu')['steps'] >= 6000 else 1)" 2>/dev/null }

log "f9c waiting for the Stable Diffusion queue"
n0=$(wc -l < out/queue_sd.log)  # only lines the queue writes after this point count
until tail -n +$((n0 + 1)) out/queue_sd.log | grep -qE "sdc ALL DONE|sdc stopped"; do sleep 120; done
sleep 30
if pgrep -f "jac_tail.py|fmnist_net.py|copy_onset.py|mem_check.py|sd_onset.py|sd_eval.py" > /dev/null; then
  log "another heavy job is running, not starting"; exit 1
fi
log "f9c start"

export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
trained gen100s2 || run f9c_train_gen100s2 $PY fmnist_net.py train --name gen100s2 --n_per_class 100 --steps 6000 --init_seed 2
[ -f out/fmnist_net_gain_seed100.json ] || run f9c_gain_seed100 $PY fmnist_net.py gain --nets gen100s1 gen100s2 --n_per_class 100 --tag seed100

export OMP_NUM_THREADS=4
for s in 1 2; do
  [ -s out/mem_check_gen100s$s.jsonl ] || run f9c_mem_check_gen100s$s $PY mem_check.py --name gen100s$s --n_per_class 100 --n 512 --steps 24
done

export OMP_NUM_THREADS=3
has_net jac_tail gen100s2 || run f9c_jac_tail_gen100s2 $PY jac_tail.py gen100s2

export OMP_NUM_THREADS=1
for s in 1 2; do
  [ -f out/fmnist_net_switch_d3s$s.json ] || run f9c_switch_d3s$s $PY fmnist_net.py switch --above exact --below gen100s$s --n_per_class 100 --tag d3s$s
done

export OMP_NUM_THREADS=3
for s in 1 2; do
  has_net jac_fine gen100s$s || JAC_R0W=0.0015,0.002,0.0045,0.007,0.012 JAC_OUT=jac_fine run f9c_jac_fine_gen100s$s $PY jac_tail.py gen100s$s
  has_net copy_onset gen100s$s || run f9c_copy_onset_gen100s$s $PY copy_onset.py gen100s$s
done
log "f9c ALL DONE"
