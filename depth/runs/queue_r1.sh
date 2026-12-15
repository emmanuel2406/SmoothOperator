#!/bin/zsh
# Q6 in QUEUE_next.md: once the 11 dense-band FashionMNIST sets exist, rescore them under 5 damage rules and 3
# classifiers (r1_conf.py, about 1.5 GB true peak). Sets out/HOLD during the last FashionMNIST run so the next
# hierarchy run (run_hL.sh waits on it) does not overlap; removes it when done.
cd "$(dirname "$0")/.."            # run from depth/
sets=(s2c2_full_d17 tops3_d17 boots_tops_d17 knit_shoes_d17 tops_legs_d17 bag_dress_d17 shoes3_d17 s2c2_n100_d17 s2c2_n300_d17 s2c2_n1000_d17 s2c2_n3000_d17)
trap 'rm -f out/HOLD' EXIT
while true; do
  n=0; for t in $sets; do [ -f out/fmnist_cond_$t.json ] && (( n++ )); done
  (( n >= ${#sets} - 1 )) && touch out/HOLD
  (( n == ${#sets} )) && break
  pgrep -f queue_next.sh > /dev/null || { echo "=== Q6 gave up: queue_next.sh ended with $n of ${#sets} sets $(date)" >> out/queue_hL.log; exit 1; }
  sleep 30
done
while pgrep -f "bin/python[0-9.]* +(fmnist_cond|hierL_cond)\.py" > /dev/null; do sleep 10; done
echo "=== Q6 start $(date)" >> out/queue_hL.log
OMP_NUM_THREADS=2 runs/mem_watch.sh 4 out/r1_conf.log .venv/bin/python ./r1_conf.py; rc=$?
echo "=== Q6 exit $rc $(date)" >> out/queue_hL.log
