#!/bin/zsh
# D2: stop the memorising U-Net once at least 90% of its samples are near-copies (copy ratio < 1/3, the usual
# memorisation test) or exact copies (copy ratio < 0.025) at two checkpoints in a row. Replaces mem_watch.sh from step 5000.
cd "$(dirname "$0")/.."            # run from depth/
log=out/fmnist_net_train_mem.log; prev=0; prev3=0
for S in 5000 6000 7000 8000 9000 10000 11000; do
  until [ -f $log ] && grep -q "step $S/" $log; do
    sleep 30; grep -q "fmnist_net_train_mem exit" out/queue5.log && exit 0
  done
  OMP_NUM_THREADS=4 .venv/bin/python mem_check.py --name mem >> out/mem_check.log 2>&1
  read share share3 <<< $(tail -1 out/mem_check_mem.jsonl | .venv/bin/python -c "import json,sys; r=json.loads(sys.stdin.read()); print(r['share'], r.get('share_third', 0))")
  if .venv/bin/python -c "import sys; sys.exit(0 if ($share >= 0.9 and $prev >= 0.9) or ($share3 >= 0.9 and $prev3 >= 0.9) else 1)"; then
    pid=$(pgrep -f "fmnist_net.py train --name mem ")
    if [ -n "$pid" ]; then kill $pid; echo "=== stopped fmnist_net_train_mem after step $S, copied $share, near-copies $share3 $(date)" >> out/queue5.log; fi
    exit 0
  fi
  prev=$share; prev3=$share3
done
