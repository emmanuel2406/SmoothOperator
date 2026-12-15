#!/bin/zsh
# Follow-up to Q19: all 10 MNIST digits flipped 0.111 at the peak, 0.042 above the hierarchy curve, with classifier
# accuracy 0.982. Seeds 1 and 2 with saved outputs, so theory/p3_split.py can split those flips into same-class and
# cross-class nearest pairs. Waits for queue_partD.sh. One run at a time under mem_watch at 9.5 GB.
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f "queue_partD.sh|queue_BC2.sh|run_hL.sh|bin/python[0-9.]* +(hierL_cond|fmnist_cond)[.]py" > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
q() { echo "=== $1 $(date)" >> out/queue_hL.log; }
fm() { t=$1; shift; [ -f out/fmnist_cond_$t.json ] && return 0
  local t0=$SECONDS; echo "=== fmnist_cond_$t start $(date)" >> out/queue_hL.log
  runs/mem_watch.sh 9.5 out/fmnist_cond_$t.log .venv/bin/python fmnist_cond.py --tag $t --dense 17 "$@"; local rc=$?
  echo "=== fmnist_cond_$t exit $rc after $(( (SECONDS - t0) / 60 )) min $(date)" >> out/queue_hL.log
  (( rc != 0 )) && exit $rc; return 0; }
ALL10="T-shirt/top,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
q "Q19b start"
( export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
  for s in 1 2; do fm mnist_all10_d17_s$s --classes "$ALL10" --groups none --predictors none --seed $s --save_out; done ) || exit 1
q "queue part E done"
