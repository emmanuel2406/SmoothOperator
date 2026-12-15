#!/bin/zsh
# QUEUE_next.md part 5, Q36: 6 KMNIST sets at seed 0 with saved outputs, then the q curve and the blind check.
# Waits for part 5 (queue_partG.sh). Needs the 4 KMNIST files in data/kmnist. Finished outputs are skipped.
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f "queue_partF.sh|queue_partG.sh|run_hL.sh|bin/python[0-9.]* +(hierL_cond|fmnist_cond|theory/train_clf|theory/p5_qcurve)[.]py" > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
q() { echo "=== $1 $(date)" >> out/queue_hL.log; }
fm() { t=$1; shift; [ -f out/fmnist_cond_$t.json ] && return 0
  local t0=$SECONDS; echo "=== fmnist_cond_$t start $(date)" >> out/queue_hL.log
  runs/mem_watch.sh 9.5 out/fmnist_cond_$t.log .venv/bin/python fmnist_cond.py --tag $t --dense 17 "$@"; local rc=$?
  echo "=== fmnist_cond_$t exit $rc after $(( (SECONDS - t0) / 60 )) min $(date)" >> out/queue_hL.log
  (( rc != 0 )) && exit $rc; return 0; }
f() { t=$1; c=$2; shift 2; fm ${t}_d17 --classes "$c" --groups none --predictors none "$@"; }
T="T-shirt/top"; ALL10="$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
for x in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  [ -f data/kmnist/$x ] || { q "Q36 not starting: data/kmnist/$x missing"; exit 1; }
done
q "Q36 start"
( export FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_
  f kmnist_01 "$T,Trouser" --save_out
  f kmnist_234 "Pullover,Dress,Coat" --save_out
  f kmnist_56789 "Sandal,Shirt,Sneaker,Bag,Ankle boot" --save_out
  f kmnist_012345 "$T,Trouser,Pullover,Dress,Coat,Sandal" --save_out
  f kmnist_all10_n1000 "$ALL10" --n_ref 1000 --save_out
  f kmnist_all10 "$ALL10" --save_out ) || exit 1
runs/mem_watch.sh 2 theory/p5_qcurve_q36.log .venv/bin/python theory/p5_qcurve.py; q "p5_qcurve after q36 exit $?"
.venv/bin/python theory/p5_fit.py > theory/p5_fit_q36.log 2>&1
q "queue part 5 Q36 done"
