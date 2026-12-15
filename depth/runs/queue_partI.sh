#!/bin/zsh
# QUEUE_next.md part 6: Q37 (9 KMNIST sets), check, S11, Q38 (13 classifiers, rescoring), check, S12, Q39 (skipped if S11 fires), Q40, check.
# Waits for earlier queues and heavy jobs. Finished outputs and trainings are skipped.
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f "queue_partF.sh|queue_partG.sh|queue_partH.sh|run_hL.sh|bin/python[0-9.]* +(hierL_cond|fmnist_cond|theory/train_clf|theory/p5_qcurve|theory/p6_decomp|theory/p6_blend)[.]py" > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
unset FREEZE
q() { echo "=== $1 $(date)" >> out/queue_hL.log; }
fm() { t=$1; shift; [ -f out/fmnist_cond_$t.json ] && return 0
  local t0=$SECONDS; echo "=== fmnist_cond_$t start $(date)" >> out/queue_hL.log
  runs/mem_watch.sh 9.5 out/fmnist_cond_$t.log .venv/bin/python fmnist_cond.py --tag $t --dense 17 "$@"; local rc=$?
  echo "=== fmnist_cond_$t exit $rc after $(( (SECONDS - t0) / 60 )) min $(date)" >> out/queue_hL.log
  (( rc != 0 )) && exit $rc; return 0; }
f() { t=$1; c=$2; shift 2; fm ${t}_d17 --classes "$c" --groups none --predictors none "$@"; }
T="T-shirt/top"; ALL10="$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
tc() { local mark=out/train_$1.done; [ -f $mark ] && return 0; local pre=$1 ep=$2 root=$3; shift 3
  q "train $pre start"
  EPOCHS=$ep CLF_PREFIX=$pre FMNIST_ROOT=$PWD/data/$root runs/mem_watch.sh 9.5 out/train_$pre.log .venv/bin/python theory/train_clf.py "$@" && touch $mark
  q "train $pre exit $?"; }
# The ALT decomp appends, so it runs once. The plain blend rewrites p6_blend.jsonl, so the ALT blend rows follow every plain blend.
altd() { [ -f out/p6_altd.done ] && return 0
  for p in kmnist_clfL_ kmnist_clf1_; do
    ALT=$p ONLY='^kmnist' runs/mem_watch.sh 2 theory/p6_alt_$p.log .venv/bin/python theory/p6_decomp.py; q "p6_decomp ALT=$p exit $?"; done
  ALT=mnist_clfL_ ONLY='^mnist_(2358|34589|all10)' runs/mem_watch.sh 2 theory/p6_alt_mnist.log .venv/bin/python theory/p6_decomp.py; q "p6_decomp ALT=mnist_clfL_ exit $?"
  touch out/p6_altd.done; }
altb() { [ -f out/p6_altd.done ] || return 0
  for p in kmnist_clfL_ kmnist_clf1_; do
    ALT=$p ONLY='^kmnist' runs/mem_watch.sh 2 theory/p6_alt_$p.log .venv/bin/python theory/p6_blend.py; done
  ALT=mnist_clfL_ ONLY='^mnist_(2358|34589|all10)' runs/mem_watch.sh 2 theory/p6_alt_mnist.log .venv/bin/python theory/p6_blend.py
  q "p6_blend ALT rows appended"; }
chk() { local n=$1
  if [ "$n" != q38 ]; then
    runs/mem_watch.sh 2 theory/p5_qcurve_$n.log .venv/bin/python theory/p5_qcurve.py; q "p5_qcurve after $n exit $?"
    runs/mem_watch.sh 2 theory/p6_decomp_$n.log .venv/bin/python theory/p6_decomp.py; q "p6_decomp after $n exit $?"
  fi
  runs/mem_watch.sh 2 theory/p6_blend_$n.log .venv/bin/python theory/p6_blend.py; q "p6_blend after $n exit $?"
  [ "$n" = q38 ] && altd
  altb
  .venv/bin/python theory/p6_fit.py > theory/p6_fit_$n.log 2>&1; q "p6_fit after $n exit $?"; }

for x in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  [ -f data/kmnist/$x ] || { q "part 6 not starting: data/kmnist/$x missing"; exit 1; }
done

q "Q37 start"
( export FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_
  f kmnist_23 "Pullover,Dress" --save_out;  f kmnist_67 "Shirt,Sneaker" --save_out
  f kmnist_789 "Sneaker,Bag,Ankle boot" --save_out
  f kmnist_0369 "$T,Dress,Shirt,Ankle boot" --save_out;  f kmnist_1458 "Trouser,Coat,Sandal,Bag" --save_out
  f kmnist_02468 "$T,Pullover,Coat,Shirt,Bag" --save_out
  f kmnist_13579 "Trouser,Dress,Sandal,Sneaker,Ankle boot" --save_out
  f kmnist_234567 "Pullover,Dress,Coat,Sandal,Shirt,Sneaker" --save_out
  f kmnist_all10_n300 "$ALL10" --n_ref 300 --save_out ) || exit 1
chk q37
.venv/bin/python p6_stop.py S11 theory/p6_fit_q37.log >> out/queue_hL.log 2>&1; S11=$?; q "S11 check exit $S11"

q "Q38 start"
K5=("$T,Trouser" "Pullover,Dress,Coat" "Sandal,Shirt,Sneaker,Bag,Ankle boot" "$T,Trouser,Pullover,Dress,Coat,Sandal" "$ALL10")
tc kmnist_clfL_ 15 kmnist $K5
tc kmnist_clf1_ 1 kmnist $K5
tc mnist_clfL_ 15 mnist "Pullover,Dress,Sandal,Bag" "Dress,Coat,Sandal,Bag,Ankle boot" "$ALL10"
chk q38
.venv/bin/python p6_stop.py S12 theory/p6_fit_q38.log >> out/queue_hL.log 2>&1; q "S12 check exit $?"

if (( S11 == 3 )); then q "Q39 skipped: S11 fired"; else
  q "Q39 start"
  ( export FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_
    for s in 1 2; do
      fm kmnist_56789_d17_s$s --classes "Sandal,Shirt,Sneaker,Bag,Ankle boot" --groups none --predictors none --seed $s --save_out
      fm kmnist_012345_d17_s$s --classes "$T,Trouser,Pullover,Dress,Coat,Sandal" --groups none --predictors none --seed $s --save_out
    done ) || exit 1
fi

q "Q40 start"
( export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
  f mnist_03568 "$T,Dress,Sandal,Shirt,Bag" --save_out;  f mnist_56789 "Sandal,Shirt,Sneaker,Bag,Ankle boot" --save_out
  f mnist_568 "Sandal,Shirt,Bag" --save_out;  f mnist_01234 "$T,Trouser,Pullover,Dress,Coat" --save_out ) || exit 1
chk q40
q "queue part 6 done"
