#!/bin/zsh
# QUEUE_next.md part 5: Q32, stop rule S9, Q33, stop rule S10, Q34, Q35 (each half skipped if its rule fired).
# Q36 is left out until the KMNIST download is approved. Waits for part 4.
# Finished outputs are skipped. One run at a time, each under mem_watch at 9.5 GB.
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f "queue_partF.sh|run_hL.sh|bin/python[0-9.]* +(hierL_cond|fmnist_cond|theory/train_clf)[.]py" > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
q() { echo "=== $1 $(date)" >> out/queue_hL.log; }
fm() { t=$1; shift; [ -f out/fmnist_cond_$t.json ] && return 0
  local t0=$SECONDS; echo "=== fmnist_cond_$t start $(date)" >> out/queue_hL.log
  runs/mem_watch.sh 9.5 out/fmnist_cond_$t.log .venv/bin/python fmnist_cond.py --tag $t --dense 17 "$@"; local rc=$?
  echo "=== fmnist_cond_$t exit $rc after $(( (SECONDS - t0) / 60 )) min $(date)" >> out/queue_hL.log
  (( rc != 0 )) && exit $rc; return 0; }
f() { t=$1; c=$2; shift 2; fm ${t}_d17 --classes "$c" --groups none --predictors none "$@"; }
qc() { runs/mem_watch.sh 2 theory/p5_qcurve_$1.log .venv/bin/python theory/p5_qcurve.py; local rc=$?; q "p5_qcurve after $1 exit $rc"; return $rc; }
T="T-shirt/top"; ALL10="$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
q "Part 5 start"
# Q32: 9 new FashionMNIST sets with saved outputs, then stop rule S9
q "Q32 start"
f pull_shirt_tshirt "Pullover,Shirt,$T" --save_out
f tops4_bag_boot6 "$T,Pullover,Coat,Shirt,Bag,Ankle boot" --save_out
f no_trouser_sandal8 "$T,Pullover,Dress,Coat,Shirt,Sneaker,Bag,Ankle boot" --save_out
f no_tshirt9 "Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot" --save_out
f coat_shirt_dress "Coat,Shirt,Dress" --save_out
f shoes_knits5 "Sandal,Sneaker,Ankle boot,Pullover,Coat" --save_out
f tshirt_dress_coat "$T,Dress,Coat" --save_out
f sneaker_boot "Sneaker,Ankle boot" --save_out
f tops3_n1000 "Shirt,Coat,Pullover" --n_ref 1000 --save_out
qc q32 || exit 1
.venv/bin/python p5_stop.py S9 >> out/queue_hL.log 2>&1; S9=$?; q "S9 check exit $S9"
(( S9 != 0 && S9 != 3 )) && exit 1
# Q33: 9 new MNIST sets, in a subshell so the data root does not leak. Class name j stands for digit j. Then S10.
q "Q33 start"
( export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
  f mnist_2358 "Pullover,Dress,Sandal,Bag" --save_out
  f mnist_34589 "Dress,Coat,Sandal,Bag,Ankle boot" --save_out
  f mnist_012345678 "$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag" --save_out
  f mnist_238 "Pullover,Dress,Bag" --save_out
  f mnist_1234567 "Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker" --save_out
  f mnist_4569 "Coat,Sandal,Shirt,Ankle boot" --save_out
  f mnist_1479 "Trouser,Coat,Sneaker,Ankle boot" --save_out
  f mnist_45 "Coat,Sandal" --save_out
  f mnist_all10_n300 "$ALL10" --n_ref 300 --save_out ) || exit 1
qc q33 || exit 1
.venv/bin/python p5_stop.py S10 >> out/queue_hL.log 2>&1; S10=$?; q "S10 check exit $S10"
(( S10 != 0 && S10 != 3 )) && exit 1
# Q34: 4-level hierarchies in 8, 16 and 64 dimensions. run_hL.sh has no dimension switch, so hd calls hierL_cond.py
# with --d. The first failure skips the rest of Q34 and the queue goes on.
q "Q34 start"
HDOK=1
hd() { local d=$1 r=$2 s=$3; local tag=hierL4_b2M128_ratio${r}_d${d}_s$s; [ -f out/$tag.json ] && return 0
  echo "=== $tag start $(date)" >> out/queue_hL.log
  runs/mem_watch.sh 9.5 out/$tag.log .venv/bin/python hierL_cond.py --levels 4 --M 128 --ratio $r --d $d --seed $s --fp64 \
    --predictors events --dense 17 --n 512 --kappa 0.5 1 --tag $tag; local rc=$?
  echo "=== $tag exit $rc $(date)" >> out/queue_hL.log; (( rc != 0 )) && HDOK=0; return 0; }
for d in 8 16 64; do for r in 0.7 0.8 1; do for s in 0 1; do (( HDOK )) && hd $d $r $s; done; done; done
(( HDOK )) || q "Q34 stopped after a failed run"
qc q34 || exit 1
# Q35: seeds 1 and 2 on the 3 most crowded sets of Q32 (unless S9 fired) and of Q33 (unless S10 fired)
q "Q35 start"
if (( S9 == 0 )); then
  for s in 1 2; do
    fm pull_shirt_tshirt_d17_s$s --classes "Pullover,Shirt,$T" --groups none --predictors none --seed $s
    fm tops4_bag_boot6_d17_s$s --classes "$T,Pullover,Coat,Shirt,Bag,Ankle boot" --groups none --predictors none --seed $s
    fm no_trouser_sandal8_d17_s$s --classes "$T,Pullover,Dress,Coat,Shirt,Sneaker,Bag,Ankle boot" --groups none --predictors none --seed $s
  done
else q "Q35 FashionMNIST half skipped: S9 fired"; fi
if (( S10 == 0 )); then
  ( export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
    for s in 1 2; do
      fm mnist_2358_d17_s$s --classes "Pullover,Dress,Sandal,Bag" --groups none --predictors none --seed $s
      fm mnist_34589_d17_s$s --classes "Dress,Coat,Sandal,Bag,Ankle boot" --groups none --predictors none --seed $s
      fm mnist_238_d17_s$s --classes "Pullover,Dress,Bag" --groups none --predictors none --seed $s
    done ) || exit 1
else q "Q35 MNIST half skipped: S10 fired"; fi
qc q35 || exit 1
.venv/bin/python theory/p5_fit.py > theory/p5_fit_q35.log 2>&1
q "queue part 5 done"
