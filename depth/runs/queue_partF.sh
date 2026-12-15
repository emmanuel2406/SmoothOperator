#!/bin/zsh
# QUEUE_next.md part 4: Q26, stop rule S7 (skips Q27 if it fires), Q27, Q28, Q29, Q30, Q31. Waits for parts 3 and E.
# Finished outputs are skipped. One run at a time, each under mem_watch at 9.5 GB.
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f "queue_partD.sh|queue_partE.sh|queue_BC2.sh|run_hL.sh|bin/python[0-9.]* +(hierL_cond|fmnist_cond)[.]py" > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
q() { echo "=== $1 $(date)" >> out/queue_hL.log; }
fm() { t=$1; shift; [ -f out/fmnist_cond_$t.json ] && return 0
  local t0=$SECONDS; echo "=== fmnist_cond_$t start $(date)" >> out/queue_hL.log
  runs/mem_watch.sh 9.5 out/fmnist_cond_$t.log .venv/bin/python fmnist_cond.py --tag $t --dense 17 "$@"; local rc=$?
  echo "=== fmnist_cond_$t exit $rc after $(( (SECONDS - t0) / 60 )) min $(date)" >> out/queue_hL.log
  (( rc != 0 )) && exit $rc; return 0; }
f() { t=$1; c=$2; shift 2; fm ${t}_d17 --classes "$c" --groups none --predictors none "$@"; }
T="T-shirt/top"; ALL10="$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
q "Part 4 start"
# Q26: 9 new FashionMNIST sets with saved outputs, then stop rule S7
q "Q26 start"
f no_shirt9 "$T,Trouser,Pullover,Dress,Coat,Sandal,Sneaker,Bag,Ankle boot" --save_out
f no_shirt_pull8 "$T,Trouser,Dress,Coat,Sandal,Sneaker,Bag,Ankle boot" --save_out
f easy6 "$T,Trouser,Coat,Sandal,Bag,Ankle boot" --save_out
f easy5 "Trouser,Pullover,Sandal,Bag,Ankle boot" --save_out
f knit_dress4 "Pullover,Coat,Shirt,Dress" --save_out
f tshirt_shirt_dress "$T,Shirt,Dress" --save_out
f shoes_bag4 "Sandal,Sneaker,Bag,Ankle boot" --save_out
f legs_tops4 "Dress,Coat,$T,Trouser" --save_out
f trouser_bag "Trouser,Bag" --save_out
.venv/bin/python p4_stop.py >> out/queue_hL.log 2>&1; S7=$?; q "S7 check exit $S7"
(( S7 != 0 && S7 != 3 )) && exit 1
# Q27: seeds 1 and 2 on the 4 easy many-class sets, unless S7 fired
if (( S7 == 0 )); then
  q "Q27 start"
  for s in 1 2; do
    fm no_shirt9_d17_s$s --classes "$T,Trouser,Pullover,Dress,Coat,Sandal,Sneaker,Bag,Ankle boot" --groups none --predictors none --seed $s
    fm no_shirt_pull8_d17_s$s --classes "$T,Trouser,Dress,Coat,Sandal,Sneaker,Bag,Ankle boot" --groups none --predictors none --seed $s
    fm easy6_d17_s$s --classes "$T,Trouser,Coat,Sandal,Bag,Ankle boot" --groups none --predictors none --seed $s
    fm easy5_d17_s$s --classes "Trouser,Pullover,Sandal,Bag,Ankle boot" --groups none --predictors none --seed $s
  done
else q "Q27 skipped: S7 fired"; fi
# Q28 and Q29: MNIST, in a subshell so the data root does not leak. Class name j stands for digit j.
q "Q28 start"
( export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
  D6="Dress,Coat,Sandal,Sneaker,Bag,Ankle boot"; D7="Pullover,$D6"; D8="Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
  f mnist_345789 "$D6" --save_out;  f mnist_2345789 "$D7" --save_out;  f mnist_23456789 "$D8" --save_out
  f mnist_35789 "Dress,Sandal,Sneaker,Bag,Ankle boot" --save_out
  f mnist_02468 "$T,Pullover,Coat,Shirt,Bag" --save_out
  f mnist_0123456 "$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt" --save_out
  f mnist_012367 "$T,Trouser,Pullover,Dress,Shirt,Sneaker" --save_out
  f mnist_01267 "$T,Trouser,Pullover,Shirt,Sneaker" --save_out
  f mnist_016 "$T,Trouser,Shirt" --save_out
  f mnist_all10_n1000 "$ALL10" --n_ref 1000 --save_out
  q "Q29 start"
  for s in 1 2; do
    fm mnist_345789_d17_s$s --classes "$D6" --groups none --predictors none --seed $s
    fm mnist_2345789_d17_s$s --classes "$D7" --groups none --predictors none --seed $s
    fm mnist_23456789_d17_s$s --classes "$D8" --groups none --predictors none --seed $s
    fm mnist_13579_d17_s$s --classes "Trouser,Dress,Sandal,Sneaker,Ankle boot" --groups none --predictors none --seed $s
  done ) || exit 1
# Q30: 3-level hierarchies (4 classes) and 4 configurations spanning class doubt 0.15 to 0.54
q "Q30 start"
for r in 1 0.9 0.8 0.7 0.6; do DENSE=17 RATIO=$r runs/run_hL.sh 3 0 1 2 || exit 1; done
M=32 DENSE=17 RATIO=0.7 runs/run_hL.sh 6 0 1 2 || exit 1
M=32 DENSE=17 RATIO=0.8 runs/run_hL.sh 8 0 1 2 || exit 1
M=8 DENSE=17 RATIO=0.9 runs/run_hL.sh 8 0 1 2 || exit 1
M=512 DENSE=17 RATIO=0.9 runs/run_hL.sh 6 0 1 2 || exit 1
# Q31: 15-epoch classifiers under a new prefix, then the seed-0 samples of 4 sets scored by them
q "Q31 start"
if [ ! -f out/fmnist_clfL_t-shirttop-trouser-pullover-dress-coat-sandal-shirt-sneaker-bag-ankle_boot.pt ]; then
  EPOCHS=15 CLF_PREFIX=fmnist_clfL_ runs/mem_watch.sh 9.5 out/train_clfL.log .venv/bin/python theory/train_clf.py \
    "Sneaker,Sandal,Shirt,Coat" "Shirt,Coat,Pullover" "$T,Pullover,Coat,Shirt" "$ALL10" || exit 1
fi
( export CLF_PREFIX=fmnist_clfL_
  fm s2c2_full_d17_cL --predictors none --save_out
  fm tops3_d17_cL --classes "Shirt,Coat,Pullover" --groups none --predictors none --save_out
  fm tops4_d17_cL --classes "$T,Pullover,Coat,Shirt" --groups none --predictors none --save_out
  fm all10_d17_cL --classes "$ALL10" --groups none --predictors none --save_out ) || exit 1
q "queue part 4 done"
