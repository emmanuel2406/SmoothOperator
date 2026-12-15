#!/bin/zsh
# QUEUE_next.md part 3: Q19, Q22, stop rule S5, Q20, Q21, stop rule S6, Q23, Q24, Q25. Waits for queue_BC2.sh to end.
# Finished outputs are skipped. One run at a time, each under mem_watch at 9.5 GB.
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f "queue_BC2.sh|queue_next.sh|queue_partBC.sh|run_hL.sh|bin/python[0-9.]* +(hierL_cond|fmnist_cond)[.]py" > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
q() { echo "=== $1 $(date)" >> out/queue_hL.log; }
fm() { t=$1; shift; [ -f out/fmnist_cond_$t.json ] && return 0
  local t0=$SECONDS; echo "=== fmnist_cond_$t start $(date)" >> out/queue_hL.log
  runs/mem_watch.sh 9.5 out/fmnist_cond_$t.log .venv/bin/python fmnist_cond.py --tag $t --dense 17 "$@"; local rc=$?
  echo "=== fmnist_cond_$t exit $rc after $(( (SECONDS - t0) / 60 )) min $(date)" >> out/queue_hL.log
  (( rc != 0 )) && exit $rc; return 0; }
T="T-shirt/top"; ALL10="$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
c13() { suf=$1; shift
  fm tops4_d17$suf --classes "T-shirt/top,Pullover,Coat,Shirt" --groups none --predictors none "$@"
  fm shirt_pull_d17$suf --classes "Shirt,Pullover" --groups none --predictors none "$@"
  fm pull_coat_d17$suf --classes "Pullover,Coat" --groups none --predictors none "$@"
  fm shirt_coat_d17$suf --classes "Shirt,Coat" --groups none --predictors none "$@"
  fm tops5_d17$suf --classes "T-shirt/top,Pullover,Dress,Coat,Shirt" --groups none --predictors none "$@"
  fm shirt_tshirt_d17$suf --classes "Shirt,T-shirt/top" --groups none --predictors none "$@"
  fm sandal_sneaker_d17$suf --classes "Sandal,Sneaker" --groups none --predictors none "$@"
  fm all10_d17$suf --classes "$ALL10" --groups none --predictors none "$@"; }
big4() { suf=$1; shift
  fm tops_shoes7_d17$suf --classes "$T,Pullover,Dress,Coat,Shirt,Sneaker,Ankle boot" --groups none --predictors none "$@"
  fm no_trouser_bag8_d17$suf --classes "$T,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Ankle boot" --groups none --predictors none "$@"
  fm shoes_tops6_d17$suf --classes "Sandal,Sneaker,Ankle boot,Pullover,Coat,Shirt" --groups none --predictors none "$@"
  fm tops5_bag_d17$suf --classes "$T,Pullover,Dress,Coat,Shirt,Bag" --groups none --predictors none "$@"; }
q "Part 3 start"
# Q19 and Q22: MNIST, in a subshell so the data root does not leak into later runs. Class name j stands for digit j.
q "Q19 start"
( export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
  m() { t=$1; c=$2; shift 2; fm mnist_${t}_d17 --classes "$c" --groups none --predictors none "$@"; }
  m 49 "Coat,Ankle boot";  m 35 "Dress,Sandal";  m 38 "Dress,Bag";  m 23 "Pullover,Dress";  m 58 "Sandal,Bag"
  m 79 "Sneaker,Ankle boot";  m 17 "Trouser,Sneaker";  m 479 "Coat,Sneaker,Ankle boot"
  m 3589 "Dress,Sandal,Bag,Ankle boot";  m 13579 "Trouser,Dress,Sandal,Sneaker,Ankle boot"
  m all10 "$ALL10"
  q "Q22 start"
  for s in 1 2 3; do
    fm mnist_4935_d17_s$s --classes "Coat,Ankle boot,Dress,Sandal" --groups "Coat,Ankle boot|Dress,Sandal" --seed $s --predictors none
    fm mnist_0617_d17_s$s --classes "T-shirt/top,Shirt,Trouser,Sneaker" --groups "T-shirt/top,Shirt|Trouser,Sneaker" --seed $s --predictors none
    fm mnist_2749_d17_s$s --classes "Pullover,Sneaker,Coat,Ankle boot" --groups "Pullover,Sneaker|Coat,Ankle boot" --seed $s --predictors none
    fm mnist_358_d17_s$s --classes "Dress,Sandal,Bag" --groups none --seed $s --predictors none
  done ) || exit 1
.venv/bin/python p3_stop.py S5 >> out/queue_hL.log 2>&1; S5=$?; q "S5 check exit $S5"
(( S5 == 3 )) && { q "Part 3 stopped: S5 fires"; exit 0; }
(( S5 != 0 )) && exit 1
# Q20: 7 new FashionMNIST sets with saved outputs. Q21: 2 more seeds on the 4 large ones. Then stop rule S6.
q "Q20 start"; big4 "" --save_out
fm tshirt_dress_d17 --classes "$T,Dress" --groups none --predictors none --save_out
fm trouser_dress_d17 --classes "Trouser,Dress" --groups none --predictors none --save_out
fm dress_coat_d17 --classes "Dress,Coat" --groups none --predictors none --save_out
q "Q21 start"; for s in 1 2; do big4 _s$s --seed $s; done
.venv/bin/python p3_stop.py S6 >> out/queue_hL.log 2>&1; S6=$?; q "S6 check exit $S6"
(( S6 == 3 )) && { q "Part 3 stopped: S6 fires"; exit 0; }
(( S6 != 0 )) && exit 1
# Q23: seed 4 with saved outputs on the 8 sets of Q13
q "Q23 start"; c13 _s4 --seed 4 --save_out
# Q24: more 4-level hierarchy runs for the curve
q "Q24 start"
for r in 0.9 0.8 0.7 0.6; do DENSE=17 RATIO=$r runs/run_hL.sh 4 3 4 5 || exit 1; done
for r in 0.95 0.85 0.65; do DENSE=17 RATIO=$r runs/run_hL.sh 4 0 1 2 || exit 1; done
# Q25: kappa 0.25 and 0.75 at crowded windows
q "Q25 start"
for r in 0.8 0.7; do KAPPA="0.25 0.75" SUF=_k DENSE=17 RATIO=$r runs/run_hL.sh 4 0 1 2 || exit 1; done
fm tops3_d17_k --classes "Shirt,Coat,Pullover" --groups none --kappa 0.25 0.75 --predictors none
fm all10_d17_k --classes "$ALL10" --groups none --kappa 0.25 0.75 --predictors none
q "queue part 3 done"
