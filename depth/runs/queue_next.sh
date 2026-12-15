#!/bin/zsh
# QUEUE_next.md, part A: Q1, Q3, Q5, then Q8, Q9 and Q10. Waits for queue_x2d.sh (Q4) to end. One run at a time,
# each under mem_watch at 9.5 GB. Q6 (desk), Q7 and Q11 wait for stop rule S2 and go in part B.
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f queue_x2d.sh > /dev/null; do sleep 15; done
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
q() { echo "=== $1 $(date)" >> out/queue_hL.log; }
# Q1: kappa 0.25, 0.5, 0.75 and 1 at 4 levels, ratio 3
q "Q1 start"; KAPPA="0.25 0.5 0.75 1" SUF=_k4 DENSE=17 runs/run_hL.sh 4 0 1 2 || exit 1
# Q3: 8, 32 and 512 points per class at ratios 1 and 1.5, 4 levels
q "Q3 start"; for m in 8 32 512; do for r in 1 1.5; do M=$m DENSE=17 RATIO=$r runs/run_hL.sh 4 0 1 2 || exit 1; done; done
# Q5: 11 FashionMNIST sets, dense band, outputs saved; all predictors unless the first run passes 30 minutes
q "Q5 start"; PREDS=all
fm() { t=$1; shift; [ -f out/fmnist_cond_$t.json ] && return 0
  local t0=$SECONDS; echo "=== fmnist_cond_$t start $(date)" >> out/queue_hL.log
  runs/mem_watch.sh 9.5 out/fmnist_cond_$t.log .venv/bin/python fmnist_cond.py --tag $t --dense 17 --predictors $PREDS "$@"; local rc=$?
  echo "=== fmnist_cond_$t exit $rc after $(( (SECONDS - t0) / 60 )) min $(date)" >> out/queue_hL.log
  (( rc != 0 )) && exit $rc
  (( SECONDS - t0 > 1800 )) && PREDS=events; return 0; }
fm s2c2_full_d17 --save_out
fm tops3_d17 --classes "Shirt,Coat,Pullover" --groups none --save_out
fm boots_tops_d17 --classes "Sneaker,Ankle boot,T-shirt/top,Pullover" --groups "Sneaker,Ankle boot|T-shirt/top,Pullover" --save_out
fm knit_shoes_d17 --classes "Pullover,Coat,Sneaker,Ankle boot" --groups "Pullover,Coat|Sneaker,Ankle boot" --save_out
fm tops_legs_d17 --classes "T-shirt/top,Shirt,Trouser,Dress" --groups "T-shirt/top,Shirt|Trouser,Dress" --save_out
fm bag_dress_d17 --classes "Sandal,Bag,Trouser,Dress" --groups "Sandal,Bag|Trouser,Dress" --save_out
fm shoes3_d17 --classes "Sneaker,Sandal,Ankle boot" --groups none --save_out
for N in 100 300 1000 3000; do fm s2c2_n${N}_d17 --n_ref $N --save_out; done
# Q8: per-level decay with 4,096 trajectories per seed, 6 levels, 6 seeds, no predictors
q "Q8 start"; N=4096 SUF=_n4096 PRED=none runs/run_hL.sh 6 0 1 2 3 4 5 || exit 1
# Q9 and Q10: crowded windows at 10 levels
q "Q9 start"; M=32 DENSE=17 RATIO=1.5 runs/run_hL.sh 10 0 1 2 || exit 1; M=32 DENSE=17 RATIO=1 runs/run_hL.sh 10 0 1 2 || exit 1
q "Q10 start"; DENSE=17 RATIO=1 runs/run_hL.sh 10 0 || exit 1
q "queue_next part A done"
