#!/bin/zsh
# QUEUE_next.md, part B: Q7 (3 more seeds on the 7 full FashionMNIST sets, kappa 0.25 and 0.75 on the base set) and
# Q11 (MNIST). Waits for queue_next.sh (part A) to end. One run at a time, each under mem_watch at 9.5 GB.
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f queue_next.sh > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
fm() { t=$1; shift; [ -f out/fmnist_cond_$t.json ] && return 0
  local t0=$SECONDS; echo "=== fmnist_cond_$t start $(date)" >> out/queue_hL.log
  runs/mem_watch.sh 9.5 out/fmnist_cond_$t.log .venv/bin/python fmnist_cond.py --tag $t --dense 17 "$@"; local rc=$?
  echo "=== fmnist_cond_$t exit $rc after $(( (SECONDS - t0) / 60 )) min $(date)" >> out/queue_hL.log
  (( rc != 0 )) && exit $rc; return 0; }
all7() { suf=$1; shift
  fm s2c2_full_d17$suf "$@"
  fm tops3_d17$suf --classes "Shirt,Coat,Pullover" --groups none "$@"
  fm boots_tops_d17$suf --classes "Sneaker,Ankle boot,T-shirt/top,Pullover" --groups "Sneaker,Ankle boot|T-shirt/top,Pullover" "$@"
  fm knit_shoes_d17$suf --classes "Pullover,Coat,Sneaker,Ankle boot" --groups "Pullover,Coat|Sneaker,Ankle boot" "$@"
  fm tops_legs_d17$suf --classes "T-shirt/top,Shirt,Trouser,Dress" --groups "T-shirt/top,Shirt|Trouser,Dress" "$@"
  fm bag_dress_d17$suf --classes "Sandal,Bag,Trouser,Dress" --groups "Sandal,Bag|Trouser,Dress" "$@"
  fm shoes3_d17$suf --classes "Sneaker,Sandal,Ankle boot" --groups none "$@"; }
echo "=== Q7 start $(date)" >> out/queue_hL.log
for s in 1 2 3; do all7 _s$s --seed $s --predictors none; done
fm s2c2_full_d17_k --kappa 0.25 0.75 --predictors none
# Q11: MNIST through the same script. Class name j stands for digit j (FashionMNIST's label order).
echo "=== Q11 start $(date)" >> out/queue_hL.log
export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
fm mnist_4935_d17 --classes "Coat,Ankle boot,Dress,Sandal" --groups "Coat,Ankle boot|Dress,Sandal" --save_out
fm mnist_0617_d17 --classes "T-shirt/top,Shirt,Trouser,Sneaker" --groups "T-shirt/top,Shirt|Trouser,Sneaker" --save_out
fm mnist_2749_d17 --classes "Pullover,Sneaker,Coat,Ankle boot" --groups "Pullover,Sneaker|Coat,Ankle boot" --save_out
fm mnist_358_d17 --classes "Dress,Sandal,Bag" --groups none --save_out
echo "=== queue part B done $(date)" >> out/queue_hL.log
