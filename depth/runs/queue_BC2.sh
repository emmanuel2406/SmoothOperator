#!/bin/zsh
# QUEUE_next.md parts 1 and 2: Q12, Q13, stop rule S3, F (rerun of the 33 crowded hierarchy runs made before L_flip
# existed, originals kept in out/pre_flip/), Q7, Q11, Q14, Q15 (skipped if S3 fires), Q16, Q17, Q18. Replaces
# queue_partBC.sh at its Q12; finished outputs are skipped. One run at a time, each under mem_watch at 9.5 GB.
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f "queue_next.sh|queue_partBC.sh|run_hL.sh|bin/python[0-9.]* +(hierL_cond|fmnist_cond)[.]py" > /dev/null; do sleep 15; done
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
q() { echo "=== $1 $(date)" >> out/queue_hL.log; }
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
ALL10="T-shirt/top,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
c13() { suf=$1; shift
  fm tops4_d17$suf --classes "T-shirt/top,Pullover,Coat,Shirt" --groups none --predictors none "$@"
  fm shirt_pull_d17$suf --classes "Shirt,Pullover" --groups none --predictors none "$@"
  fm pull_coat_d17$suf --classes "Pullover,Coat" --groups none --predictors none "$@"
  fm shirt_coat_d17$suf --classes "Shirt,Coat" --groups none --predictors none "$@"
  fm tops5_d17$suf --classes "T-shirt/top,Pullover,Dress,Coat,Shirt" --groups none --predictors none "$@"
  fm shirt_tshirt_d17$suf --classes "Shirt,T-shirt/top" --groups none --predictors none "$@"
  fm sandal_sneaker_d17$suf --classes "Sandal,Sneaker" --groups none --predictors none "$@"
  fm all10_d17$suf --classes "$ALL10" --groups none --predictors none "$@"; }
# Q12: the damage curve against the class window in half-gaps, 4 levels, 3 points-per-class counts
q "Q12 start"; for m in 128 8 512; do for r in 0.9 0.8 0.7 0.6; do M=$m DENSE=17 RATIO=$r runs/run_hL.sh 4 0 1 2 || exit 1; done; done
# Q13: 8 crowded FashionMNIST sets, then stop rule S3
q "Q13 start"; c13 ""
.venv/bin/python s3_check.py >> out/queue_hL.log 2>&1; S3=$?; q "S3 check exit $S3"
# F: rerun the crowded hierarchy runs made before L_flip existed (deterministic, same seeds), so every hierarchy point has
# the flips-only rule. Each original moves to out/pre_flip/ just before its rerun.
q "F start"; mkdir -p out/pre_flip
refl() { L=$1 M=$2 R=$3; for s in 0 1 2; do t=hierL${L}_b2M${M}_ratio${R}_d32_s$s
  if [ -f out/$t.json ] && ! grep -q L_flip out/$t.json; then mv out/$t.json out/$t.log out/pre_flip/ 2>/dev/null; fi; done
  M=$M DENSE=17 RATIO=$R runs/run_hL.sh $L 0 1 2 || exit 1; }
for r in 1.25 1 0.75 0.5; do refl 4 128 $r; done
for m in 8 32 512; do refl 4 $m 1; done
for r in 1.25 1; do refl 6 128 $r; done
for r in 1 1.25; do refl 8 128 $r; done
# Q7: 3 more seeds on the 7 full sets, kappa 0.25 and 0.75 on the base set
q "Q7 start"; for s in 1 2 3; do all7 _s$s --seed $s --predictors none; done
fm s2c2_full_d17_k --kappa 0.25 0.75 --predictors none
# Q11: MNIST, in a subshell so the data root does not leak into later runs
q "Q11 start"
( export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
  fm mnist_4935_d17 --classes "Coat,Ankle boot,Dress,Sandal" --groups "Coat,Ankle boot|Dress,Sandal" --save_out
  fm mnist_0617_d17 --classes "T-shirt/top,Shirt,Trouser,Sneaker" --groups "T-shirt/top,Shirt|Trouser,Sneaker" --save_out
  fm mnist_2749_d17 --classes "Pullover,Sneaker,Coat,Ankle boot" --groups "Pullover,Sneaker|Coat,Ankle boot" --save_out
  fm mnist_358_d17 --classes "Dress,Sandal,Bag" --groups none --save_out ) || exit 1
# Q14: depth at ratios 0.9 and 0.8
q "Q14 start"
for r in 0.9 0.8; do DENSE=17 RATIO=$r runs/run_hL.sh 6 0 1 2 || exit 1; DENSE=17 RATIO=$r runs/run_hL.sh 8 0 1 2 || exit 1; done
M=32 DENSE=17 RATIO=0.9 runs/run_hL.sh 10 0 1 2 || exit 1
# Q15: seeds on Q13's sets and on 100 and 300 per class, unless S3 fired
if (( S3 == 0 )); then
  q "Q15 start"
  for s in 1 2 3; do c13 _s$s --seed $s
    for n in 100 300; do fm s2c2_n${n}_d17_s$s --n_ref $n --seed $s --predictors none; done; done
else q "Q15 skipped: S3 fired"; fi
# Q16 and Q17: depth at ratio 1
q "Q16 start"
for l in 6 8 10 12; do M=8 DENSE=17 RATIO=1 runs/run_hL.sh $l 0 1 2 || exit 1; done
for l in 6 8; do M=32 DENSE=17 RATIO=1 runs/run_hL.sh $l 0 1 2 || exit 1; done
q "Q17 start"; M=8 DENSE=17 RATIO=1 runs/run_hL.sh 14 0 || exit 1
# Q18: all 10 classes at 100 to 3,000 per class
q "Q18 start"; for n in 100 300 1000 3000; do fm all10_n${n}_d17 --classes "$ALL10" --groups none --n_ref $n --predictors none; done
q "queue parts B and C done"
