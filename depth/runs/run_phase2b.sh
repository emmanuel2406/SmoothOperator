#!/bin/zsh
# Rest of the Phase 2 queue after hier_G2C8_ratio5_d32: the small hierarchies on CPU (6 times faster there than on MPS),
# the FashionMNIST conditions on MPS at the same time. Replaces the tail of run_phase2.sh.
cd "$(dirname "$0")/.."            # run from depth/
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
PY=.venv/bin/python
job() {  # job <tag> <script> <args...>
  tag=$1; shift
  echo "=== $tag start $(date)" >> out/queue5.log
  $PY "$@" > out/$tag.log 2> out/$tag.err
  echo "=== $tag exit $? $(date)" >> out/queue5.log
}
(
  export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
  while pgrep -f "hier_cond.py --C 8 --ratio 5" > /dev/null; do sleep 5; done
  echo "=== hier_G2C8_ratio5_d32 exit (queue handed over) $(date)" >> out/queue5.log
  for R in 1.5 2 3 5; do job hier_G2C4_ratio${R}_d16 hier_cond.py --C 4 --ratio $R --d 16 --tag hier_G2C4_ratio${R}_d16; done
  for S in 1 2 4 8; do job hier_spread${S} hier_cond.py --C 2 --ratio 10 --spread $S --d 32 --tag hier_spread${S}; done
  echo "=== phase2 hier DONE $(date)" >> out/queue5.log
) &
export OMP_NUM_THREADS=1
while pgrep -f "hier_cond.py --C 8 --ratio 5" > /dev/null; do sleep 5; done      # MPS is free once that run ends
for N in 100 300 1000 3000; do job fmnist_cond_s2c2_n$N fmnist_cond.py --n_ref $N --tag s2c2_n$N; done
job fmnist_cond_s2c2_full fmnist_cond.py --tag s2c2_full --save_out
job fmnist_cond_boots_tops fmnist_cond.py --classes "Sneaker,Ankle boot,T-shirt/top,Pullover" --groups "Sneaker,Ankle boot|T-shirt/top,Pullover" --tag boots_tops
job fmnist_cond_bag_dress fmnist_cond.py --classes "Sandal,Bag,Trouser,Dress" --groups "Sandal,Bag|Trouser,Dress" --tag bag_dress
job fmnist_cond_knit_shoes fmnist_cond.py --classes "Pullover,Coat,Sneaker,Ankle boot" --groups "Pullover,Coat|Sneaker,Ankle boot" --tag knit_shoes
job fmnist_cond_tops_legs fmnist_cond.py --classes "T-shirt/top,Shirt,Trouser,Dress" --groups "T-shirt/top,Shirt|Trouser,Dress" --tag tops_legs
job fmnist_cond_shoes3 fmnist_cond.py --classes "Sneaker,Sandal,Ankle boot" --groups none --tag shoes3
job fmnist_cond_tops3 fmnist_cond.py --classes "Shirt,Coat,Pullover" --groups none --tag tops3
wait
echo "=== phase2 ALL DONE $(date)" >> out/queue5.log
