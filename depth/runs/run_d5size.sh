#!/bin/zsh
# After run_after3b.sh: D5 data-size knob. The general U-Net recipe (dropout 0.1, wd 0, 6,000 steps) on 100, 300 and
# 1,000 images per class; with gen3k (3,000) and gen (6,000) that is five sizes. Then gains on each net's own set
# and 512-sample copy checks.
cd "$(dirname "$0")/.."            # run from depth/
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
PY=.venv/bin/python
until grep -q "after3b ALL DONE" out/queue5.log; do sleep 30; done
job() {
  tag=$1; shift
  echo "=== $tag start $(date)" >> out/queue5.log
  $PY "$@" > out/$tag.log 2> out/$tag.err
  echo "=== $tag exit $? $(date)" >> out/queue5.log
}
for n in 100 300 1000; do
  job fmnist_net_train_gen$n fmnist_net.py train --name gen$n --n_per_class $n --steps 6000
done
job fmnist_net_gain_size100 fmnist_net.py gain --nets gen100 mem reg --n_per_class 100 --tag size100
job fmnist_net_gain_size300 fmnist_net.py gain --nets gen300 --n_per_class 300 --tag size300
job fmnist_net_gain_size1000 fmnist_net.py gain --nets gen1000 --n_per_class 1000 --tag size1000
job fmnist_net_gain_size3000 fmnist_net.py gain --nets gen3k --n_per_class 3000 --tag size3000
export OMP_NUM_THREADS=4
for nm in gen100:100 gen300:300 gen1000:1000 gen3k:3000 gen:6000; do
  job mem_check_${nm%%:*} mem_check.py --name ${nm%%:*} --n_per_class ${nm##*:} --n 512 --steps 24
done
echo "=== d5size ALL DONE $(date)" >> out/queue5.log
