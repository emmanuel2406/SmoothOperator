#!/bin/zsh
# PLAN.md F7, the capacity knob, after run_ext.sh. The general U-Net recipe (dropout 0.1, wd 0, 6,000 steps) on 100
# images per class at widths (32,64,64) and (48,96,96), against (64,128,128) for gen100. Then gains on the
# 100-per-class set and 512-sample copy checks. Resumable: a net whose checkpoint has 6,000 steps is skipped, and so is
# a finished gain or copy check.
cd "$(dirname "$0")/.."            # run from depth/
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
PY=.venv/bin/python
job() {
  tag=$1; shift
  echo "=== $tag start $(date)" >> out/queue_f7.log
  $PY "$@" > out/$tag.log 2> out/$tag.err
  echo "=== $tag exit $? $(date)" >> out/queue_f7.log
}
trained() { $PY -c "import torch,sys; sys.exit(0 if torch.load('out/fmnist_net_$1.pt', map_location='cpu')['steps'] >= 6000 else 1)" 2>/dev/null }
echo "=== f7 waiting for run_ext.sh $(date)" >> out/queue_f7.log
until grep -q "ext ALL DONE" out/queue_ext.log; do sleep 120; done
for w in c32:32,64,64 c48:48,96,96; do
  nm=gen100${w%%:*}
  trained $nm || job fmnist_net_train_$nm fmnist_net.py train --name $nm --n_per_class 100 --steps 6000 --ch ${w##*:}
done
[ -f out/fmnist_net_gain_ch100.json ] || job fmnist_net_gain_ch100 fmnist_net.py gain --nets gen100c32 gen100c48 --n_per_class 100 --tag ch100
export OMP_NUM_THREADS=4
for nm in gen100c32 gen100c48; do
  [ -s out/mem_check_$nm.jsonl ] || job mem_check_$nm mem_check.py --name $nm --n_per_class 100 --n 512 --steps 24
done
echo "=== f7 ALL DONE $(date)" >> out/queue_f7.log
