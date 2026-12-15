#!/bin/zsh
# D5 weight-decay knob (PLAN.md F5). The general U-Net recipe (dropout 0.1, 6,000 steps) on 100 images per class with
# AdamW weight decay 1, 3 and 0.3; with gen100 (weight decay 0) that is four values. Then gains on the 100-per-class
# set and 512-sample copy checks. Analysis d5_wd.py. Resumable: a net whose checkpoint has 6,000 steps is skipped,
# and so is a finished gain or copy check. (A reboot on 9 Dec stopped the first version at step 5,500 of the 0.3 net;
# that checkpoint is kept as fmnist_net_gen100wd03s5500.pt.)
cd "$(dirname "$0")/.."            # run from depth/
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
PY=.venv/bin/python
job() {
  tag=$1; shift
  echo "=== $tag start $(date)" >> out/queue_wd.log
  $PY "$@" > out/$tag.log 2> out/$tag.err
  echo "=== $tag exit $? $(date)" >> out/queue_wd.log
}
trained() { $PY -c "import torch,sys; sys.exit(0 if torch.load('out/fmnist_net_$1.pt', map_location='cpu')['steps'] >= 6000 else 1)" 2>/dev/null }
echo "=== d5wd restart $(date)" >> out/queue_wd.log
for w in 1:1 3:3 03:0.3; do
  nm=gen100wd${w%%:*}
  trained $nm || job fmnist_net_train_$nm fmnist_net.py train --name $nm --n_per_class 100 --steps 6000 --wd ${w##*:}
done
[ -f out/fmnist_net_gain_wd100.json ] || job fmnist_net_gain_wd100 fmnist_net.py gain --nets gen100wd03 gen100wd1 gen100wd3 --n_per_class 100 --tag wd100
export OMP_NUM_THREADS=4
for nm in gen100wd03 gen100wd1 gen100wd3; do
  [ -s out/mem_check_$nm.jsonl ] || job mem_check_$nm mem_check.py --name $nm --n_per_class 100 --n 512 --steps 24
done
echo "=== d5wd ALL DONE $(date)" >> out/queue_wd.log
