#!/bin/zsh
# PLAN.md F9, the seed control, after run_f7sw.sh. The general U-Net recipe on 100 images per class (dropout 0.1, wd 0,
# 6,000 steps, width (64,128,128)) at init seeds 1 and 2 on the same 400 images as gen100. Gains, 512-sample copy checks,
# the D3 switched runs, and F8 tails at 4 onsets once run_jac_more.sh is done. Resumable: finished steps are skipped.
cd "$(dirname "$0")/.."            # run from depth/
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
PY=.venv/bin/python
job() {
  tag=$1; shift
  echo "=== $tag start $(date)" >> out/queue_f9.log
  $PY "$@" > out/$tag.log 2> out/$tag.err
  echo "=== $tag exit $? $(date)" >> out/queue_f9.log
}
trained() { $PY -c "import torch,sys; sys.exit(0 if torch.load('out/fmnist_net_$1.pt', map_location='cpu')['steps'] >= 6000 else 1)" 2>/dev/null }
echo "=== f9 waiting for run_f7sw.sh $(date)" >> out/queue_f9.log
until grep -q "f7sw ALL DONE" out/queue_f7sw.log 2>/dev/null; do sleep 120; done
for s in 1 2; do
  trained gen100s$s || job fmnist_net_train_gen100s$s fmnist_net.py train --name gen100s$s --n_per_class 100 --steps 6000 --init_seed $s
done
[ -f out/fmnist_net_gain_seed100.json ] || job fmnist_net_gain_seed100 fmnist_net.py gain --nets gen100s1 gen100s2 --n_per_class 100 --tag seed100
export OMP_NUM_THREADS=4
for s in 1 2; do
  [ -s out/mem_check_gen100s$s.jsonl ] || job mem_check_gen100s$s mem_check.py --name gen100s$s --n_per_class 100 --n 512 --steps 24
done
export OMP_NUM_THREADS=1
( until grep -q "jac ALL DONE" out/queue_jac.log 2>/dev/null; do sleep 120; done
  echo "=== jac f9 start $(date)" >> out/queue_f9.log
  OMP_NUM_THREADS=3 $PY jac_tail.py gen100s1 gen100s2 >> out/jac_tail.log 2>&1
  echo "=== jac f9 exit $? $(date)" >> out/queue_f9.log ) &
for s in 1 2; do
  [ -f out/fmnist_net_switch_d3s$s.json ] || job fmnist_net_switch_d3s$s fmnist_net.py switch --above exact --below gen100s$s --n_per_class 100 --tag d3s$s
done
wait
echo "=== f9 ALL DONE $(date)" >> out/queue_f9.log
