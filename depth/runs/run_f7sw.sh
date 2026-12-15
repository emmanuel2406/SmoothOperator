#!/bin/zsh
# PLAN.md F7 switched runs, after run_f7.sh. The D3 switch on 100 images per class with each narrower U-Net below the
# onset, as for the weight-decay nets of F5. Resumable: a finished switched run is skipped.
cd "$(dirname "$0")/.."            # run from depth/
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
PY=.venv/bin/python
job() {
  tag=$1; shift
  echo "=== $tag start $(date)" >> out/queue_f7sw.log
  $PY "$@" > out/$tag.log 2> out/$tag.err
  echo "=== $tag exit $? $(date)" >> out/queue_f7sw.log
}
echo "=== f7sw waiting for run_f7.sh $(date)" >> out/queue_f7sw.log
until grep -q "f7 ALL DONE" out/queue_f7.log 2>/dev/null; do sleep 120; done
for nm in gen100c32:d3c32 gen100c48:d3c48; do
  [ -f out/fmnist_net_switch_${nm##*:}.json ] || job fmnist_net_switch_${nm##*:} fmnist_net.py switch --above exact --below ${nm%%:*} --n_per_class 100 --tag ${nm##*:}
done
echo "=== f7sw ALL DONE $(date)" >> out/queue_f7sw.log
