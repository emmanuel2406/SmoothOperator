#!/bin/zsh
# PLAN.md section F, GPU part, after run_d5wd.sh. F4: the D3 switch (exact above, U-Net below) with the 100, 300 and
# 1,000-per-class general nets on their own sets, and with the three weight-decay nets. Then the paired Gaussian
# tails on the CPU, and F6 validity of the new outputs. Resumable: finished outputs are skipped.
cd "$(dirname "$0")/.."            # run from depth/
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
PY=.venv/bin/python
job() {
  tag=$1; shift
  echo "=== $tag start $(date)" >> out/queue_ext.log
  $PY "$@" > out/$tag.log 2> out/$tag.err
  echo "=== $tag exit $? $(date)" >> out/queue_ext.log
}
# the data-size nets do not depend on the weight-decay queue: run them first, one GPU job at a time with that queue's
for nm in gen100:100:d3n100 gen300:300:d3n300 gen1000:1000:d3n1000; do
  a=(${(s.:.)nm})
  [ -f out/fmnist_net_switch_$a[3].json ] || job fmnist_net_switch_$a[3] fmnist_net.py switch --above exact --below $a[1] --n_per_class $a[2] --tag $a[3]
done
for t in d3n100:100 d3n300:300 d3n1000:1000 w_n100:100 w_n3000:3000; do
  [ -f out/fmnist_validity_${t%%:*}.json ] || job fmnist_validity_${t%%:*} fmnist_validity.py --source fmnist_net_switch --tag ${t%%:*} --n_ref ${t##*:}
done
until grep -q "d5wd ALL DONE" out/queue_wd.log; do sleep 60; done
for nm in gen100wd03:100:d3wd03 gen100wd1:100:d3wd1 gen100wd3:100:d3wd3; do
  a=(${(s.:.)nm})
  [ -f out/fmnist_net_switch_$a[3].json ] || job fmnist_net_switch_$a[3] fmnist_net.py switch --above exact --below $a[1] --n_per_class $a[2] --tag $a[3]
done
echo "=== ext ALL DONE $(date)" >> out/queue_ext.log
