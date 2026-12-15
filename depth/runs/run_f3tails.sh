#!/bin/zsh
# PLAN.md F3 on the CPU: the gain ladder on the full set, then mixture tails with M components per class on the full
# set, paired with D3, and on 100 per class, paired with D2x; then the Gaussian tails that pair with the F4 U-Net runs.
# Resumable: finished outputs are skipped.
cd "$(dirname "$0")/.."            # run from depth/
export ONSET_DEVICE=cpu OMP_NUM_THREADS=4
PY=.venv/bin/python
$PY -c "import json,sys; sys.exit(0 if len(json.load(open('out/mixture_ladder.json')).get('6000', {}).get('rows', [])) >= 6 else 1)" 2>/dev/null || $PY mixture_ladder.py 6000 > out/mixture_ladder_6000.log 2>&1
run() {
  tag=$1; shift
  [ -f out/fmnist_net_switch_$tag.json ] && return
  echo "=== $tag start $(date)" >> out/queue_f3.log
  $PY fmnist_wiener.py --tag $tag "$@" > out/fmnist_wiener_$tag.log 2>&1
  echo "=== $tag exit $? $(date)" >> out/queue_f3.log
}
echo "=== f3tails restart $(date)" >> out/queue_f3.log
for M in 64 16 256 4 1024; do run w_fullM$M --components $M --pair d3; done
for M in 5 20 50; do run w_n100M$M --n_per_class 100 --components $M --pair d2x; done
for n in 300 1000; do
  until [ -f out/fmnist_net_switch_d3n$n.json ]; do sleep 60; done
  run w_n$n --n_per_class $n --pair d3n$n
done
echo "=== f3tails ALL DONE $(date)" >> out/queue_f3.log
