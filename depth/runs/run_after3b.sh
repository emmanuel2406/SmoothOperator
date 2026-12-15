#!/bin/zsh
# After run_phase3b.sh: D3 at low onsets (0.01 to 0.35), to find where the general U-Net starts copying.
cd "$(dirname "$0")/.."            # run from depth/
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
PY=.venv/bin/python
until grep -q "phase3b ALL DONE" out/queue5.log; do sleep 20; done
job() {
  tag=$1; shift
  echo "=== $tag start $(date)" >> out/queue5.log
  $PY "$@" > out/$tag.log 2> out/$tag.err
  echo "=== $tag exit $? $(date)" >> out/queue5.log
}
job fmnist_net_switch_d3lo fmnist_net.py switch --above exact --below gen --tag d3lo --r0_min 0.003 --r0_max 0.35 --n_r0 8
echo "=== after3b ALL DONE $(date)" >> out/queue5.log
