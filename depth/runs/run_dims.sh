#!/bin/zsh
cd "$(dirname "$0")/.."            # run from depth/
for D in 2 4 8 16 64; do
  OMP_NUM_THREADS=3 ONSET_DEVICE=cpu .venv/bin/python hier_cond.py --G 2 --C 2 --ratio 3 --d $D --n_r0 24 --tag dim_hier_G2C2_ratio3_d$D > out/dim_hier_d$D.log 2>&1
done
echo DONE > out/dim_hier.done
