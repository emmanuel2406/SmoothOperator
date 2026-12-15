#!/bin/zsh
# B3 extension, part 2: ratios below 1 (class centres closer than the within-class spread).
cd "$(dirname "$0")/.."            # run from depth/
until [ -f out/b3_limit.done ]; do sleep 15; done
one() {
  C=$1; R=$2; tag=hier_G2C${C}_ratio${R}_d32
  OMP_NUM_THREADS=2 ONSET_DEVICE=cpu .venv/bin/python hier_cond.py --G 2 --C $C --ratio $R --d 32 --n_r0 24 --tag $tag > out/$tag.log 2> out/$tag.err
}
one 2 0.5 & one 8 0.5 & wait
one 2 0.7 & one 8 0.7 & wait
one 8 0.85 & one 2 0.85 & wait
echo DONE > out/b3_limit2.done
