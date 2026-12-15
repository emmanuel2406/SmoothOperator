#!/bin/zsh
# B3 extension: separation ratios below 1.5, to find where one onset stops picking one level (T5).
cd "$(dirname "$0")/.."            # run from depth/
one() {
  C=$1; R=$2; tag=hier_G2C${C}_ratio${R}_d32
  OMP_NUM_THREADS=2 ONSET_DEVICE=cpu .venv/bin/python hier_cond.py --G 2 --C $C --ratio $R --d 32 --n_r0 24 --tag $tag > out/$tag.log 2> out/$tag.err
}
for R in 1.0 1.1 1.2 1.3; do
  one 2 $R & one 8 $R & wait
done
echo DONE > out/b3_limit.done
