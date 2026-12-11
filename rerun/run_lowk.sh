#!/bin/zsh
# T4/T5 check: a level is smoothed only when kappa < h_level / r_level. Hierarchies at small kappa should show class damage.
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
export OMP_NUM_THREADS=1 ONSET_DEVICE=cpu
for ratio in 2 3; do
  tag=lowk_hier_G2C2_ratio${ratio}_d32
  echo "=== $tag start $(date)" >> out/queue5.log
  .venv/bin/python hier_cond.py --C 2 --ratio $ratio --d 32 --kappa 0.1 0.25 0.5 0.75 --tag $tag > out/$tag.log 2>&1
  echo "=== $tag exit $? $(date)" >> out/queue5.log
done
echo "=== lowk ALL DONE $(date)" >> out/queue5.log
