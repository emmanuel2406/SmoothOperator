#!/bin/zsh
# X2 at 8 levels: 128 points per class (16,384 points), gap ratios 1, 1.25 and 1.5, seeds 0 to 2, dense onset band.
# One run at a time through run_hL.sh, each under mem_watch at 9.5 GB.
cd "$(dirname "$0")/.."            # run from depth/
export DENSE=17
for r in 1 1.25 1.5; do for s in 0 1 2; do RATIO=$r runs/run_hL.sh 8 $s || exit 1; done; done
echo "=== x2d 8-level queue done $(date)" >> out/queue_hL.log
