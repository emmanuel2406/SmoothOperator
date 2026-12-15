#!/bin/zsh
# X2 in PLAN_next.md: crowded windows. 4 levels, 128 points per class, gap ratios 2, 1.5, 1.25 and 1, seeds 0 to 2,
# with the dense onset band. One run at a time through run_hL.sh, each under mem_watch at 9.5 GB.
cd "$(dirname "$0")/.."            # run from depth/
export DENSE=17
for r in 2 1.5 1.25 1; do for s in 0 1 2; do RATIO=$r runs/run_hL.sh 4 $s || exit 1; done; done
echo "=== x2 4-level queue done $(date)" >> out/queue_hL.log
