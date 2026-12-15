#!/bin/zsh
# X2 past the crowding limit: 4 levels, 128 points per class, gap ratios 0.75 and 0.5 (classes overlap), seeds 0 to 2,
# dense onset band. Waits for queue_x2.sh to end, then runs one at a time through run_hL.sh under mem_watch at 9.5 GB.
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f queue_x2.sh > /dev/null; do sleep 10; done
export DENSE=17
for r in 0.75 0.5; do for s in 0 1 2; do RATIO=$r runs/run_hL.sh 4 $s || exit 1; done; done
echo "=== x2b 4-level queue done $(date)" >> out/queue_hL.log
