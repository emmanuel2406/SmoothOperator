#!/bin/zsh
# Deeper hierarchies at 65,536 points: 12 levels with 32 points per class, 14 levels with 8, and 10-level controls at
# the same points per class. Seed by seed, one run at a time through run_hL.sh (each under mem_watch at 9.5 GB).
# Smoke test at 14 levels, 512 samples: true peak 3.6 GB. DENSE=17 adds onsets from 0.6 to 2.0 fine windows.
cd "$(dirname "$0")/.."            # run from depth/
export DENSE=17
# first, cheap: 4 levels at 8, 32, 128 and 512 points per class, to see how the peak moves with the number of competitors
for s in 0 1 2; do for m in 8 32 128 512; do M=$m runs/run_hL.sh 4 $s || exit 1; done; done
for s in 0 1 2; do
  M=32 runs/run_hL.sh 10 $s || exit 1
  M=32 runs/run_hL.sh 12 $s || exit 1
  M=8  runs/run_hL.sh 10 $s || exit 1
  M=8  runs/run_hL.sh 14 $s || exit 1
done
echo "=== deep queue done $(date)" >> out/queue_hL.log
