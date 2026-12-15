#!/bin/zsh
# PLAN.md F3, gain ladder at every data size, with the share of nearest pairs split across components. Waits for the
# running full-set ladder, then fills in every set (rows already computed are kept).
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f "mixture_ladder.py 6000" > /dev/null; do sleep 30; done
OMP_NUM_THREADS=3 .venv/bin/python mixture_ladder.py 100 300 1000 3000 6000 > out/mixture_ladder_all.log 2>&1
echo "ladder ALL DONE $(date)" >> out/mixture_ladder_all.log
