#!/bin/zsh
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
until grep -q "queue9 ALL DONE" out/queue5.log; do sleep 60; done
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
echo "=== fmnist_window_law start $(date)" >> out/queue5.log
.venv/bin/python fmnist_window_law.py > out/fmnist_window_law.log 2> out/fmnist_window_law.err
echo "=== fmnist_window_law exit $? $(date)" >> out/queue5.log
