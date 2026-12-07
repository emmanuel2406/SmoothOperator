#!/bin/zsh
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
until grep -q "compose_global2 exit" out/queue5.log; do sleep 60; done
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
echo "=== compose_hybrid_trained start $(date)" >> out/queue5.log
.venv/bin/python compose_hybrid_trained.py > out/compose_hybrid_trained.log 2> out/compose_hybrid_trained.err
echo "=== compose_hybrid_trained exit $? $(date)" >> out/queue5.log
