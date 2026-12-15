#!/bin/zsh
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
for K in 0 14 8 20; do
  echo "=== overlap $K start $(date)" >> out/queue5.log
  .venv/bin/python compose_overlap.py $K > out/compose_overlap_$K.log 2> out/compose_overlap_$K.err
  echo "=== overlap $K exit $? $(date)" >> out/queue5.log
done
echo "=== overlap ALL DONE $(date)" >> out/queue5.log
