#!/bin/zsh
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
for K in 28 0 14; do
  echo "=== overlap ${K}_dim0.5 start $(date)" >> out/queue5.log
  .venv/bin/python compose_overlap_seed.py $K 0 0.5 > out/compose_overlap_${K}_dim0.5.log 2> out/compose_overlap_${K}_dim0.5.err
  echo "=== overlap ${K}_dim0.5 exit $? $(date)" >> out/queue5.log
done
echo "=== queue9 ALL DONE $(date)" >> out/queue5.log
