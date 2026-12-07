#!/bin/zsh
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
for s in compose_images compose_rf; do
  echo "=== $s start $(date)" >> out/queue4.log
  .venv/bin/python $s.py > out/$s.log 2> out/$s.err
  echo "=== $s exit $? $(date)" >> out/queue4.log
done
echo "=== ALL DONE $(date)" >> out/queue4.log
