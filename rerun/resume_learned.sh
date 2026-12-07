#!/bin/zsh
# Restart theory_learned.py after the requested pause; it skips the models finished before the pause.
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
sleep 14400
echo "=== theory_learned resume $(date)" >> out/queue.log
OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 \
  .venv/bin/python theory_learned.py > out/theory_learned.log 2> out/learned.err
echo "=== theory_learned exit $? $(date)" >> out/queue.log
