#!/bin/zsh
# Waits for compose_unet.py to finish, then runs compose_global.py (one GPU job at a time).
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
while pgrep -f "python compose_unet.py" >/dev/null; do sleep 60; done
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
echo "=== compose_global start $(date)" >> out/queue5.log
.venv/bin/python compose_global.py > out/compose_global.log 2> out/compose_global.err
echo "=== compose_global exit $? $(date)" >> out/queue5.log
