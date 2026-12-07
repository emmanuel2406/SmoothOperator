#!/bin/zsh
# When unet_dense reaches 12k in compose_global.py, stop it and run the shortened remainder (compose_global2.py).
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
until grep -q "unet_dense   step  12000" out/compose_global.log; do sleep 60; done
sleep 30; pkill -f run_queue5.sh; pkill -f "python compose_global.py"; sleep 5
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
echo "=== compose_global2 start $(date)" >> out/queue5.log
.venv/bin/python compose_global2.py > out/compose_global2.log 2> out/compose_global2.err
echo "=== compose_global2 exit $? $(date)" >> out/queue5.log
