#!/bin/zsh
# Step-12000 rung of the D5 ladder: training exited before ladder_watch.sh copied it.
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
OMP_NUM_THREADS=4 .venv/bin/python mem_check.py --name mem >> out/mem_check.log 2>&1
echo "ladder: mem_check step 12000 exit $? $(date)" >> out/ladder_watch.log
ONSET_DEVICE=cpu OMP_NUM_THREADS=4 .venv/bin/python fmnist_net.py gain --nets mem12000 --n_per_class 100 --tag ladder12000 \
  > out/fmnist_net_gain_ladder12000.log 2> out/fmnist_net_gain_ladder12000.err
echo "ladder gain: step 12000 exit $? $(date)" >> out/ladder_watch.log
