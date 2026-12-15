#!/bin/zsh
# Mini D5: gain of each saved memorising U-Net snapshot, on the CPU, as soon as ladder_watch.sh saves it.
cd "$(dirname "$0")/.."            # run from depth/
for S in 4000 5000 6000 7000 8000 9000 10000 11000 12000; do
  until [ -f out/fmnist_net_mem$S.pt ]; do
    sleep 60
    if grep -q "fmnist_net_train_mem exit" out/queue5.log && [ ! -f out/fmnist_net_mem$S.pt ]; then
      echo "ladder gain: training over, last snapshot before $S $(date)" >> out/ladder_watch.log; exit 0
    fi
  done
  ONSET_DEVICE=cpu OMP_NUM_THREADS=4 .venv/bin/python fmnist_net.py gain --nets mem$S --n_per_class 100 --tag ladder$S \
    > out/fmnist_net_gain_ladder$S.log 2> out/fmnist_net_gain_ladder$S.err
  echo "ladder gain: step $S exit $? $(date)" >> out/ladder_watch.log
done
