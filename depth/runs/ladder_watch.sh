#!/bin/zsh
# Mini D5: keep a copy of the memorising U-Net every 1,000 steps (the training run overwrites its checkpoint every 500).
cd "$(dirname "$0")/.."            # run from depth/
log=out/fmnist_net_train_mem.log
for S in 4000 5000 6000 7000 8000 9000 10000 11000 12000; do
  until [ -f $log ] && grep -q "step $S/" $log; do
    sleep 30
    if grep -q "fmnist_net_train_mem exit" out/queue5.log; then exit 0; fi
  done
  sleep 30
  cp -p out/fmnist_net_mem.pt out/fmnist_net_mem$S.pt
  echo "ladder: saved mem step $S $(date)" >> out/ladder_watch.log
done
