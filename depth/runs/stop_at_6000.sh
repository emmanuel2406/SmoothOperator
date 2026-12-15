#!/bin/zsh
# Stop the general-purpose U-Nets (gen, gen3k) after their step-6000 checkpoint; the queue then uses that checkpoint.
cd "$(dirname "$0")/.."            # run from depth/
stop() {
  name=$1; log=out/fmnist_net_train_$name.log
  until [ -f $log ] && grep -q "step 6000/" $log; do sleep 30; done
  sleep 45
  pid=$(pgrep -f "fmnist_net.py train --name $name ")
  if [ -n "$pid" ]; then kill $pid; echo "=== stopped fmnist_net_train_$name after step 6000 $(date)" >> out/queue5.log; fi
}
stop gen
stop gen3k
