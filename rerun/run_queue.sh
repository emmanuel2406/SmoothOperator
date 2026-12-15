#!/bin/zsh
# Runs the queued theory tests one at a time (low memory). Waits for check_proposal.py to finish first.
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
while pgrep -f check_proposal.py >/dev/null; do sleep 20; done
for s in theory_rem theory_asym theory_sde; do
  echo "=== $s start $(date)" >> out/queue.log
  .venv/bin/python $s.py > out/$s.log 2>&1
  echo "=== $s exit $? $(date)" >> out/queue.log
done
echo "=== ALL DONE $(date)" >> out/queue.log
