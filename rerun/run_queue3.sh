#!/bin/zsh
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
for s in theory_tree theory_zhou; do
  echo "=== $s start $(date)" >> out/queue2.log
  .venv/bin/python $s.py 2>&1 | grep -v -i warn > out/$s.log
  echo "=== $s exit $pipestatus[1] $(date)" >> out/queue2.log
done
