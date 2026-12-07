#!/bin/zsh
# Second test queue, one job at a time. window_ode.py needs latent_sweep.py's outputs, so it runs last.
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
for s in theory_tree latent_sweep theory_zhou theory_classaware theory_tightbound window_ode; do
  echo "=== $s start $(date)" >> out/queue2.log
  .venv/bin/python $s.py 2>&1 | grep -v -i warn > out/$s.log
  echo "=== $s exit $pipestatus[1] $(date)" >> out/queue2.log
done
echo "=== ALL DONE $(date)" >> out/queue2.log
