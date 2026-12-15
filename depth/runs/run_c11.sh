#!/bin/zsh
cd "$(dirname "$0")/.."            # run from depth/
until grep -q "DONE\|Traceback" out/t9_blend_validity.log; do sleep 20; done
echo "=== c11_sde start $(date)" >> out/queue5.log
OMP_NUM_THREADS=3 ONSET_DEVICE=cpu .venv/bin/python c11_sde.py > out/c11_sde.log 2> out/c11_sde.err
echo "=== c11_sde exit $? $(date)" >> out/queue5.log
