#!/bin/zsh
cd "$(dirname "$0")/.."            # run from depth/
until grep -q "c11_sde exit" out/queue5.log; do sleep 20; done
echo "=== c12_latent start $(date)" >> out/queue5.log
OMP_NUM_THREADS=3 ONSET_DEVICE=cpu .venv/bin/python c12_latent.py > out/c12_latent.log 2> out/c12_latent.err
echo "=== c12_latent exit $? $(date)" >> out/queue5.log
