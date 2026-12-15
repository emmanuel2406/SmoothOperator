#!/bin/zsh
# After run_phase3.sh: validity of network interpolants (same four metrics as C9).
cd "$(dirname "$0")/.."            # run from depth/
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
PY=.venv/bin/python
until grep -q "phase3 ALL DONE" out/queue5.log; do sleep 20; done
job() {
  tag=$1; shift
  echo "=== $tag start $(date)" >> out/queue5.log
  $PY "$@" > out/$tag.log 2> out/$tag.err
  echo "=== $tag exit $? $(date)" >> out/queue5.log
}
# D2 outputs against the 5,900 unseen images per class
job fmnist_validity_d2 fmnist_validity.py --source fmnist_net_switch --tag d2 --n_ref 100
job fmnist_validity_d2x fmnist_validity.py --source fmnist_net_switch --tag d2x --n_ref 100
# D3 with a held-out half: U-Net trained on 3,000 per class, validity against the other 3,000
job fmnist_net_train_gen3k fmnist_net.py train --name gen3k --n_per_class 3000 --steps ${GEN3K_STEPS:-12000}
job fmnist_net_switch_d3v fmnist_net.py switch --above exact --below gen3k --n_per_class 3000 --tag d3v
job fmnist_validity_d3v fmnist_validity.py --source fmnist_net_switch --tag d3v --n_ref 3000
echo "=== phase3b ALL DONE $(date)" >> out/queue5.log
