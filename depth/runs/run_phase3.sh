#!/bin/zsh
# After the Phase 2 queue: C9 (validity), then the Mac-sized Phase 3 runs with a trained U-Net (reduced D2, D3, D4).
cd "$(dirname "$0")/.."            # run from depth/
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
PY=.venv/bin/python
until grep -q "phase2 ALL DONE" out/queue5.log; do sleep 20; done
job() {
  tag=$1; shift
  echo "=== $tag start $(date)" >> out/queue5.log
  $PY "$@" > out/$tag.log 2> out/$tag.err
  echo "=== $tag exit $? $(date)" >> out/queue5.log
}
# C9: sampler outputs on a 3,000-per-class reference set, then the validity metrics against the unseen 3,000 per class
job fmnist_cond_s2c2_n3000v fmnist_cond.py --n_ref 3000 --tag s2c2_n3000v --save_out
job fmnist_validity_s2c2_n3000v fmnist_validity.py --tag s2c2_n3000v
# D3: exact score above the onset, a U-Net trained on all 24,000 images below
job fmnist_net_train_gen fmnist_net.py train --name gen --steps 12000
job fmnist_net_switch_d3 fmnist_net.py switch --above exact --below gen --tag d3
# D2: memorising U-Net (100 images per class, long) above, regularised U-Net (same images, short, weight decay, dropout) below
job fmnist_net_train_mem fmnist_net.py train --name mem --n_per_class 100 --steps 12000 --dropout 0
job fmnist_net_train_reg fmnist_net.py train --name reg --n_per_class 100 --steps 1500 --wd 0.05 --dropout 0.2
job fmnist_net_switch_d2 fmnist_net.py switch --above mem --below reg --n_per_class 100 --tag d2
job fmnist_net_switch_d2x fmnist_net.py switch --above exact --below reg --n_per_class 100 --tag d2x
# D4: gain along nearest-neighbour gaps
job fmnist_net_gain_full fmnist_net.py gain --nets gen --tag full
job fmnist_net_gain_n100 fmnist_net.py gain --nets mem reg --n_per_class 100 --tag n100
echo "=== phase3 ALL DONE $(date)" >> out/queue5.log
