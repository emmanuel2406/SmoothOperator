#!/bin/zsh
# QUEUE_next.md part 7: Q41 stage A (8 classifiers), desk predictions, Q42 (8 KMNIST seed runs), check, S14,
# then wait for out/q41_pred.done, Q41 stage B (5 FashionMNIST and 4 KMNIST sets), check, S13.
# Q42 runs before stage B so the queue does not stall while the predictions are written. Finished work is skipped.
cd "$(dirname "$0")/.."            # run from depth/
while pgrep -f "queue_partF.sh|queue_partG.sh|queue_partH.sh|queue_partI.sh|run_hL.sh|bin/python[0-9.]* +(hierL_cond|fmnist_cond|theory/train_clf|theory/p5_qcurve|theory/p6_decomp|theory/p6_blend)[.]py" > /dev/null; do sleep 30; done
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
unset FREEZE
q() { echo "=== $1 $(date)" >> out/queue_hL.log; }
fm() { t=$1; shift; [ -f out/fmnist_cond_$t.json ] && return 0
  local t0=$SECONDS; echo "=== fmnist_cond_$t start $(date)" >> out/queue_hL.log
  runs/mem_watch.sh 9.5 out/fmnist_cond_$t.log .venv/bin/python fmnist_cond.py --tag $t --dense 17 "$@"; local rc=$?
  echo "=== fmnist_cond_$t exit $rc after $(( (SECONDS - t0) / 60 )) min $(date)" >> out/queue_hL.log
  (( rc != 0 )) && exit $rc; return 0; }
f() { t=$1; c=$2; shift 2; fm ${t}_d17 --classes "$c" --groups none --predictors none "$@"; }
T="T-shirt/top"; ALL10="$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
# The plain blend rewrites p6_blend.jsonl, so the Part 6 ALT blend rows follow it. The ALT decomp already ran once.
altb() { [ -f out/p6_altd.done ] || return 0
  for p in kmnist_clfL_ kmnist_clf1_; do
    ALT=$p ONLY='^kmnist' runs/mem_watch.sh 2 theory/p6_alt_$p.log .venv/bin/python theory/p6_blend.py; done
  ALT=mnist_clfL_ ONLY='^mnist_(2358|34589|all10)' runs/mem_watch.sh 2 theory/p6_alt_mnist.log .venv/bin/python theory/p6_blend.py
  q "p6_blend ALT rows appended"; }
chk() { local n=$1
  runs/mem_watch.sh 2 theory/p5_qcurve_$n.log .venv/bin/python theory/p5_qcurve.py; q "p5_qcurve after $n exit $?"
  runs/mem_watch.sh 2 theory/p6_decomp_$n.log .venv/bin/python theory/p6_decomp.py; q "p6_decomp after $n exit $?"
  runs/mem_watch.sh 2 theory/p6_blend_$n.log .venv/bin/python theory/p6_blend.py; q "p6_blend after $n exit $?"
  altb
  .venv/bin/python theory/p6_fit.py > theory/p6_fit_$n.log 2>&1; q "p6_fit after $n exit $?"
  .venv/bin/python theory/p7_rule.py > theory/p7_rule_$n.log 2>&1; q "p7_rule after $n exit $?"; }

# Q41 stage A: classifiers, so that B exists before any sampler run. cp -n never overwrites.
if [ ! -f out/train_q41.done ]; then
  q "Q41 stage A start"
  EPOCHS=3 CLF_PREFIX=fmnist_clfB_ runs/mem_watch.sh 9.5 out/train_q41_fm.log .venv/bin/python theory/train_clf.py \
    "Coat,Dress,Pullover" "Coat,Shirt,$T" "Pullover,Coat,Shirt,Dress,Bag" "$T,Pullover,Coat,Shirt,Sandal" || { q "train q41 fm exit 1"; exit 1; }
  for p in out/fmnist_clfB_*.pt; do cp -n $p out/fmnist_clf_${p#out/fmnist_clfB_}; done
  EPOCHS=3 CLF_PREFIX=kmnist_clf_ FMNIST_ROOT=$PWD/data/kmnist runs/mem_watch.sh 9.5 out/train_q41_km.log .venv/bin/python theory/train_clf.py \
    "Coat,Bag" "Trouser,Sandal,Ankle boot" "$T,Pullover,Sandal,Sneaker" "Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot" || { q "train q41 km exit 1"; exit 1; }
  touch out/train_q41.done; q "Q41 stage A done"
fi
# Q41 desk prediction: B from the new classifiers, then the rule's start and line HB for the 9 sets.
if [ ! -f out/q41_pred.done ] && [ ! -f theory/p7_pred_q41.log ]; then
  C1="coat_dress_pull=Coat,Dress,Pullover;coat_shirt_tshirt=Coat,Shirt,T-shirt/top;knit4_bag=Pullover,Coat,Shirt,Dress,Bag;tops4_sandal=T-shirt/top,Pullover,Coat,Shirt,Sandal;all10_n600@600=$ALL10"
  C2="kmnist_48=Coat,Bag;kmnist_159=Trouser,Sandal,Ankle boot;kmnist_0257=T-shirt/top,Pullover,Sandal,Sneaker;kmnist_3456789=Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
  OUT=p7_blend_cand.jsonl CAND="$C1" FMNIST_ROOT=$PWD/data/fashion_mnist CLF_PREFIX=fmnist_clf_ runs/mem_watch.sh 2 theory/p7_blend_cand_q41.log .venv/bin/python theory/p6_blend.py
  OUT=p7_blend_cand.jsonl CAND="$C2" FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_ runs/mem_watch.sh 2 theory/p7_blend_cand_q41.log .venv/bin/python theory/p6_blend.py
  .venv/bin/python theory/p7_rule.py > theory/p7_pred_q41.log 2>&1
  q "Q41 predictions ready in theory/p7_pred_q41.log"
fi

# Q42: seeds 1 and 2 on the 4 KMNIST sets line HB missed at 0.77 half-gaps.
q "Q42 start"
( export FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_
  for s in 1 2; do
    fm kmnist_1458_d17_s$s --classes "Trouser,Coat,Sandal,Bag" --groups none --predictors none --seed $s
    fm kmnist_13579_d17_s$s --classes "Trouser,Dress,Sandal,Sneaker,Ankle boot" --groups none --predictors none --seed $s
    fm kmnist_234567_d17_s$s --classes "Pullover,Dress,Coat,Sandal,Shirt,Sneaker" --groups none --predictors none --seed $s
    fm kmnist_789_d17_s$s --classes "Sneaker,Bag,Ankle boot" --groups none --predictors none --seed $s
  done ) || exit 1
chk q42
.venv/bin/python p7_stop.py S14 theory/p7_rule_q42.log >> out/queue_hL.log 2>&1; q "S14 check exit $?"

# Q41 stage B waits until the predictions are in RESULTS_plan.md.
q "Q41 waiting for out/q41_pred.done"
while [ ! -f out/q41_pred.done ]; do sleep 60; done
q "Q41 stage B start"
f coat_dress_pull "Coat,Dress,Pullover" --save_out;  f coat_shirt_tshirt "Coat,Shirt,$T" --save_out
f knit4_bag "Pullover,Coat,Shirt,Dress,Bag" --save_out;  f tops4_sandal "$T,Pullover,Coat,Shirt,Sandal" --save_out
f all10_n600 "$ALL10" --n_ref 600 --save_out
( export FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_
  f kmnist_48 "Coat,Bag" --save_out;  f kmnist_159 "Trouser,Sandal,Ankle boot" --save_out
  f kmnist_0257 "$T,Pullover,Sandal,Sneaker" --save_out
  f kmnist_3456789 "Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot" --save_out ) || exit 1
chk q41
.venv/bin/python p7_stop.py S13 theory/p7_rule_q41.log >> out/queue_hL.log 2>&1; q "S13 check exit $?"
q "queue part 7 done"
