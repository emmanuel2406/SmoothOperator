#!/bin/zsh
cd "/Users/davinyin1/Downloads/CS 2243/project/rerun"
until grep -q "overlap ALL DONE" out/queue5.log; do sleep 60; done
export OMP_NUM_THREADS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
for job in "28 0" "0 1" "14 1"; do
  set -- ${=job}; tag=$1; [ $2 != 0 ] && tag=$1_seed$2
  echo "=== overlap $tag start $(date)" >> out/queue5.log
  .venv/bin/python compose_overlap_seed.py $1 $2 > out/compose_overlap_$tag.log 2> out/compose_overlap_$tag.err
  echo "=== overlap $tag exit $? $(date)" >> out/queue5.log
done
echo "=== queue8 ALL DONE $(date)" >> out/queue5.log
