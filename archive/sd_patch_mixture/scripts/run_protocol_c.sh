#!/bin/bash
# Protocol C (EXPERIMENTS.md 4.3): smoothing onset placed by the measured windows.
# r_commit from Protocol B (sd_out/windows): breed 1.59, cat/dog 2.12.  Onsets r0 = {0.3, 0.6, 1, 2} x 1.59,
# r0 = 2.12, and inf (smooth from the start).  Soft (exact mixture) gate before r0; after it hard, ramp w=2 or avg.
set -e
cd "$(dirname "$0")/.."
source scripts/env.sh
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15"}
ONSETS=${ONSETS:-"0.48 0.95 1.59 2.12 3.18 inf"}
OUT=${OUT:-sd_out/protocol_c}
GRID="--gate soft hard ramp avg --width 2 --patch 8 --steps 50 --onset_r $ONSETS --seeds $SEEDS --batch ${BATCH:-32}"
for pair in "lab_poodle|a photo of a labrador retriever|a photo of a poodle" "cat_dog|a photo of a cat|a photo of a dog"; do
    IFS="|" read -r name pa pb <<< "$pair"
    python archive/sd_patch_mixture/sd_patch_mixture.py $GRID --prompt_a "$pa" --prompt_b "$pb" --out $OUT/$name
    python archive/sd_patch_mixture/protocol_c_eval.py $OUT/$name --prompt_a "$pa" --prompt_b "$pb" --marks 1.59 2.12
done
