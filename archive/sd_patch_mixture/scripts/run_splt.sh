#!/bin/bash
# Time-dependent S-PL gate (Chen, arXiv:2502.19499): ramp half-width w_t = kappa * r_t / r_ref, on from the start.
# r_ref = measured r_commit (Protocol B): breed 1.59, cat/dog 2.12 (dragon/donkey: no window measured, use 2.12).
set -e
cd "$(dirname "$0")/.."
source scripts/env.sh
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7"}
KAPPAS=${KAPPAS:-"0 0.25 0.5 1 2 4 8 inf"}
OUT=${OUT:-sd_out/splt}
COMMON="--patch 8 --steps 50 --seeds $SEEDS --batch ${BATCH:-32}"
for pair in "lab_poodle|1.59|a photo of a labrador retriever|a photo of a poodle" \
            "cat_dog|2.12|a photo of a cat|a photo of a dog" \
            "dragon_donkey|2.12|a dragon flying in blue sky|a donkey flying in blue sky"; do
    IFS="|" read -r name rref pa pb <<< "$pair"
    python archive/sd_patch_mixture/sd_patch_mixture.py --gate soft splt --kappa $KAPPAS --r_ref $rref --onset_r inf $COMMON --trace \
        --prompt_a "$pa" --prompt_b "$pb" --out $OUT/$name
    python archive/sd_patch_mixture/sd_patch_mixture.py --gate A B $COMMON --prompt_a "$pa" --prompt_b "$pb" --out $OUT/$name/ref
    python archive/sd_patch_mixture/protocol_c_eval.py $OUT/$name --prompt_a "$pa" --prompt_b "$pb" --x kappa --marks
done
PAIRS=("lab_poodle|a photo of a labrador retriever|a photo of a poodle" "cat_dog|a photo of a cat|a photo of a dog"
       "dragon_donkey|a dragon flying in blue sky|a donkey flying in blue sky")
for s in 0 1 2; do
    python archive/sd_patch_mixture/plot_kappa_grid.py --root $OUT --pairs "${PAIRS[@]}" --gate splt --onr --onset inf \
        --values $KAPPAS --seeds $s --refs --out $OUT/figures/kappa_t_grid_s$s.png
done
