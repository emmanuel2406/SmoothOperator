#!/bin/bash
# Which ramp width memorizes most? Small w x patch size, plus pure-prompt A / B references ("training points").
set -e
cd "$(dirname "$0")/.."
source scripts/env.sh
SEEDS="--seeds 0 1 2 3 4 5 6 7"
GRID="--gate ramp --width 0 0.1 0.25 0.5 1 2 inf --patch 4 8 16 64 --onset 0 0.3 $SEEDS --trace"
for pair in "cat_dog|a photo of a cat|a photo of a dog" "retriever_husky|a photo of a golden retriever|a photo of a husky"; do
    IFS="|" read -r name pa pb <<< "$pair"
    python archive/sd_patch_mixture/sd_patch_mixture.py --gate A B --patch 8 $SEEDS --prompt_a "$pa" --prompt_b "$pb" \
        --out sd_out/memorization/$name/ref
    python archive/sd_patch_mixture/sd_patch_mixture.py $GRID --prompt_a "$pa" --prompt_b "$pb" \
        --out sd_out/memorization/$name
done
