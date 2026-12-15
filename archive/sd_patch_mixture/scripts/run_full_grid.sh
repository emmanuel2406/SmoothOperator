#!/bin/bash
# Full SD per-patch sweep (EXPERIMENTS.md 3.2) for the coarse (cat/dog) and fine (two dog breeds) prompt pairs.
set -e
cd "$(dirname "$0")/.."
source scripts/env.sh
GRID="--gate soft hard spl avg --patch 4 8 16 64 --kappa 0.5 1.2 2.0 --onset 0 0.3 0.5 0.7 --seeds 0 1 2 3 4 5 6 7"
python archive/sd_patch_mixture/sd_patch_mixture.py $GRID --prompt_a "a photo of a cat" --prompt_b "a photo of a dog" \
    --out sd_out/cat_dog
python archive/sd_patch_mixture/sd_patch_mixture.py $GRID --prompt_a "a photo of a golden retriever" --prompt_b "a photo of a husky" \
    --out sd_out/retriever_husky
