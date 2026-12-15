#!/bin/bash
# Sanity check of the S-PL kappa knob vs an explicit ramp width, with per-step gate traces.
set -e
cd "$(dirname "$0")/.."
source scripts/env.sh
GRID="--gate soft hard avg spl ramp --patch 8 --onset 0 0.3 --seeds 0 1 2 3 --trace
      --kappa 0 0.1 0.25 0.5 1.2 2 8 100 --width 0 0.25 0.5 1 2 4 8 16 inf"
python archive/sd_patch_mixture/sd_patch_mixture.py $GRID --prompt_a "a photo of a cat" --prompt_b "a photo of a dog" \
    --out sd_out/knob/cat_dog
python archive/sd_patch_mixture/sd_patch_mixture.py $GRID --prompt_a "a photo of a golden retriever" --prompt_b "a photo of a husky" \
    --out sd_out/knob/retriever_husky
