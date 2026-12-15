#!/bin/bash
# Dense ramp-width sweep around the patchwork -> chimera switch (w in [1, 8]), plus hard / avg references.
set -e
cd "$(dirname "$0")/.."
source scripts/env.sh
GRID="--gate ramp hard avg --patch 8 --onset 0 0.3 --seeds 0 1 2 3 4 5 6 7 --trace
      --width 1 1.5 2 2.5 3 3.5 4 5 6 7 8"
python archive/sd_patch_mixture/sd_patch_mixture.py $GRID --prompt_a "a photo of a cat" --prompt_b "a photo of a dog" \
    --out sd_out/width_dense/cat_dog
python archive/sd_patch_mixture/sd_patch_mixture.py $GRID --prompt_a "a photo of a golden retriever" --prompt_b "a photo of a husky" \
    --out sd_out/width_dense/retriever_husky
