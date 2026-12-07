#!/bin/bash
# FashionMNIST k-class diffusion (experiments/fmnist/): train the UNet, then the smoothing-onset sweep
# (exact ESF for t > t0, S-PL / learned score for t <= t0). Same script on SLURM and Modal:
#   sbatch scripts/fmnist.sbatch
#   MODAL_ENVIRONMENT=Diffusion-Creativity MODAL_TIMEOUT_MIN=60 \
#     modal run .claude/skills/modal-gpu/modal_run.py --cmd "./scripts/run_fmnist.sh"
# Knobs (env vars; on Modal put them inside --cmd): CLASSES, COND (none|label), STEPS, RUN, EXTRA (more train.py flags),
# KAPPAS, PROTOCOLS (nd switch), N (trials per onset cell), ONSET_EXTRA (more onset.py flags), SKIP_TRAIN=1 (sweep an existing run), RESUME=1.
set -e
cd "$(dirname "$0")/.."
source scripts/env.sh
CLASSES=${CLASSES:-"Sandal,Sneaker,Ankle boot"}
COND=${COND:-none}
STEPS=${STEPS:-20000}
RUN=${RUN:-$(echo "$CLASSES" | tr 'A-Z' 'a-z' | tr -d '/' | tr ' ' '_' | tr ',' '-')_$COND}
KAPPAS=${KAPPAS:-"0.25 0.5 1 2"}
PROTOCOLS=${PROTOCOLS:-"nd switch"}
N=${N:-256}
DIR=experiments/sd_out/fmnist/$RUN
echo "[run_fmnist] classes=$CLASSES cond=$COND steps=$STEPS run=$DIR"
if [ "${SKIP_TRAIN:-0}" != 1 ]; then
    python experiments/fmnist/train.py --classes "$CLASSES" --cond "$COND" --steps "$STEPS" --run "$RUN" \
        ${RESUME:+--resume} ${EXTRA:-}
fi
python experiments/fmnist/onset.py --run "$DIR" --smooth spl net --kappa $KAPPAS --protocol $PROTOCOLS --n "$N" ${ONSET_EXTRA:-}
