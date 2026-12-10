#!/bin/bash
# FashionMNIST k-class diffusion (experiments/fmnist/): train the UNet, then the kappa x onset sweep of the gain-capped
# learned denoiser (D_theta for t > t0, capped D_theta for t <= t0; sampling never reads the training set). Same script
# on SLURM and Modal:
#   sbatch scripts/fmnist.sbatch
#   MODAL_ENVIRONMENT=Diffusion-Creativity MODAL_TIMEOUT_MIN=60 \
#     modal run scripts/modal_run.py --cmd "./scripts/run_fmnist.sh"
# Knobs (env vars; on Modal put them inside --cmd): CLASSES, COND (none|label), STEPS, RUN, EXTRA (more train.py flags),
# KAPPAS, N (noise seeds), CAP_EXTRA (more cap_sweep.py flags), SKIP_TRAIN=1 (sweep an existing run), RESUME=1.
# For many seeds run cap_sweep.py shards in parallel instead (README, "Gain-capped sampler").
set -e
cd "$(dirname "$0")/.."
source scripts/env.sh
CLASSES=${CLASSES:-"Sandal,Sneaker,Ankle boot"}
COND=${COND:-none}
STEPS=${STEPS:-20000}
RUN=${RUN:-$(echo "$CLASSES" | tr 'A-Z' 'a-z' | tr -d '/' | tr ' ' '_' | tr ',' '-')_$COND}
KAPPAS=${KAPPAS:-"0.25 0.5 1 2"}
N=${N:-1024}
DIR=experiments/sd_out/fmnist/$RUN
echo "[run_fmnist] classes=$CLASSES cond=$COND steps=$STEPS run=$DIR"
if [ "${SKIP_TRAIN:-0}" != 1 ]; then
    python experiments/fmnist/train.py --classes "$CLASSES" --cond "$COND" --steps "$STEPS" --run "$RUN" \
        ${RESUME:+--resume} ${EXTRA:-}
fi
python experiments/fmnist/cap_sweep.py --run "$DIR" --kappa $KAPPAS --n "$N" ${CAP_EXTRA:-}
python experiments/fmnist/cap_analyze.py --run "$DIR"
