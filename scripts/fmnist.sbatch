#!/bin/bash
# FashionMNIST k-class diffusion: train + gain-capped D_theta kappa x onset sweep (scripts/run_fmnist.sh). Knobs pass through:
#   sbatch scripts/fmnist.sbatch
#   CLASSES="Trouser,Bag" COND=label sbatch scripts/fmnist.sbatch
# The preferred backend is Modal (weights stay on the Volume); see experiments/fmnist/README.md.
#SBATCH --job-name=fmnist
#SBATCH --partition=kempner_rtx
#SBATCH --account=kempner_undergrads
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
./scripts/run_fmnist.sh
