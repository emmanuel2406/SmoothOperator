#!/bin/bash
# Critical windows on the class tree (EXPERIMENTS.md 4.3), one GPU per task:
#   0 = Protocol A, DDIM (PF-ODE)   1 = Protocol A, eta = 1 (SDE)   2 = Protocol B, prompt switch
#   sbatch archive/sd_patch_mixture/scripts/windows.sbatch            # all three
#   sbatch --array=2 archive/sd_patch_mixture/scripts/windows.sbatch  # just one
#SBATCH --job-name=sd-windows
#SBATCH --partition=kempner_rtx
#SBATCH --account=kempner_undergrads
#SBATCH --array=0-2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm/%x_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "node=$(hostname) task=$SLURM_ARRAY_TASK_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
OUT=sd_out/windows
COMMON="--n_src 16 --reps 2 --n_t 16 --batch 16"
case "$SLURM_ARRAY_TASK_ID" in
    0) python archive/sd_patch_mixture/sd_critical_windows.py --protocol A $COMMON --eta 0.0 --out $OUT/A_ode ;;
    1) python archive/sd_patch_mixture/sd_critical_windows.py --protocol A $COMMON --eta 1.0 --out $OUT/A_sde ;;
    2) python archive/sd_patch_mixture/sd_critical_windows.py --protocol B $COMMON --eta 0.0 --out $OUT/B ;;
esac
