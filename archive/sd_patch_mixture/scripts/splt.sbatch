#!/bin/bash
# Time-dependent S-PL gate, kappa sweep for 3 prompt pairs (archive/sd_patch_mixture/scripts/run_splt.sh).
#   sbatch archive/sd_patch_mixture/scripts/splt.sbatch
#SBATCH --job-name=sd-splt
#SBATCH --partition=kempner_rtx
#SBATCH --account=kempner_undergrads
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=runs/slurm/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
./archive/sd_patch_mixture/scripts/run_splt.sh
