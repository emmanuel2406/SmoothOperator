#!/bin/bash
# Protocol C: smoothing onset at measured noise levels, labrador/poodle and cat/dog (archive/sd_patch_mixture/scripts/run_protocol_c.sh).
#   sbatch archive/sd_patch_mixture/scripts/protocol_c.sbatch
#SBATCH --job-name=sd-protocol-c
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
./archive/sd_patch_mixture/scripts/run_protocol_c.sh
