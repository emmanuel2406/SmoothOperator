# Source before running: keeps model weights, pip/uv and compile caches on netscratch, off the home quota.
_NS=${SMOOTHOP_CACHE:-/n/netscratch/kdbrantley_lab/Lab/erassou/.cache}   # Modal: /cache Volume
export HF_HOME=$_NS/huggingface
export TORCH_HOME=$_NS/torch
export TRITON_CACHE_DIR=$_NS/triton
export TORCHINDUCTOR_CACHE_DIR=$_NS/inductor
export PIP_CACHE_DIR=$_NS/pip
export UV_CACHE_DIR=$_NS/uv
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -d "$_REPO/.venv" ]; then source "$_REPO/.venv/bin/activate"; fi   # no .venv on Modal; must not fail under set -e
