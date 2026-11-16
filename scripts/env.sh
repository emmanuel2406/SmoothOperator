# Source before running: keeps model weights, pip/uv and compile caches on netscratch, off the home quota.
_NS=/n/netscratch/kdbrantley_lab/Lab/erassou/.cache
export HF_HOME=$_NS/huggingface
export TORCH_HOME=$_NS/torch
export TRITON_CACHE_DIR=$_NS/triton
export TORCHINDUCTOR_CACHE_DIR=$_NS/inductor
export PIP_CACHE_DIR=$_NS/pip
export UV_CACHE_DIR=$_NS/uv
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -d "$_REPO/.venv" ] && source "$_REPO/.venv/bin/activate"
