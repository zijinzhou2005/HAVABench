# Optional environment helper for HAVABench.
# Usage: source env.sh
# Override any of these variables before sourcing if your storage layout differs.

export HAVABENCH_ROOT="${HAVABENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HAVABENCH_ROOT/.cache/pip}"
export HF_HOME="${HF_HOME:-$HAVABENCH_ROOT/models/MLLM/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TORCH_HOME="${TORCH_HOME:-$HAVABENCH_ROOT/.cache/torch}"
export HAVA_EXPERT_CACHE_DIR="${HAVA_EXPERT_CACHE_DIR:-$HAVABENCH_ROOT/models/expert_model}"

mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$HAVA_EXPERT_CACHE_DIR"

# Activate your conda/venv environment first, then install dependencies with:
#   pip install vllm
#   pip install -r requirements.txt
