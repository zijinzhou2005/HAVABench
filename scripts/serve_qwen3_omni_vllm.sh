#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_HF_HOME="${DEFAULT_HF_HOME:-$ROOT/models/MLLM/huggingface}"
DEFAULT_HUGGINGFACE_HUB_CACHE="${DEFAULT_HUGGINGFACE_HUB_CACHE:-$DEFAULT_HF_HOME/hub}"
DEFAULT_VLLM_CACHE_ROOT="${DEFAULT_VLLM_CACHE_ROOT:-$ROOT/models/MLLM/vllm}"
DEFAULT_VLLM_BIN="${DEFAULT_VLLM_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/vllm}}"
QWEN_LOCAL_SNAPSHOT="${QWEN_LOCAL_SNAPSHOT:-}"
if [[ -z "$QWEN_LOCAL_SNAPSHOT" ]]; then
  qwen_snapshots=("$DEFAULT_HUGGINGFACE_HUB_CACHE"/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/snapshots/*)
  if [[ -d "${qwen_snapshots[0]:-}" ]]; then
    QWEN_LOCAL_SNAPSHOT="${qwen_snapshots[0]}"
  fi
fi

export HF_HOME="${HF_HOME:-$DEFAULT_HF_HOME}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$DEFAULT_HUGGINGFACE_HUB_CACHE}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$DEFAULT_VLLM_CACHE_ROOT}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
if [[ -n "$QWEN_LOCAL_SNAPSHOT" ]]; then
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
fi

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  bash scripts/serve_qwen3_omni_vllm.sh

Important environment variables:
  MODEL                  Hugging Face/local model path. Default: local cached Qwen snapshot, fallback Qwen/Qwen3-Omni-30B-A3B-Instruct
  QWEN_LOCAL_SNAPSHOT    Explicit local snapshot directory to serve offline.
  VLLM_BIN               vLLM executable path. Default: $CONDA_PREFIX/bin/vllm or vllm from PATH.
  HF_HOME                Hugging Face home. Default: models/MLLM/huggingface
  HUGGINGFACE_HUB_CACHE  Hugging Face hub cache. Default: models/MLLM/huggingface/hub
  VLLM_CACHE_ROOT        vLLM cache root. Default: models/MLLM/vllm
  VLLM_USE_V1            vLLM engine selector. Default: 0 for Qwen3-Omni compatibility.
  SERVED_MODEL_NAME      Model name exposed by vLLM. Default: qwen3-omni-30b-a3b-instruct
  HOST                   Bind host. Default: 127.0.0.1
  PORT                   vLLM port. Default: 8901
  TENSOR_PARALLEL_SIZE   Tensor parallel size. Default: 1

All extra command-line arguments after the script name are passed to `vllm serve`.
EOF
  exit 0
fi

# Default to the Instruct checkpoint currently cached locally for HAVABench judging.
# Override env vars when hardware or deployment layout differs.
MODEL="${MODEL:-${QWEN_LOCAL_SNAPSHOT:-Qwen/Qwen3-Omni-30B-A3B-Instruct}}"
VLLM_BIN="${VLLM_BIN:-${DEFAULT_VLLM_BIN:-vllm}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8901}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
ALLOWED_LOCAL_MEDIA_PATH="${ALLOWED_LOCAL_MEDIA_PATH:-/}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-omni-30b-a3b-instruct}"

args=(
  "$MODEL"
  --host "$HOST"
  --port "$PORT"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --allowed-local-media-path "$ALLOWED_LOCAL_MEDIA_PATH"
  -tp "$TENSOR_PARALLEL_SIZE"
  --served-model-name "$SERVED_MODEL_NAME"
)

exec "$VLLM_BIN" serve "${args[@]}" "$@"
