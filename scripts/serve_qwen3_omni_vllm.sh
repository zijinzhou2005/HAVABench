#!/usr/bin/env bash
set -euo pipefail

# Default to the strongest open Qwen-Omni judge currently practical for local vLLM.
# Override env vars when hardware or deployment layout differs.
MODEL="${MODEL:-Qwen/Qwen3-Omni-30B-A3B-Thinking}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8901}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
ALLOWED_LOCAL_MEDIA_PATH="${ALLOWED_LOCAL_MEDIA_PATH:-/}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-}"

args=(
  "$MODEL"
  --host "$HOST"
  --port "$PORT"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --allowed-local-media-path "$ALLOWED_LOCAL_MEDIA_PATH"
  -tp "$TENSOR_PARALLEL_SIZE"
)

if [[ -n "$SERVED_MODEL_NAME" ]]; then
  args+=(--served-model-name "$SERVED_MODEL_NAME")
fi

exec vllm serve "${args[@]}"
