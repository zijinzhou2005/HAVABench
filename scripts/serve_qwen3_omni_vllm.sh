#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

# Qwen3-Omni vLLM serving for HAVABench MLLM judging.
# Default mode starts one endpoint. Set PARALLEL_WORKERS=8 to start one
# independent single-GPU endpoint per H200 for data-parallel evaluation.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_HF_HOME="${DEFAULT_HF_HOME:-$ROOT/models/MLLM/huggingface}"
DEFAULT_HUGGINGFACE_HUB_CACHE="${DEFAULT_HUGGINGFACE_HUB_CACHE:-$DEFAULT_HF_HOME/hub}"
DEFAULT_VLLM_CACHE_ROOT="${DEFAULT_VLLM_CACHE_ROOT:-$ROOT/models/MLLM/vllm}"
DEFAULT_VLLM_BIN="${DEFAULT_VLLM_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/vllm}}"
DEFAULT_QWEN_THINKING_SNAPSHOT="$ROOT/models/MLLM/modelscope/Qwen3-Omni-30B-A3B-Thinking"
QWEN_LOCAL_SNAPSHOT="${QWEN_LOCAL_SNAPSHOT:-}"
QWEN_MODEL_VARIANT="${QWEN_MODEL_VARIANT:-instruct}"

if [[ -z "$QWEN_LOCAL_SNAPSHOT" ]]; then
  if [[ "$QWEN_MODEL_VARIANT" == "thinking" ]]; then
    if [[ -d "$DEFAULT_QWEN_THINKING_SNAPSHOT" ]]; then
      QWEN_LOCAL_SNAPSHOT="$DEFAULT_QWEN_THINKING_SNAPSHOT"
    else
      qwen_snapshots=("$DEFAULT_HUGGINGFACE_HUB_CACHE"/models--Qwen--Qwen3-Omni-30B-A3B-Thinking/snapshots/*)
      if [[ -d "${qwen_snapshots[0]:-}" ]]; then
        QWEN_LOCAL_SNAPSHOT="${qwen_snapshots[0]}"
      fi
    fi
  else
    qwen_snapshots=("$DEFAULT_HUGGINGFACE_HUB_CACHE"/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/snapshots/*)
    if [[ -d "${qwen_snapshots[0]:-}" ]]; then
      QWEN_LOCAL_SNAPSHOT="${qwen_snapshots[0]}"
    fi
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
  QWEN_MODEL_VARIANT=thinking PARALLEL_WORKERS=8 GPU_IDS=0,1,2,3,4,5,6,7 bash scripts/serve_qwen3_omni_vllm.sh

Important environment variables:
  MODEL                  Hugging Face/local model path. Default: local Qwen snapshot, fallback Qwen/Qwen3-Omni-30B-A3B-Instruct.
  QWEN_MODEL_VARIANT     instruct or thinking. Default: instruct. thinking uses models/MLLM/modelscope/Qwen3-Omni-30B-A3B-Thinking when present.
  QWEN_LOCAL_SNAPSHOT    Explicit local snapshot directory to serve offline.
  VLLM_BIN               vLLM executable path. Default: $CONDA_PREFIX/bin/vllm or vllm from PATH.
  HF_HOME                Hugging Face home. Default: models/MLLM/huggingface.
  HUGGINGFACE_HUB_CACHE  Hugging Face hub cache. Default: models/MLLM/huggingface/hub.
  VLLM_CACHE_ROOT        vLLM cache root. Default: models/MLLM/vllm.
  VLLM_USE_V1            vLLM engine selector. Default: 0 for Qwen3-Omni compatibility.
  SERVED_MODEL_NAME      Model name exposed by vLLM. Default follows QWEN_MODEL_VARIANT.
  HOST                   Bind host. Default: 127.0.0.1.
  CLIENT_HOST            Host printed for evaluate.py. Default: 127.0.0.1.
  PORT                   Single endpoint port. Default: 8901.
  BASE_PORT              First data-parallel worker port. Default: PORT.
  PARALLEL_WORKERS       Number of independent single-GPU workers, 1-8. Default: 1.
  GPU_IDS                Comma-separated GPU ids. Default: 0..PARALLEL_WORKERS-1.
  TENSOR_PARALLEL_SIZE   Tensor parallel size for single-endpoint mode. Default: 1.
  LOG_ROOT               Log directory for data-parallel workers.
  PREWARM_PROCESSOR      Load AutoProcessor once before workers. Default: 0.

All extra command-line arguments after the script name are passed to `vllm serve`.
EOF
  exit 0
fi

if [[ "$QWEN_MODEL_VARIANT" == "thinking" ]]; then
  DEFAULT_MODEL_ID="Qwen/Qwen3-Omni-30B-A3B-Thinking"
  DEFAULT_SERVED_MODEL_NAME="qwen3-omni-30b-a3b-thinking"
else
  DEFAULT_MODEL_ID="Qwen/Qwen3-Omni-30B-A3B-Instruct"
  DEFAULT_SERVED_MODEL_NAME="qwen3-omni-30b-a3b-instruct"
fi

MODEL="${MODEL:-${QWEN_LOCAL_SNAPSHOT:-$DEFAULT_MODEL_ID}}"
VLLM_BIN="${VLLM_BIN:-${DEFAULT_VLLM_BIN:-vllm}}"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}}"
PYTHON_BIN="${PYTHON_BIN:-python}"
HOST="${HOST:-127.0.0.1}"
CLIENT_HOST="${CLIENT_HOST:-127.0.0.1}"
PORT="${PORT:-8901}"
BASE_PORT="${BASE_PORT:-$PORT}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
ALLOWED_LOCAL_MEDIA_PATH="${ALLOWED_LOCAL_MEDIA_PATH:-/}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$DEFAULT_SERVED_MODEL_NAME}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-1}"
GPU_IDS="${GPU_IDS:-}"
WORKER_START_DELAY_SEC="${WORKER_START_DELAY_SEC:-2}"
PREWARM_PROCESSOR="${PREWARM_PROCESSOR:-0}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
LOG_MODEL_NAME="${SERVED_MODEL_NAME//\//_}"
LOG_MODEL_NAME="${LOG_MODEL_NAME//:/_}"
LOG_ROOT="${LOG_ROOT:-outputs/vllm_logs/${LOG_MODEL_NAME}}"

if (( PARALLEL_WORKERS < 1 || PARALLEL_WORKERS > 8 )); then
  echo "PARALLEL_WORKERS must be between 1 and 8, got $PARALLEL_WORKERS." >&2
  exit 2
fi

if [[ -z "$GPU_IDS" ]]; then
  GPU_IDS="$(seq -s, 0 $((PARALLEL_WORKERS - 1)))"
fi

IFS=',' read -r -a gpu_array <<< "$GPU_IDS"
if (( ${#gpu_array[@]} < PARALLEL_WORKERS )); then
  echo "GPU_IDS has ${#gpu_array[@]} GPU(s), but PARALLEL_WORKERS=$PARALLEL_WORKERS." >&2
  exit 2
fi

common_args=(
  "$MODEL"
  --host "$HOST"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --allowed-local-media-path "$ALLOWED_LOCAL_MEDIA_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
)

if [[ "$TRUST_REMOTE_CODE" == "1" || "$TRUST_REMOTE_CODE" == "true" ]]; then
  common_args+=(--trust-remote-code)
fi

if (( PARALLEL_WORKERS == 1 )); then
  exec "$VLLM_BIN" serve "${common_args[@]}" --port "$PORT" -tp "$TENSOR_PARALLEL_SIZE" "$@"
fi

if [[ "$TENSOR_PARALLEL_SIZE" != "1" ]]; then
  echo "PARALLEL_WORKERS mode expects TENSOR_PARALLEL_SIZE=1, got $TENSOR_PARALLEL_SIZE." >&2
  exit 2
fi

mkdir -p "$LOG_ROOT"

if [[ "$PREWARM_PROCESSOR" == "1" ]]; then
  echo "[Prewarm] loading Qwen processor once before parallel workers"
  "$PYTHON_BIN" - "$MODEL" <<'PYPREWARM'
import sys
from transformers import AutoProcessor
model = sys.argv[1]
processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
print(f"[Prewarm] processor={processor.__class__.__name__}")
PYPREWARM
fi

pids=()
base_urls=()

cleanup() {
  if (( ${#pids[@]} > 0 )); then
    kill "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup INT TERM

for worker_index in $(seq 0 $((PARALLEL_WORKERS - 1))); do
  gpu_id="${gpu_array[$worker_index]}"
  port=$((BASE_PORT + worker_index))
  log_path="$LOG_ROOT/worker_${worker_index}_gpu_${gpu_id}_port_${port}.log"
  base_urls+=("http://${CLIENT_HOST}:${port}")

  echo "[worker $worker_index/$PARALLEL_WORKERS gpu=$gpu_id port=$port] log=$log_path"
  (
    vllm_bin="$VLLM_BIN"
    unset VLLM_BIN
    export CUDA_VISIBLE_DEVICES="$gpu_id"
    exec "$vllm_bin" serve "${common_args[@]}" --port "$port" "$@"
  ) >"$log_path" 2>&1 &
  pids+=("$!")
  if (( worker_index + 1 < PARALLEL_WORKERS )) && [[ "$WORKER_START_DELAY_SEC" != "0" ]]; then
    sleep "$WORKER_START_DELAY_SEC"
  fi
done

base_urls_csv="$(IFS=,; echo "${base_urls[*]}")"
echo
echo "Use this for HAVABench evaluation:"
echo "  export MLLM_BASE_URLS=$base_urls_csv"
echo "  export MLLM_MODEL=$SERVED_MODEL_NAME"
echo
echo "Waiting on vLLM worker processes. Press Ctrl-C to stop all workers."

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"
