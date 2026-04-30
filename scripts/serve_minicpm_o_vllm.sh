#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

# Data-parallel vLLM serving for MiniCPM-o style OpenAI-compatible judging.
# Each worker owns one GPU and loads one full model copy.

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  PARALLEL_WORKERS=1 bash scripts/serve_minicpm_o_vllm.sh
  PARALLEL_WORKERS=8 GPU_IDS=0,1,2,3,4,5,6,7 bash scripts/serve_minicpm_o_vllm.sh

Important environment variables:
  MODEL                  Hugging Face/local model path. Default: openbmb/MiniCPM-o-4_5
  VLLM_BIN               vLLM executable path. Default: vllm
  SERVED_MODEL_NAME      Model name exposed by vLLM. Default: minicpm-o-4_5
  BASE_PORT              First vLLM port. Default: 8901
  HOST                   Bind host. Default: 127.0.0.1
  CLIENT_HOST            Host printed for evaluate.py. Default: 127.0.0.1
  PARALLEL_WORKERS       Number of independent vLLM workers, 1-8. Default: 1
  GPU_IDS                Comma-separated GPU ids. Default: 0..PARALLEL_WORKERS-1
  USE_FLAGOS             Set to 1 to export USE_FLAGOS=1 for MiniCPM-o acceleration.

All extra command-line arguments after the script name are passed to `vllm serve`.
EOF
  exit 0
fi

MODEL="${MODEL:-openbmb/MiniCPM-o-4_5}"
VLLM_BIN="${VLLM_BIN:-vllm}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-minicpm-o-4_5}"
HOST="${HOST:-127.0.0.1}"
CLIENT_HOST="${CLIENT_HOST:-127.0.0.1}"
BASE_PORT="${BASE_PORT:-8901}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-1}"
GPU_IDS="${GPU_IDS:-}"
DTYPE="${DTYPE:-auto}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
USE_FLAGOS="${USE_FLAGOS:-0}"
LOG_ROOT="${LOG_ROOT:-outputs/vllm_logs/minicpm_o_4_5}"
ALLOWED_LOCAL_MEDIA_PATH="${ALLOWED_LOCAL_MEDIA_PATH:-}"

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

mkdir -p "$LOG_ROOT"

common_args=(
  "$MODEL"
  --host "$HOST"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --served-model-name "$SERVED_MODEL_NAME"
)

if [[ "$TRUST_REMOTE_CODE" == "1" || "$TRUST_REMOTE_CODE" == "true" ]]; then
  common_args+=(--trust-remote-code)
fi

if [[ -n "$ALLOWED_LOCAL_MEDIA_PATH" ]]; then
  common_args+=(--allowed-local-media-path "$ALLOWED_LOCAL_MEDIA_PATH")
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
    export CUDA_VISIBLE_DEVICES="$gpu_id"
    if [[ "$USE_FLAGOS" == "1" || "$USE_FLAGOS" == "true" ]]; then
      export USE_FLAGOS=1
    fi
    exec "$VLLM_BIN" serve "${common_args[@]}" --port "$port" "$@"
  ) >"$log_path" 2>&1 &
  pids+=("$!")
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
