#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DEFAULT_HF_HOME="${DEFAULT_HF_HOME:-$ROOT/models/MLLM/huggingface}"
DEFAULT_HUGGINGFACE_HUB_CACHE="${DEFAULT_HUGGINGFACE_HUB_CACHE:-$DEFAULT_HF_HOME/hub}"
DEFAULT_VLLM_CACHE_ROOT="${DEFAULT_VLLM_CACHE_ROOT:-$ROOT/models/MLLM/vllm}"
MINICPM_LOCAL_SNAPSHOT="${MINICPM_LOCAL_SNAPSHOT:-}"
if [[ -z "$MINICPM_LOCAL_SNAPSHOT" ]]; then
  minicpm_snapshots=("$DEFAULT_HUGGINGFACE_HUB_CACHE"/models--openbmb--MiniCPM-o-4_5/snapshots/*)
  if [[ -d "${minicpm_snapshots[0]:-}" ]]; then
    MINICPM_LOCAL_SNAPSHOT="${minicpm_snapshots[0]}"
  fi
fi

# Edit this block for normal HAVABench runs. Command-line flags below can still
# override these defaults for one-off tests.
PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VLLM_BIN="${VLLM_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/vllm}}"
VLLM_BIN="${VLLM_BIN:-vllm}"
DEFAULT_VIDEO_MODELS="${DEFAULT_VIDEO_MODELS:-ltx23,magi}"
DEFAULT_TARGETS="${DEFAULT_TARGETS:-A1_Speech_Naturalness}"

DEFAULT_WORKERS="${DEFAULT_WORKERS:-8}"
DEFAULT_GPU_IDS="${DEFAULT_GPU_IDS:-0,1,2,3,4,5,6,7}"
DEFAULT_MINICPM_MODEL="${DEFAULT_MINICPM_MODEL:-${MINICPM_LOCAL_SNAPSHOT:-openbmb/MiniCPM-o-4_5}}"
DEFAULT_SERVED_MODEL_NAME="${DEFAULT_SERVED_MODEL_NAME:-minicpm-o-4_5}"
DEFAULT_BASE_PORT="${DEFAULT_BASE_PORT:-8901}"
DEFAULT_HOST="${DEFAULT_HOST:-127.0.0.1}"
DEFAULT_CLIENT_HOST="${DEFAULT_CLIENT_HOST:-127.0.0.1}"
DEFAULT_READY_TIMEOUT_SEC="${DEFAULT_READY_TIMEOUT_SEC:-900}"
DEFAULT_RUN_NAME_PREFIX="${DEFAULT_RUN_NAME_PREFIX:-minicpm_mllm}"
DEFAULT_REUSE_VLLM="${DEFAULT_REUSE_VLLM:-0}"
DEFAULT_NO_STOP_VLLM="${DEFAULT_NO_STOP_VLLM:-0}"
DEFAULT_STRICT_MISSING_VIDEO="${DEFAULT_STRICT_MISSING_VIDEO:-0}"
DEFAULT_MLLM_VIDEO_NUM_FRAMES="${DEFAULT_MLLM_VIDEO_NUM_FRAMES:-32}"
DEFAULT_MLLM_TIMEOUT_SEC="${DEFAULT_MLLM_TIMEOUT_SEC:-300}"
DEFAULT_MLLM_MAX_TOKENS="${DEFAULT_MLLM_MAX_TOKENS:-2048}"
DEFAULT_MLLM_TEMPERATURE="${DEFAULT_MLLM_TEMPERATURE:-0}"
DEFAULT_OUTPUT_ROOT="${DEFAULT_OUTPUT_ROOT:-outputs}"
DEFAULT_VLLM_LOG_ROOT="${DEFAULT_VLLM_LOG_ROOT:-outputs/vllm_logs/minicpm_o_4_5}"

export HF_HOME="${HF_HOME:-$DEFAULT_HF_HOME}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$DEFAULT_HUGGINGFACE_HUB_CACHE}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$DEFAULT_VLLM_CACHE_ROOT}"
if [[ -n "$MINICPM_LOCAL_SNAPSHOT" ]]; then
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
fi

print_usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_minicpm_mllm_eval.sh

Edit the default config block at the top of this script for normal runs:
  DEFAULT_VIDEO_MODELS="ltx23,mova720,ovi"
  DEFAULT_TARGETS="A1_Speech_Naturalness,AV1_Lip_Sync"
  DEFAULT_WORKERS=8
  DEFAULT_GPU_IDS=0,1,2,3,4,5,6,7

You can still override defaults from the command line:
  bash scripts/run_minicpm_mllm_eval.sh \
    --video-model-name ltx23 \
    --video-model-name mova720 \
    --target A \
    --target AV1_Lip_Sync \
    --workers 8

Useful options:
  --python-bin PATH           Python used to run src/evaluate.py and readiness checks.
  --vllm-bin PATH             vLLM executable used to launch serving workers.
  --video-model-name NAME      Video model folder under data/videos. Repeatable.
  --video-model-names CSV      Comma-separated video model folders.
  --target TOKEN               Dimension or metric selector. Repeatable.
  --targets CSV                Comma-separated selectors.
  --workers N                  Number of vLLM workers and MLLM request workers. Default: 8.
  --gpus CSV                   GPU ids for vLLM workers. Default: 0..workers-1.
  --model MODEL                Hugging Face/local MiniCPM model. Default: local cached snapshot, fallback openbmb/MiniCPM-o-4_5.
  --served-model-name NAME     Name sent to vLLM/evaluate.py. Default: minicpm-o-4_5.
  --base-port PORT             First vLLM port. Default: 8901.
  --run-name-prefix PREFIX     Optional prefix; timestamp is always appended.
  --output-root PATH           Output root passed to evaluate.py. Default: outputs.
  --mllm-video-num-frames N    Frames sent to MLLM per video. Default: 32.
  --mllm-timeout-sec N         Per-request MLLM timeout. Default: 300.
  --mllm-max-tokens N          MLLM max generated tokens. Default: 2048.
  --mllm-temperature VALUE     MLLM judge temperature. Default: 0.
  --reuse-vllm                 Do not start/stop vLLM; only use existing endpoints.
  --no-stop-vllm               Keep vLLM running after evaluation.
  --strict-missing-video       Pass through to evaluate.py.
  --                          Extra arguments passed to src/evaluate.py.

Results are written by src/evaluate.py under:
  outputs/<video_model>/mllm_<judge_model>/<targets>/<run_name>/
EOF
}

split_csv_into_array() {
  local csv="$1"
  local -n out_ref="$2"
  local item
  IFS=',' read -r -a parts <<< "$csv"
  for item in "${parts[@]}"; do
    item="${item#"${item%%[![:space:]]*}"}"
    item="${item%"${item##*[![:space:]]}"}"
    if [[ -n "$item" ]]; then
      out_ref+=("$item")
    fi
  done
}

join_by_comma() {
  local IFS=,
  echo "$*"
}

wait_for_endpoint() {
  local url="$1"
  local timeout_sec="$2"
  local endpoint="${url%/}/v1/models"
  local start_ts
  local now_ts
  local elapsed
  local last_report=0
  local status=1
  local check_output=""

  start_ts="$(date +%s)"
  while true; do
    if check_output="$("$PYTHON_BIN" -c '
import sys
import urllib.request

url = sys.argv[1]
try:
    with urllib.request.urlopen(url, timeout=5) as response:
        if response.status < 500:
            print(url)
            sys.exit(0)
        print(f"HTTP {response.status}", file=sys.stderr)
except Exception as exc:
    print(str(exc), file=sys.stderr)
sys.exit(1)
' "$endpoint" 2>&1)"; then
      echo "$check_output"
      return 0
    fi

    now_ts="$(date +%s)"
    elapsed=$((now_ts - start_ts))
    if (( elapsed >= timeout_sec )); then
      echo "Timed out waiting for $endpoint after ${elapsed}s: $check_output" >&2
      return 1
    fi

    if (( elapsed - last_report >= 30 )); then
      echo "[Serve] still waiting for $endpoint (${elapsed}s elapsed): $check_output"
      last_report="$elapsed"
    fi

    check_serve_process_alive
    sleep 10
  done
}

print_vllm_log_tails() {
  local log_root="$1"
  local lines="${2:-120}"
  local matched=0
  local log_path

  if [[ ! -d "$log_root" ]]; then
    echo "[Logs] vLLM log directory does not exist: $log_root" >&2
    return
  fi

  echo "[Logs] showing last $lines lines from vLLM worker logs in $log_root" >&2
  for log_path in "$log_root"/worker_*_gpu_*_port_*.log; do
    if [[ ! -e "$log_path" ]]; then
      continue
    fi
    matched=1
    echo >&2
    echo "===== $log_path =====" >&2
    tail -n "$lines" "$log_path" >&2 || true
  done

  if [[ "$matched" == "0" ]]; then
    echo "[Logs] no worker logs matched: $log_root/worker_*_gpu_*_port_*.log" >&2
  fi
}

check_serve_process_alive() {
  if [[ -n "$SERVE_PID" ]] && ! kill -0 "$SERVE_PID" 2>/dev/null; then
    echo "[Error] MiniCPM-o vLLM launcher exited before endpoints became ready." >&2
    print_vllm_log_tails "$VLLM_LOG_ROOT" 160
    exit 1
  fi
}

VIDEO_MODELS=()
TARGETS=()
EXTRA_EVALUATE_ARGS=()
WORKERS="${PARALLEL_WORKERS:-$DEFAULT_WORKERS}"
GPU_IDS="${GPU_IDS:-$DEFAULT_GPU_IDS}"
MODEL="${MODEL:-$DEFAULT_MINICPM_MODEL}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$DEFAULT_SERVED_MODEL_NAME}"
BASE_PORT="${BASE_PORT:-$DEFAULT_BASE_PORT}"
HOST="${HOST:-$DEFAULT_HOST}"
CLIENT_HOST="${CLIENT_HOST:-$DEFAULT_CLIENT_HOST}"
READY_TIMEOUT_SEC="${READY_TIMEOUT_SEC:-$DEFAULT_READY_TIMEOUT_SEC}"
RUN_NAME_PREFIX="$DEFAULT_RUN_NAME_PREFIX"
REUSE_VLLM="$DEFAULT_REUSE_VLLM"
STOP_VLLM=1
if [[ "$DEFAULT_NO_STOP_VLLM" == "1" || "$DEFAULT_NO_STOP_VLLM" == "true" ]]; then
  STOP_VLLM=0
fi
STRICT_MISSING_VIDEO="$DEFAULT_STRICT_MISSING_VIDEO"
MLLM_VIDEO_NUM_FRAMES="$DEFAULT_MLLM_VIDEO_NUM_FRAMES"
MLLM_TIMEOUT_SEC_VALUE="$DEFAULT_MLLM_TIMEOUT_SEC"
MLLM_MAX_TOKENS="$DEFAULT_MLLM_MAX_TOKENS"
MLLM_TEMPERATURE="$DEFAULT_MLLM_TEMPERATURE"
OUTPUT_ROOT="$DEFAULT_OUTPUT_ROOT"
VLLM_LOG_ROOT="${LOG_ROOT:-$DEFAULT_VLLM_LOG_ROOT}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      print_usage
      exit 0
      ;;
    --python-bin)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --vllm-bin)
      VLLM_BIN="$2"
      shift 2
      ;;
    --video-model-name|--model-name)
      VIDEO_MODELS+=("$2")
      shift 2
      ;;
    --video-model-names|--model-names)
      split_csv_into_array "$2" VIDEO_MODELS
      shift 2
      ;;
    --target)
      TARGETS+=("$2")
      shift 2
      ;;
    --targets)
      split_csv_into_array "$2" TARGETS
      shift 2
      ;;
    --workers|--parallel-workers)
      WORKERS="$2"
      shift 2
      ;;
    --gpus|--gpu-ids)
      GPU_IDS="$2"
      shift 2
      ;;
    --model)
      MODEL="$2"
      shift 2
      ;;
    --served-model-name|--mllm-model)
      SERVED_MODEL_NAME="$2"
      shift 2
      ;;
    --base-port)
      BASE_PORT="$2"
      shift 2
      ;;
    --host)
      HOST="$2"
      shift 2
      ;;
    --client-host)
      CLIENT_HOST="$2"
      shift 2
      ;;
    --ready-timeout-sec)
      READY_TIMEOUT_SEC="$2"
      shift 2
      ;;
    --run-name-prefix)
      RUN_NAME_PREFIX="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --mllm-video-num-frames)
      MLLM_VIDEO_NUM_FRAMES="$2"
      shift 2
      ;;
    --mllm-timeout-sec)
      MLLM_TIMEOUT_SEC_VALUE="$2"
      shift 2
      ;;
    --mllm-max-tokens)
      MLLM_MAX_TOKENS="$2"
      shift 2
      ;;
    --mllm-temperature)
      MLLM_TEMPERATURE="$2"
      shift 2
      ;;
    --reuse-vllm)
      REUSE_VLLM=1
      shift
      ;;
    --no-stop-vllm)
      STOP_VLLM=0
      shift
      ;;
    --strict-missing-video)
      STRICT_MISSING_VIDEO=1
      shift
      ;;
    --)
      shift
      EXTRA_EVALUATE_ARGS+=("$@")
      break
      ;;
    *)
      echo "Unknown option: $1" >&2
      print_usage >&2
      exit 2
      ;;
  esac
done

if (( ${#VIDEO_MODELS[@]} == 0 )); then
  split_csv_into_array "$DEFAULT_VIDEO_MODELS" VIDEO_MODELS
fi

if (( ${#TARGETS[@]} == 0 )); then
  split_csv_into_array "$DEFAULT_TARGETS" TARGETS
fi

if (( ${#VIDEO_MODELS[@]} == 0 )); then
  echo "At least one --video-model-name or --video-model-names value is required." >&2
  exit 2
fi

if (( ${#TARGETS[@]} == 0 )); then
  echo "At least one --target or --targets value is required." >&2
  exit 2
fi

if [[ -z "$GPU_IDS" ]]; then
  GPU_IDS="$(seq -s, 0 $((WORKERS - 1)))"
fi

BASE_URLS=()
for worker_index in $(seq 0 $((WORKERS - 1))); do
  BASE_URLS+=("http://${CLIENT_HOST}:$((BASE_PORT + worker_index))")
done
MLLM_BASE_URLS_VALUE="$(join_by_comma "${BASE_URLS[@]}")"

SERVE_PID=""
cleanup() {
  if [[ -n "$SERVE_PID" && "$STOP_VLLM" == "1" ]]; then
    echo "[Cleanup] stopping MiniCPM-o vLLM launcher pid=$SERVE_PID"
    kill "$SERVE_PID" 2>/dev/null || true
    wait "$SERVE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "$REUSE_VLLM" == "0" ]]; then
  echo "[Serve] starting MiniCPM-o vLLM workers=$WORKERS gpus=$GPU_IDS base_port=$BASE_PORT"
  MODEL="$MODEL" \
  SERVED_MODEL_NAME="$SERVED_MODEL_NAME" \
  VLLM_BIN="$VLLM_BIN" \
  PYTHON_BIN="$PYTHON_BIN" \
  HOST="$HOST" \
  CLIENT_HOST="$CLIENT_HOST" \
  BASE_PORT="$BASE_PORT" \
  LOG_ROOT="$VLLM_LOG_ROOT" \
  PARALLEL_WORKERS="$WORKERS" \
  GPU_IDS="$GPU_IDS" \
  bash scripts/serve_minicpm_o_vllm.sh &
  SERVE_PID="$!"
else
  echo "[Serve] reusing existing MiniCPM-o vLLM endpoints: $MLLM_BASE_URLS_VALUE"
fi

echo "[Serve] waiting for endpoints"
for base_url in "${BASE_URLS[@]}"; do
  check_serve_process_alive
  if ! wait_for_endpoint "$base_url" "$READY_TIMEOUT_SEC"; then
    echo "[Error] endpoint did not become ready: $base_url" >&2
    print_vllm_log_tails "$VLLM_LOG_ROOT" 160
    exit 1
  fi
  check_serve_process_alive
done

TARGET_ARGS=()
for target in "${TARGETS[@]}"; do
  TARGET_ARGS+=(--target "$target")
done

timestamp="$(date +%Y%m%d_%H%M%S)"

for video_model in "${VIDEO_MODELS[@]}"; do
  run_name="${RUN_NAME_PREFIX}_${video_model}_${timestamp}"
  EVALUATE_ARGS=(
    --video-model-name "$video_model"
    "${TARGET_ARGS[@]}"
    --output-root "$OUTPUT_ROOT"
    --run-mllm
    --no-run-expert
    --mllm-workers "$WORKERS"
    --mllm-video-num-frames "$MLLM_VIDEO_NUM_FRAMES"
    --mllm-timeout-sec "$MLLM_TIMEOUT_SEC_VALUE"
    --mllm-max-tokens "$MLLM_MAX_TOKENS"
    --mllm-temperature "$MLLM_TEMPERATURE"
    --run-name "$run_name"
  )
  if [[ "$STRICT_MISSING_VIDEO" == "1" ]]; then
    EVALUATE_ARGS+=(--strict-missing-video)
  fi
  EVALUATE_ARGS+=("${EXTRA_EVALUATE_ARGS[@]}")

  echo
  echo "[Evaluate] video_model=$video_model targets=${TARGETS[*]} run_name=$run_name"
  MLLM_BASE_URLS="$MLLM_BASE_URLS_VALUE" \
  MLLM_MODEL="$SERVED_MODEL_NAME" \
  "$PYTHON_BIN" src/evaluate.py "${EVALUATE_ARGS[@]}"
done

echo
echo "[Finished] MiniCPM-o MLLM evaluation completed."
