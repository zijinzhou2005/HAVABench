#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
QWEN_LOCAL_SNAPSHOT="${QWEN_LOCAL_SNAPSHOT:-$ROOT/models/MLLM/modelscope/Qwen3-Omni-30B-A3B-Thinking}"
QWEN_MODEL="${QWEN_MODEL:-qwen3-omni-30b-a3b-thinking}"
BASE_PORT="${BASE_PORT:-8921}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
READY_TIMEOUT_SEC="${READY_TIMEOUT_SEC:-1800}"
READY_POLL_SEC="${READY_POLL_SEC:-10}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
PIPELINE_ROOT="${PIPELINE_ROOT:-}"
CANARY_ROOT="${CANARY_ROOT:-paper/aaai2027/artifacts/evaluator_canary_20260724}"
EXPECTED_MANIFEST="${EXPECTED_MANIFEST:-}"
DRY_RUN=0
RUN_DIRECT=1
RUN_SPECIALIZED=1
RUN_EXPERT=1
RUN_ANALYSIS=1
SERVER_PID=""

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_frozen_evaluator_canary_pipeline_20260724.sh [options]

Offline 8-GPU pipeline:
  1. verify eight visible GPUs and local Qwen3-Omni assets;
  2. start eight single-GPU vLLM endpoints and wait for all to become healthy;
  3. run all currently executable frozen direct-canary rows and the specialized alternatives;
  4. stop vLLM and run local expert evidence with auto-download disabled.

Options:
  --run-stamp VALUE
  --pipeline-root PATH
  --skip-direct
  --skip-specialized
  --skip-expert
  --skip-analysis
  --dry-run

Environment:
  CANARY_ROOT        Evaluator package containing per-generator prompt roots.
  EXPECTED_MANIFEST  Optional exact expected-row CSV used by the analyzer.

The script unsets proxy variables and forces Hugging Face/Transformers offline mode.
AT3 and V3 become executable only after the verified regeneration receipt has
promoted them into the generated canary prompt roots.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --run-stamp)
      RUN_STAMP="$2"
      shift 2
      ;;
    --pipeline-root)
      PIPELINE_ROOT="$2"
      shift 2
      ;;
    --skip-direct)
      RUN_DIRECT=0
      shift
      ;;
    --skip-specialized)
      RUN_SPECIALIZED=0
      shift
      ;;
    --skip-expert)
      RUN_EXPERT=0
      shift
      ;;
    --skip-analysis)
      RUN_ANALYSIS=0
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$PIPELINE_ROOT" ]]; then
  PIPELINE_ROOT="outputs/evaluator_canary_pipeline_20260724/$RUN_STAMP"
fi

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1
export QWEN_LOCAL_SNAPSHOT
export QWEN_MODEL
export PYTHON_BIN
export VLLM_BIN
export CANARY_ROOT

build_base_urls() {
  local urls=()
  local index
  for ((index = 0; index < PARALLEL_WORKERS; index++)); do
    urls+=("http://127.0.0.1:$((BASE_PORT + index))")
  done
  local IFS=,
  printf '%s' "${urls[*]}"
}

QWEN_BASE_URLS="$(build_base_urls)"
export QWEN_BASE_URLS

server_alive() {
  [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null
}

stop_server() {
  if [[ -z "$SERVER_PID" ]]; then
    return
  fi
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[Pipeline] stopping vLLM launcher pid=$SERVER_PID"
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    local waited=0
    while kill -0 "$SERVER_PID" 2>/dev/null && (( waited < 90 )); do
      sleep 2
      waited=$((waited + 2))
    done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[Pipeline] vLLM launcher did not stop after 90s; forcing launcher exit" >&2
      kill -KILL "$SERVER_PID" 2>/dev/null || true
    fi
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}

trap stop_server EXIT INT TERM

preflight() {
  if [[ "$PARALLEL_WORKERS" != "8" ]]; then
    echo "This frozen pipeline requires PARALLEL_WORKERS=8, got $PARALLEL_WORKERS" >&2
    exit 2
  fi
  if [[ "$GPU_IDS" != "0,1,2,3,4,5,6,7" ]]; then
    echo "This frozen pipeline requires GPU_IDS=0,1,2,3,4,5,6,7, got $GPU_IDS" >&2
    exit 2
  fi
  if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable is unavailable: $PYTHON_BIN" >&2
    exit 1
  fi
  if [[ ! -x "$VLLM_BIN" ]]; then
    echo "vLLM executable is unavailable: $VLLM_BIN" >&2
    exit 1
  fi
  if [[ ! -f "$QWEN_LOCAL_SNAPSHOT/config.json" ]]; then
    echo "Local Qwen snapshot is unavailable: $QWEN_LOCAL_SNAPSHOT/config.json" >&2
    exit 1
  fi
  if [[ ! -f "$CANARY_ROOT/summary.json" ]]; then
    echo "Frozen evaluator package is missing: $CANARY_ROOT/summary.json" >&2
    exit 1
  fi
  if [[ "$RUN_EXPERT" == "1" ]]; then
    OUTPUT_ROOT="$PIPELINE_ROOT/expert" \
    bash scripts/run_frozen_qwen_canary_20260724.sh \
      --mode expert --run-stamp "$RUN_STAMP" --dry-run >/dev/null
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    local gpu_count
    gpu_count="$(nvidia-smi -L | wc -l)"
    if [[ "$gpu_count" != "8" ]]; then
      echo "Expected exactly 8 visible GPUs, found $gpu_count" >&2
      exit 1
    fi
  fi
}

endpoint_healthy() {
  local base_url="$1"
  curl --noproxy '*' --fail --silent --show-error --max-time 5 \
    "${base_url%/}/v1/models" >/dev/null
}

wait_for_endpoints() {
  local deadline=$((SECONDS + READY_TIMEOUT_SEC))
  local urls=()
  local url
  IFS=',' read -r -a urls <<< "$QWEN_BASE_URLS"
  while (( SECONDS < deadline )); do
    if ! server_alive; then
      echo "vLLM launcher exited before endpoints became healthy" >&2
      return 1
    fi
    local healthy=0
    for url in "${urls[@]}"; do
      if endpoint_healthy "$url"; then
        healthy=$((healthy + 1))
      fi
    done
    echo "[Pipeline] healthy_endpoints=$healthy/${#urls[@]}"
    if (( healthy == ${#urls[@]} )); then
      return 0
    fi
    sleep "$READY_POLL_SEC"
  done
  echo "Timed out waiting ${READY_TIMEOUT_SEC}s for all Qwen endpoints" >&2
  return 1
}

start_server() {
  mkdir -p "$PIPELINE_ROOT/vllm_logs"
  echo "[Pipeline] starting eight Qwen3-Omni endpoints: $QWEN_BASE_URLS"
  QWEN_MODEL_VARIANT=thinking \
  MODEL="$QWEN_LOCAL_SNAPSHOT" \
  SERVED_MODEL_NAME="$QWEN_MODEL" \
  PARALLEL_WORKERS="$PARALLEL_WORKERS" \
  GPU_IDS="$GPU_IDS" \
  BASE_PORT="$BASE_PORT" \
  LOG_ROOT="$PIPELINE_ROOT/vllm_logs/workers" \
  PREWARM_PROCESSOR=0 \
  bash scripts/serve_qwen3_omni_vllm.sh \
    >"$PIPELINE_ROOT/vllm_logs/launcher.log" 2>&1 &
  SERVER_PID="$!"
  echo "$SERVER_PID" >"$PIPELINE_ROOT/vllm_logs/launcher.pid"
  wait_for_endpoints
}

run_analysis() {
  local cmd=(
    "$PYTHON_BIN" agents/code/analyze_frozen_evaluator_run_20260724.py
    --pipeline-root "$PIPELINE_ROOT"
    --mode canary
  )
  if [[ -n "$EXPECTED_MANIFEST" ]]; then
    cmd+=(--expected-manifest "$EXPECTED_MANIFEST")
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}"
  fi
}

run_pipeline() {
  preflight
  mkdir -p "$PIPELINE_ROOT"
  {
    echo "run_stamp=$RUN_STAMP"
    echo "pipeline_root=$PIPELINE_ROOT"
    echo "canary_root=$CANARY_ROOT"
    echo "expected_manifest=$EXPECTED_MANIFEST"
    echo "qwen_model=$QWEN_MODEL"
    echo "qwen_snapshot=$QWEN_LOCAL_SNAPSHOT"
    echo "qwen_base_urls=$QWEN_BASE_URLS"
    echo "run_direct=$RUN_DIRECT"
    echo "run_specialized=$RUN_SPECIALIZED"
    echo "run_expert=$RUN_EXPERT"
    echo "run_nisqa=${RUN_NISQA:-1}"
    echo "run_clap=${RUN_CLAP:-auto}"
    echo "run_ocr=${RUN_OCR:-auto}"
    echo "run_analysis=$RUN_ANALYSIS"
    echo "hf_offline=$HF_HUB_OFFLINE"
  } >"$PIPELINE_ROOT/pipeline_config.txt"

  if [[ "$DRY_RUN" == "1" ]]; then
    if [[ "$RUN_DIRECT" == "1" ]]; then
      OUTPUT_ROOT="$PIPELINE_ROOT/direct" \
      bash scripts/run_frozen_qwen_canary_20260724.sh \
        --mode qwen --run-stamp "$RUN_STAMP" --dry-run
    fi
    if [[ "$RUN_SPECIALIZED" == "1" ]]; then
      OUTPUT_ROOT="$PIPELINE_ROOT/specialized" \
      bash scripts/run_frozen_specialized_canary_20260724.sh \
        --run-stamp "$RUN_STAMP" --dry-run
    fi
    if [[ "$RUN_EXPERT" == "1" ]]; then
      OUTPUT_ROOT="$PIPELINE_ROOT/expert" \
      bash scripts/run_frozen_qwen_canary_20260724.sh \
        --mode expert --run-stamp "$RUN_STAMP" --dry-run
    fi
    if [[ "$RUN_ANALYSIS" == "1" ]]; then
      run_analysis
    fi
    return
  fi

  if [[ "$RUN_DIRECT" == "1" || "$RUN_SPECIALIZED" == "1" ]]; then
    start_server
  fi
  if [[ "$RUN_DIRECT" == "1" ]]; then
    OUTPUT_ROOT="$PIPELINE_ROOT/direct" \
    bash scripts/run_frozen_qwen_canary_20260724.sh \
      --mode qwen --run-stamp "$RUN_STAMP"
  fi
  if [[ "$RUN_SPECIALIZED" == "1" ]]; then
    OUTPUT_ROOT="$PIPELINE_ROOT/specialized" \
    bash scripts/run_frozen_specialized_canary_20260724.sh \
      --run-stamp "$RUN_STAMP"
  fi
  stop_server

  if [[ "$RUN_EXPERT" == "1" ]]; then
    OUTPUT_ROOT="$PIPELINE_ROOT/expert" \
    bash scripts/run_frozen_qwen_canary_20260724.sh \
      --mode expert --run-stamp "$RUN_STAMP"
  fi
  if [[ "$RUN_ANALYSIS" == "1" ]]; then
    run_analysis
  fi
  echo "completed_at_utc=$(date -u '+%Y-%m-%dT%H:%M:%SZ')" \
    >"$PIPELINE_ROOT/COMPLETED"
  echo "[Pipeline] completed: $PIPELINE_ROOT"
}

run_pipeline
