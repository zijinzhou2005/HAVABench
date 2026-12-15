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
READY_PROMPT_ROOT="${READY_PROMPT_ROOT:-paper/aaai2027/artifacts/media_execution_plan_20260724/ready_prompt_root}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23,magi,nava,ovi}"
BASE_PORT="${BASE_PORT:-8921}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-outputs/final_open_eval_current_media_20260725/$RUN_STAMP}"
CANARY_ONLY="${CANARY_ONLY:-0}"
SERVER_PID=""

BASE_URLS=""
for index in $(seq 0 $((PARALLEL_WORKERS - 1))); do
  if [[ -n "$BASE_URLS" ]]; then
    BASE_URLS+=","
  fi
  BASE_URLS+="http://127.0.0.1:$((BASE_PORT + index))"
done

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export QWEN_BASE_URLS="$BASE_URLS"
export QWEN_MODEL

stop_server() {
  if [[ -z "$SERVER_PID" ]] || ! kill -0 "$SERVER_PID" 2>/dev/null; then
    return
  fi
  kill -TERM "$SERVER_PID" 2>/dev/null || true
  for _ in $(seq 1 45); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      return
    fi
    sleep 2
  done
  kill -KILL "$SERVER_PID" 2>/dev/null || true
}
trap stop_server EXIT INT TERM

preflight() {
  [[ -x "$PYTHON_BIN" ]] || { echo "Missing Python: $PYTHON_BIN" >&2; exit 1; }
  [[ -x "$VLLM_BIN" ]] || { echo "Missing vLLM: $VLLM_BIN" >&2; exit 1; }
  [[ -f "$QWEN_LOCAL_SNAPSHOT/config.json" ]] || {
    echo "Missing Qwen checkpoint: $QWEN_LOCAL_SNAPSHOT" >&2
    exit 1
  }
  [[ -d "$READY_PROMPT_ROOT" ]] || {
    echo "Missing ready prompt root: $READY_PROMPT_ROOT" >&2
    exit 1
  }
  local gpu_count
  gpu_count="$(nvidia-smi -L | wc -l)"
  [[ "$gpu_count" == "8" ]] || {
    echo "Expected 8 visible GPUs, found $gpu_count" >&2
    exit 1
  }
}

start_server() {
  mkdir -p "$RUN_ROOT/vllm_logs"
  QWEN_MODEL_VARIANT=thinking \
  VLLM_BIN="$VLLM_BIN" \
  MODEL="$QWEN_LOCAL_SNAPSHOT" \
  SERVED_MODEL_NAME="$QWEN_MODEL" \
  PARALLEL_WORKERS="$PARALLEL_WORKERS" \
  GPU_IDS="$GPU_IDS" \
  BASE_PORT="$BASE_PORT" \
  LOG_ROOT="$RUN_ROOT/vllm_logs/workers" \
  PREWARM_PROCESSOR=0 \
  bash scripts/serve_qwen3_omni_vllm.sh \
    >"$RUN_ROOT/vllm_logs/launcher.log" 2>&1 &
  SERVER_PID="$!"
  printf '%s\n' "$SERVER_PID" >"$RUN_ROOT/vllm_logs/launcher.pid"

  local deadline=$((SECONDS + 1800))
  while (( SECONDS < deadline )); do
    local healthy=0
    local urls=()
    local url
    IFS=',' read -r -a urls <<< "$BASE_URLS"
    for url in "${urls[@]}"; do
      if curl --noproxy '*' --fail --silent --max-time 5 "${url}/v1/models" >/dev/null; then
        healthy=$((healthy + 1))
      fi
    done
    echo "[vLLM] healthy=$healthy/${#urls[@]}"
    if (( healthy == ${#urls[@]} )); then
      return
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "vLLM launcher exited before becoming healthy" >&2
      tail -200 "$RUN_ROOT/vllm_logs/launcher.log" >&2 || true
      exit 1
    fi
    sleep 10
  done
  echo "Timed out waiting for vLLM endpoints" >&2
  exit 1
}

run_canary() {
  bash scripts/run_qwenomni_stable_eval.sh \
    --video-model-names ltx23 \
    --target A1_Speech_Naturalness \
    --limit 1 \
    --run-name-prefix final_open_eval_canary \
    --output-root "$RUN_ROOT/canary" \
    --mllm-workers 1 \
    --mllm-video-num-frames 32 \
    --mllm-max-tokens 1024 \
    --mllm-timeout-sec 900 \
    --runtime-plan single \
    --strict-missing-video
}

run_broad_routes() {
  bash scripts/run_qwenomni_stable_eval.sh \
    --video-model-names "$VIDEO_MODELS" \
    --target A1_Speech_Naturalness \
    --target AT2_Language_Intelligibility \
    --target VT3_Prompt_Following \
    --target VT4_Camera_Control \
    --run-name-prefix final_open_eval_broad \
    --output-root "$RUN_ROOT" \
    --mllm-workers 8 \
    --mllm-video-num-frames 128 \
    --mllm-max-tokens 4096 \
    --mllm-timeout-sec 900 \
    --runtime-plan single \
    --strict-missing-video
}

run_specialized_routes() {
  bash scripts/run_qwen_specialized_metric_judge.sh \
    --metrics A2,AV1,AV2,AV3,V1,V2,V3,VT1,VT2 \
    --prompt-root "$READY_PROMPT_ROOT" \
    --video-models "$VIDEO_MODELS" \
    --base-urls "$BASE_URLS" \
    --model "$QWEN_MODEL" \
    --workers 8 \
    --num-frames 64 \
    --max-tokens 4096 \
    --timeout-sec 900 \
    --disable-thinking \
    --output-dir "$RUN_ROOT/qwen_specialized_candidates"

  bash scripts/run_qwen_visible_text_judge.sh \
    --video-models "$VIDEO_MODELS" --base-urls "$BASE_URLS" --model "$QWEN_MODEL" \
    --workers 8 --num-frames 64 --max-tokens 4096 --timeout-sec 900 --retry-unparsed \
    --output-dir "$RUN_ROOT/qwen_visible_text_probe"
  bash scripts/run_qwen_format_fidelity_judge.sh \
    --video-models "$VIDEO_MODELS" --base-urls "$BASE_URLS" --model "$QWEN_MODEL" \
    --workers 8 --num-frames 64 --max-tokens 4096 --timeout-sec 900 --retry-unparsed \
    --output-dir "$RUN_ROOT/qwen_format_probe"
  bash scripts/run_qwen_rare_scene_judge.sh \
    --video-models "$VIDEO_MODELS" --base-urls "$BASE_URLS" --model "$QWEN_MODEL" \
    --workers 8 --num-frames 64 --max-tokens 4096 --timeout-sec 900 --retry-unparsed \
    --output-dir "$RUN_ROOT/qwen_rare_scene_probe"
  bash scripts/run_qwen_dense_prompt_judge.sh \
    --video-models "$VIDEO_MODELS" --base-urls "$BASE_URLS" --model "$QWEN_MODEL" \
    --workers 8 --num-frames 64 --max-tokens 4096 --timeout-sec 900 --retry-unparsed \
    --output-dir "$RUN_ROOT/qwen_dense_probe"
  bash scripts/run_qwen_ui_layout_judge.sh \
    --video-models "$VIDEO_MODELS" --base-urls "$BASE_URLS" --model "$QWEN_MODEL" \
    --workers 8 --num-frames 64 --max-tokens 4096 --timeout-sec 900 --retry-unparsed \
    --output-dir "$RUN_ROOT/qwen_ui_probe"
}

run_experts() {
  RUN_STAMP="$RUN_STAMP" \
  PIPELINE_ROOT="$RUN_ROOT/expert_pipeline" \
  bash scripts/run_frozen_ready_full_pipeline_20260724.sh \
    --video-models "$VIDEO_MODELS" \
    --run-stamp "$RUN_STAMP" \
    --pipeline-root "$RUN_ROOT/expert_pipeline" \
    --skip-qwen \
    --skip-analysis
}

preflight
mkdir -p "$RUN_ROOT"
{
  echo "run_stamp=$RUN_STAMP"
  echo "run_root=$RUN_ROOT"
  echo "video_models=$VIDEO_MODELS"
  echo "ready_prompt_root=$READY_PROMPT_ROOT"
  echo "qwen_model=$QWEN_MODEL"
  echo "base_urls=$BASE_URLS"
  echo "at3_status=deferred_until_stale_media_regenerated"
} >"$RUN_ROOT/run_config.txt"

start_server
run_canary
if [[ "$CANARY_ONLY" == "1" ]]; then
  echo "[Done] canary only: $RUN_ROOT"
  exit 0
fi

run_broad_routes
run_specialized_routes
stop_server
SERVER_PID=""
run_experts
bash scripts/summarize_qwenomni_reportable_suite.sh \
  --suite-root "$RUN_ROOT" \
  --include-candidates \
  --include-extended-candidates

touch "$RUN_ROOT/COMPLETED"
echo "[Done] current-media open-model evaluation: $RUN_ROOT"
