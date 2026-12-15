#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PROMPT_ROOT_BASE="${PROMPT_ROOT_BASE:-paper/aaai2027/artifacts/human_gold_media_20260724/evaluator_prompt_roots/validation}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/evaluator_human_validation_specialized_qwen_remaining_20260724}"
VIDEO_ROOT="${VIDEO_ROOT:-data/videos}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23,magi,nava,ovi}"
GENERAL_METRICS="${GENERAL_METRICS:-AV1,AV2,V1,V2,VT1,VT2}"
QWEN_MODEL="${QWEN_MODEL:-qwen3-omni-30b-a3b-thinking}"
QWEN_BASE_URLS="${QWEN_BASE_URLS:-${MLLM_BASE_URLS:-}}"
MLLM_WORKERS="${MLLM_WORKERS:-8}"
MLLM_VIDEO_NUM_FRAMES="${MLLM_VIDEO_NUM_FRAMES:-128}"
MLLM_MAX_TOKENS="${MLLM_MAX_TOKENS:-4096}"
MLLM_TIMEOUT_SEC="${MLLM_TIMEOUT_SEC:-900}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_frozen_specialized_validation_20260724.sh [options]

Runs the missing two-stage Qwen routes on the frozen 240-row validation split.
The default run covers AV1/AV2/V1/V2/VT1/VT2 and AVT1/AVT2/AVT3/AVT4/AVT5.
A2/AV3/V3 are omitted because their validation routes were already run.

Options:
  --output-root PATH
  --run-stamp VALUE
  --video-models CSV
  --general-metrics CSV
  --dry-run

Environment:
  QWEN_BASE_URLS   Comma-separated healthy OpenAI-compatible endpoints.
  QWEN_MODEL       Default: qwen3-omni-30b-a3b-thinking.
  PROMPT_ROOT_BASE Frozen validation prompt roots, one directory per generator.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --run-stamp)
      RUN_STAMP="$2"
      shift 2
      ;;
    --video-models)
      VIDEO_MODELS="$2"
      shift 2
      ;;
    --general-metrics)
      GENERAL_METRICS="$2"
      shift 2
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

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable is unavailable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ -z "$QWEN_BASE_URLS" ]]; then
  echo "QWEN_BASE_URLS is required" >&2
  exit 2
fi
if [[ ! -d "$PROMPT_ROOT_BASE" ]]; then
  echo "Frozen validation prompt root is unavailable: $PROMPT_ROOT_BASE" >&2
  exit 1
fi

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

run_general_specialized() {
  local model="$1"
  local prompt_root="$PROMPT_ROOT_BASE/$model"
  run_cmd \
    "$PYTHON_BIN" -m eval_tools.qwen_specialized_metric_judge \
    --metrics "$GENERAL_METRICS" \
    --prompt-root "$prompt_root" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --tmp-audio-dir "$OUTPUT_ROOT/$RUN_STAMP/tmp_audio/$model/general" \
    --video-models "$model" \
    --base-urls "$QWEN_BASE_URLS" \
    --model "$QWEN_MODEL" \
    --workers "$MLLM_WORKERS" \
    --num-frames "$MLLM_VIDEO_NUM_FRAMES" \
    --timeout-sec "$MLLM_TIMEOUT_SEC" \
    --max-tokens "$MLLM_MAX_TOKENS" \
    --disable-thinking \
    --output-dir "$OUTPUT_ROOT/$RUN_STAMP/$model/general_specialized"
}

run_avt_task() {
  local model="$1"
  local task="$2"
  local metric="$3"
  local prompt_json="$PROMPT_ROOT_BASE/$model/AVT/${metric}.json"
  run_cmd \
    "$PYTHON_BIN" -m eval_tools.qwen_avt_two_stage_judge \
    --task "$task" \
    --prompt-json "$prompt_json" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --tmp-audio-dir "$OUTPUT_ROOT/$RUN_STAMP/tmp_audio/$model/$task" \
    --video-models "$model" \
    --base-urls "$QWEN_BASE_URLS" \
    --model "$QWEN_MODEL" \
    --workers "$MLLM_WORKERS" \
    --num-frames "$MLLM_VIDEO_NUM_FRAMES" \
    --timeout-sec "$MLLM_TIMEOUT_SEC" \
    --max-tokens "$MLLM_MAX_TOKENS" \
    --disable-thinking \
    --retry-unparsed \
    --retry-max-tokens 1024 \
    --output-dir "$OUTPUT_ROOT/$RUN_STAMP/$model/$task"
}

run_dense_task() {
  local model="$1"
  local prompt_json="$PROMPT_ROOT_BASE/$model/AVT/AVT4_Dense_Prompt_Compliance.json"
  run_cmd \
    "$PYTHON_BIN" -m eval_tools.qwen_dense_prompt_judge \
    --prompt-json "$prompt_json" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --tmp-audio-dir "$OUTPUT_ROOT/$RUN_STAMP/tmp_audio/$model/dense_prompt" \
    --video-models "$model" \
    --base-urls "$QWEN_BASE_URLS" \
    --model "$QWEN_MODEL" \
    --workers "$MLLM_WORKERS" \
    --num-frames "$MLLM_VIDEO_NUM_FRAMES" \
    --timeout-sec "$MLLM_TIMEOUT_SEC" \
    --max-tokens "$MLLM_MAX_TOKENS" \
    --disable-thinking \
    --retry-unparsed \
    --retry-max-tokens 1024 \
    --output-dir "$OUTPUT_ROOT/$RUN_STAMP/$model/dense_prompt"
}

IFS=',' read -r -a MODEL_ARRAY <<< "$VIDEO_MODELS"
for model in "${MODEL_ARRAY[@]}"; do
  case "$model" in
    ltx23|magi|nava|ovi)
      ;;
    *)
      echo "Unsupported video model: $model" >&2
      exit 2
      ;;
  esac
  if [[ ! -d "$PROMPT_ROOT_BASE/$model" ]]; then
    echo "Missing prompt root for $model: $PROMPT_ROOT_BASE/$model" >&2
    exit 1
  fi

  echo "[Specialized Validation] model=$model general=$GENERAL_METRICS"
  run_general_specialized "$model"
  run_avt_task "$model" visible_text AVT1_In_Video_Text_Consistency
  run_avt_task "$model" format_fidelity AVT2_Format_Fidelity
  run_avt_task "$model" rare_scene AVT3_Fictional_Rare_Scene_Coherence
  run_dense_task "$model"
  run_avt_task "$model" ui_layout AVT5_UI_Screen_Layout_Reconstruction
done

printf 'completed_at_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  >"$OUTPUT_ROOT/$RUN_STAMP/COMPLETED"
echo "[Specialized Validation] completed output_root=$OUTPUT_ROOT/$RUN_STAMP"
