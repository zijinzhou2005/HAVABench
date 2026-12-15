#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CANARY_ROOT="${CANARY_ROOT:-paper/aaai2027/artifacts/evaluator_canary_20260724}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/evaluator_canary_specialized_20260724}"
VIDEO_ROOT="${VIDEO_ROOT:-data/videos}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
QWEN_MODEL="${QWEN_MODEL:-qwen3-omni-30b-a3b-thinking}"
QWEN_BASE_URLS="${QWEN_BASE_URLS:-${MLLM_BASE_URLS:-}}"
MLLM_WORKERS="${MLLM_WORKERS:-8}"
MLLM_VIDEO_NUM_FRAMES="${MLLM_VIDEO_NUM_FRAMES:-128}"
MLLM_MAX_TOKENS="${MLLM_MAX_TOKENS:-4096}"
MLLM_TIMEOUT_SEC="${MLLM_TIMEOUT_SEC:-900}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_frozen_specialized_canary_20260724.sh [options]

Runs frozen validation-only two-stage Qwen candidates for:
  A2, AV1, V1, V2, AV3, VT1, VT2, AVT1, AVT2, AVT3, AVT4, AVT5.

V3 and AT3 are excluded because their selected media is stale. Metrics without a
predeclared two-stage route remain in the direct 36-row canary only.

Options:
  --output-root PATH
  --run-stamp VALUE
  --dry-run

Environment:
  QWEN_BASE_URLS   Comma-separated healthy OpenAI-compatible endpoints.
  QWEN_MODEL       Default: qwen3-omni-30b-a3b-thinking.
  PYTHON_BIN       HAVABench Python executable.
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

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable is unavailable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ -z "$QWEN_BASE_URLS" ]]; then
  echo "QWEN_BASE_URLS is required" >&2
  exit 2
fi
if [[ ! -f "$CANARY_ROOT/summary.json" ]]; then
  echo "Canary package is missing: $CANARY_ROOT/summary.json" >&2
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
  local prompt_root="$CANARY_ROOT/prompt_roots/$model"
  run_cmd \
    "$PYTHON_BIN" -m eval_tools.qwen_specialized_metric_judge \
    --metrics A2,AV1,V1,VT1,VT2,V2,AV3 \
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
  local prompt_json="$CANARY_ROOT/prompt_roots/$model/AVT/${metric}.json"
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
  local prompt_json="$CANARY_ROOT/prompt_roots/$model/AVT/AVT4_Dense_Prompt_Compliance.json"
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

for model in ltx23 ovi; do
  echo "[Specialized Canary] model=$model"
  run_general_specialized "$model"
  run_avt_task "$model" visible_text AVT1_In_Video_Text_Consistency
  run_avt_task "$model" format_fidelity AVT2_Format_Fidelity
  run_avt_task "$model" rare_scene AVT3_Fictional_Rare_Scene_Coherence
  run_dense_task "$model"
  run_avt_task "$model" ui_layout AVT5_UI_Screen_Layout_Reconstruction
done

echo "[Specialized Canary] completed output_root=$OUTPUT_ROOT/$RUN_STAMP"
