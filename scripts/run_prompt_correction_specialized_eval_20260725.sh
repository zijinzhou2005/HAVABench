#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PROMPT_ROOT="${PROMPT_ROOT:-paper/aaai2027/artifacts/prompt_freeze_20260724/data/prompts}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23,ovi,magi,nava}"
QWEN_MODEL="${QWEN_MODEL:-qwen3-omni-30b-a3b-thinking}"
QWEN_BASE_URLS="${QWEN_BASE_URLS:-http://127.0.0.1:8901/v1,http://127.0.0.1:8902/v1,http://127.0.0.1:8903/v1,http://127.0.0.1:8904/v1,http://127.0.0.1:8905/v1,http://127.0.0.1:8906/v1,http://127.0.0.1:8907/v1,http://127.0.0.1:8908/v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-paper/aaai2027/artifacts/prompt_correction_regeneration_20260725/evaluation/qwen_specialized_changed}"
RUN_STAMP="${RUN_STAMP:-20260725}"
WORKERS="${WORKERS:-8}"

IFS=',' read -r -a models <<<"$VIDEO_MODELS"
for model in "${models[@]}"; do
  echo "[Specialized] model=$model metric=AV3 id=59"
  "$PYTHON_BIN" -m eval_tools.qwen_specialized_metric_judge \
    --metrics AV3 \
    --prompt-root "$PROMPT_ROOT" \
    --video-root data/videos \
    --image-root data/image \
    --tmp-audio-dir "$OUTPUT_ROOT/$RUN_STAMP/tmp_audio/$model/av3" \
    --video-models "$model" \
    --ids 59 \
    --base-urls "$QWEN_BASE_URLS" \
    --model "$QWEN_MODEL" \
    --workers "$WORKERS" \
    --num-frames 128 \
    --timeout-sec 900 \
    --max-tokens 4096 \
    --disable-thinking \
    --output-dir "$OUTPUT_ROOT/$RUN_STAMP/$model/av3"

  echo "[Specialized] model=$model metric=AVT1 id=2"
  "$PYTHON_BIN" -m eval_tools.qwen_avt_two_stage_judge \
    --task visible_text \
    --prompt-json "$PROMPT_ROOT/AVT/AVT1_In_Video_Text_Consistency.json" \
    --video-root data/videos \
    --image-root data/image \
    --tmp-audio-dir "$OUTPUT_ROOT/$RUN_STAMP/tmp_audio/$model/avt1" \
    --video-models "$model" \
    --ids 2 \
    --base-urls "$QWEN_BASE_URLS" \
    --model "$QWEN_MODEL" \
    --workers "$WORKERS" \
    --num-frames 128 \
    --timeout-sec 900 \
    --max-tokens 4096 \
    --disable-thinking \
    --retry-unparsed \
    --retry-max-tokens 1024 \
    --output-dir "$OUTPUT_ROOT/$RUN_STAMP/$model/avt1"

  echo "[Specialized] model=$model metric=AVT2 id=55"
  "$PYTHON_BIN" -m eval_tools.qwen_avt_two_stage_judge \
    --task format_fidelity \
    --prompt-json "$PROMPT_ROOT/AVT/AVT2_Format_Fidelity.json" \
    --video-root data/videos \
    --image-root data/image \
    --tmp-audio-dir "$OUTPUT_ROOT/$RUN_STAMP/tmp_audio/$model/avt2" \
    --video-models "$model" \
    --ids 55 \
    --base-urls "$QWEN_BASE_URLS" \
    --model "$QWEN_MODEL" \
    --workers "$WORKERS" \
    --num-frames 128 \
    --timeout-sec 900 \
    --max-tokens 4096 \
    --disable-thinking \
    --retry-unparsed \
    --retry-max-tokens 1024 \
    --output-dir "$OUTPUT_ROOT/$RUN_STAMP/$model/avt2"
done

echo "[Specialized] completed output_root=$OUTPUT_ROOT/$RUN_STAMP"
