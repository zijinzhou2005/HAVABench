#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# shellcheck source=runtime_dirs.sh
source "$ROOT/scripts/runtime_dirs.sh"

PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

TARGETS="${TARGETS:-AVT1_In_Video_Text_Consistency AVT5_UI_Screen_Layout_Reconstruction}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23 magi nava ovi}"
IDS="${IDS:-}"
RUN_NAME="${RUN_NAME:-visible_text_ocr_expert_$(date -u +%Y%m%d_%H%M%S)}"
OCR_ENGINE="${OCR_ENGINE:-${VISIBLE_TEXT_OCR_ENGINE:-auto}}"
OCR_BIN="${OCR_BIN:-${VISIBLE_TEXT_OCR_BIN:-}}"
OCR_LANGS="${OCR_LANGS:-${VISIBLE_TEXT_OCR_LANGS:-eng+chi_sim}}"
OCR_PSM="${OCR_PSM:-${VISIBLE_TEXT_OCR_PSM:-6}}"
OCR_SAMPLE_FRAMES="${OCR_SAMPLE_FRAMES:-${VISIBLE_TEXT_OCR_SAMPLE_FRAMES:-16}}"
OCR_RESIZE_WIDTH="${OCR_RESIZE_WIDTH:-${VISIBLE_TEXT_OCR_RESIZE_WIDTH:-960}}"
OCR_TIMEOUT_SEC="${OCR_TIMEOUT_SEC:-${VISIBLE_TEXT_OCR_TIMEOUT_SEC:-20}}"

read -r -a VIDEO_MODEL_ARGS <<< "$VIDEO_MODELS"
TARGETS_NORMALIZED="${TARGETS//,/ }"
read -r -a TARGET_ARGS <<< "$TARGETS_NORMALIZED"

for video_model in "${VIDEO_MODEL_ARGS[@]}"; do
  args=(
    src/evaluate.py
    --video-model-name "$video_model"
    --run-expert
    --no-run-mllm
    --run-name "$RUN_NAME"
    --visible-text-ocr-engine "$OCR_ENGINE"
    --visible-text-ocr-langs "$OCR_LANGS"
    --visible-text-ocr-psm "$OCR_PSM"
    --visible-text-ocr-sample-frames "$OCR_SAMPLE_FRAMES"
    --visible-text-ocr-resize-width "$OCR_RESIZE_WIDTH"
    --visible-text-ocr-timeout-sec "$OCR_TIMEOUT_SEC"
  )
  for target in "${TARGET_ARGS[@]}"; do
    args+=(--target "$target")
  done
  if [[ -n "$OCR_BIN" ]]; then
    args+=(--visible-text-ocr-bin "$OCR_BIN")
  fi
  if [[ -n "$IDS" ]]; then
    args+=(--ids "$IDS")
  fi
  echo "[visible_text_ocr] model=${video_model} targets=${TARGETS} ids=${IDS:-ALL} engine=${OCR_ENGINE} langs=${OCR_LANGS}"
  "$PYTHON_BIN" "${args[@]}"
done
