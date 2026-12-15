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

VIDEO_MODELS="${VIDEO_MODELS:-nava}"
IDS="${IDS:-}"
RUN_NAME="${RUN_NAME:-a1_speech_quality_$(date -u +%Y%m%d_%H%M%S)}"
RUN_NISQA="${RUN_NISQA:-0}"

read -r -a VIDEO_MODEL_ARGS <<< "$VIDEO_MODELS"

for video_model in "${VIDEO_MODEL_ARGS[@]}"; do
  args=(
    src/evaluate.py
    --target A1_Speech_Naturalness
    --video-model-name "$video_model"
    --run-expert
    --no-run-mllm
    --run-name "$RUN_NAME"
  )
  if [[ "$RUN_NISQA" == "1" || "$RUN_NISQA" == "true" ]]; then
    args+=(--run-nisqa)
  else
    args+=(--no-run-nisqa)
  fi
  if [[ -n "$IDS" ]]; then
    args+=(--ids "$IDS")
  fi
  echo "[a1_speech_quality] model=${video_model} ids=${IDS:-ALL} run=${RUN_NAME} nisqa=${RUN_NISQA}"
  "$PYTHON_BIN" "${args[@]}"
done
