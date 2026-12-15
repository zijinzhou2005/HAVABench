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
RUN_NAME="${RUN_NAME:-av2_dialogue_asr_$(date -u +%Y%m%d_%H%M%S)}"
WHISPER_BIN="${WHISPER_BIN:-whisper}"
WHISPER_MODEL="${WHISPER_MODEL:-tiny}"
WHISPER_MODEL_DIR="${WHISPER_MODEL_DIR:-models/expert_model/whisper}"
WHISPER_DEVICE="${WHISPER_DEVICE:-cpu}"

read -r -a VIDEO_MODEL_ARGS <<< "$VIDEO_MODELS"

for video_model in "${VIDEO_MODEL_ARGS[@]}"; do
  args=(
    src/evaluate.py
    --target AV2_Speaker_Attribution_Turn_Taking
    --video-model-name "$video_model"
    --run-expert
    --no-run-mllm
    --run-name "$RUN_NAME"
    --whisper-bin "$WHISPER_BIN"
    --whisper-model "$WHISPER_MODEL"
    --whisper-model-dir "$WHISPER_MODEL_DIR"
    --whisper-device "$WHISPER_DEVICE"
    --no-run-av2-active-speaker-proxy
    --no-run-av2-diarization
    --no-run-av2-active-speaker-external
    --no-run-av2-voice-binding-external
  )
  if [[ -n "$IDS" ]]; then
    args+=(--ids "$IDS")
  fi
  echo "[av2_dialogue_asr] model=${video_model} ids=${IDS:-ALL} run=${RUN_NAME} whisper=${WHISPER_MODEL}/${WHISPER_DEVICE}"
  "$PYTHON_BIN" "${args[@]}"
done
