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
RUN_NAME="${RUN_NAME:-av2_diarization_$(date -u +%Y%m%d_%H%M%S)}"
AV2_DIARIZATION_PIPELINE_DIR="${AV2_DIARIZATION_PIPELINE_DIR:-models/expert_model/av2_diarization}"
AV2_DIARIZATION_DEVICE="${AV2_DIARIZATION_DEVICE:-cpu}"
AV2_DIARIZATION_MIN_SPEAKERS="${AV2_DIARIZATION_MIN_SPEAKERS:-1}"
AV2_DIARIZATION_MAX_SPEAKERS="${AV2_DIARIZATION_MAX_SPEAKERS:-4}"
AV2_ACTIVE_SAMPLE_FRAMES="${AV2_ACTIVE_SAMPLE_FRAMES:-48}"
AV2_ACTIVE_RESIZE_WIDTH="${AV2_ACTIVE_RESIZE_WIDTH:-320}"
AV2_ACTIVE_AUDIO_WINDOW_SEC="${AV2_ACTIVE_AUDIO_WINDOW_SEC:-0.12}"
AV2_ACTIVE_MAX_FACES="${AV2_ACTIVE_MAX_FACES:-4}"

read -r -a VIDEO_MODEL_ARGS <<< "$VIDEO_MODELS"

for video_model in "${VIDEO_MODEL_ARGS[@]}"; do
  args=(
    src/evaluate.py
    --target AV2_Speaker_Attribution_Turn_Taking
    --video-model-name "$video_model"
    --run-expert
    --no-run-mllm
    --run-name "$RUN_NAME"
    --av2-active-sample-frames "$AV2_ACTIVE_SAMPLE_FRAMES"
    --av2-active-resize-width "$AV2_ACTIVE_RESIZE_WIDTH"
    --av2-active-audio-window-sec "$AV2_ACTIVE_AUDIO_WINDOW_SEC"
    --av2-active-max-faces "$AV2_ACTIVE_MAX_FACES"
    --av2-diarization-pipeline-dir "$AV2_DIARIZATION_PIPELINE_DIR"
    --av2-diarization-device "$AV2_DIARIZATION_DEVICE"
    --av2-diarization-min-speakers "$AV2_DIARIZATION_MIN_SPEAKERS"
    --av2-diarization-max-speakers "$AV2_DIARIZATION_MAX_SPEAKERS"
    --no-run-whisper-asr
    --no-run-av2-active-speaker-external
    --no-run-av2-voice-binding-external
  )
  if [[ -n "$IDS" ]]; then
    args+=(--ids "$IDS")
  fi
  echo "[av2_diarization] model=${video_model} ids=${IDS:-ALL} run=${RUN_NAME} pipeline=${AV2_DIARIZATION_PIPELINE_DIR}"
  "$PYTHON_BIN" "${args[@]}"
done
