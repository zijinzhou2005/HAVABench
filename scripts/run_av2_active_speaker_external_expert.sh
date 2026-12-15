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
RUN_NAME="${RUN_NAME:-av2_active_speaker_external_$(date -u +%Y%m%d_%H%M%S)}"
RUN_EXTERNAL="${RUN_EXTERNAL:-${RUN_AV2_ACTIVE_SPEAKER_EXTERNAL:-1}}"
EXTERNAL_COMMAND="${AV2_ACTIVE_SPEAKER_EXTERNAL_COMMAND:-}"
EXTERNAL_MODEL_DIR="${AV2_ACTIVE_SPEAKER_EXTERNAL_MODEL_DIR:-models/expert_model/av2_active_speaker}"
EXTERNAL_SCORE_FIELD="${AV2_ACTIVE_SPEAKER_EXTERNAL_SCORE_FIELD:-}"
EXTERNAL_TIMEOUT_SEC="${AV2_ACTIVE_SPEAKER_EXTERNAL_TIMEOUT_SEC:-300}"
EXTERNAL_CWD="${AV2_ACTIVE_SPEAKER_EXTERNAL_CWD:-}"
EXTERNAL_REQUIRE_MODEL_DIR="${AV2_ACTIVE_SPEAKER_EXTERNAL_REQUIRE_MODEL_DIR:-1}"

read -r -a VIDEO_MODEL_ARGS <<< "$VIDEO_MODELS"

for video_model in "${VIDEO_MODEL_ARGS[@]}"; do
  args=(
    src/evaluate.py
    --target AV2_Speaker_Attribution_Turn_Taking
    --video-model-name "$video_model"
    --run-expert
    --no-run-mllm
    --run-name "$RUN_NAME"
    --no-run-av2-active-speaker-proxy
    --no-run-av2-diarization
    --no-run-whisper-asr
    --no-run-av2-voice-binding-external
    --av2-active-speaker-external-model-dir "$EXTERNAL_MODEL_DIR"
    --av2-active-speaker-external-timeout-sec "$EXTERNAL_TIMEOUT_SEC"
  )
  if [[ -n "$IDS" ]]; then
    args+=(--ids "$IDS")
  fi
  if [[ "$RUN_EXTERNAL" == "0" || "$RUN_EXTERNAL" == "false" || "$RUN_EXTERNAL" == "False" ]]; then
    args+=(--no-run-av2-active-speaker-external)
  fi
  if [[ "$EXTERNAL_REQUIRE_MODEL_DIR" == "0" || "$EXTERNAL_REQUIRE_MODEL_DIR" == "false" || "$EXTERNAL_REQUIRE_MODEL_DIR" == "False" ]]; then
    args+=(--no-av2-active-speaker-external-require-model-dir)
  fi
  if [[ -n "$EXTERNAL_COMMAND" ]]; then
    args+=(--av2-active-speaker-external-command "$EXTERNAL_COMMAND")
  fi
  if [[ -n "$EXTERNAL_SCORE_FIELD" ]]; then
    args+=(--av2-active-speaker-external-score-field "$EXTERNAL_SCORE_FIELD")
  fi
  if [[ -n "$EXTERNAL_CWD" ]]; then
    args+=(--av2-active-speaker-external-cwd "$EXTERNAL_CWD")
  fi
  echo "[av2_active_speaker_external] model=${video_model} ids=${IDS:-ALL} run=${RUN_NAME} external=${RUN_EXTERNAL} model_dir=${EXTERNAL_MODEL_DIR}"
  "$PYTHON_BIN" "${args[@]}"
done
