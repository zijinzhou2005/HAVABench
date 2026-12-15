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
RUN_NAME="${RUN_NAME:-av3_action_sync_proxy_$(date -u +%Y%m%d_%H%M%S)}"
AV3_ACTION_SAMPLE_FRAMES="${AV3_ACTION_SAMPLE_FRAMES:-64}"
AV3_ACTION_RESIZE_WIDTH="${AV3_ACTION_RESIZE_WIDTH:-320}"
AV3_ACTION_AUDIO_WINDOW_SEC="${AV3_ACTION_AUDIO_WINDOW_SEC:-0.10}"
AV3_ACTION_MAX_LAG_SEC="${AV3_ACTION_MAX_LAG_SEC:-0.65}"

read -r -a VIDEO_MODEL_ARGS <<< "$VIDEO_MODELS"

for video_model in "${VIDEO_MODEL_ARGS[@]}"; do
  args=(
    src/evaluate.py
    --target AV3_Action_Sync
    --video-model-name "$video_model"
    --run-expert
    --no-run-mllm
    --run-name "$RUN_NAME"
    --av3-action-sample-frames "$AV3_ACTION_SAMPLE_FRAMES"
    --av3-action-resize-width "$AV3_ACTION_RESIZE_WIDTH"
    --av3-action-audio-window-sec "$AV3_ACTION_AUDIO_WINDOW_SEC"
    --av3-action-max-lag-sec "$AV3_ACTION_MAX_LAG_SEC"
    --no-run-av3-event-clap
  )
  if [[ -n "$IDS" ]]; then
    args+=(--ids "$IDS")
  fi
  echo "[av3_action_sync_proxy] model=${video_model} ids=${IDS:-ALL} run=${RUN_NAME}"
  "$PYTHON_BIN" "${args[@]}"
done
