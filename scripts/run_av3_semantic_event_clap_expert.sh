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
RUN_NAME="${RUN_NAME:-av3_event_semantic_clap_$(date -u +%Y%m%d_%H%M%S)}"
AV3_EVENT_CLAP_MODEL_DIR="${AV3_EVENT_CLAP_MODEL_DIR:-}"
AV3_EVENT_CLAP_DEVICE="${AV3_EVENT_CLAP_DEVICE:-cpu}"
AV3_EVENT_CLAP_SAMPLE_RATE="${AV3_EVENT_CLAP_SAMPLE_RATE:-48000}"
AV3_EVENT_CLAP_MAX_DURATION_SEC="${AV3_EVENT_CLAP_MAX_DURATION_SEC:-20.0}"

read -r -a VIDEO_MODEL_ARGS <<< "$VIDEO_MODELS"

for video_model in "${VIDEO_MODEL_ARGS[@]}"; do
  args=(
    src/evaluate.py
    --target AV3_Action_Sync
    --video-model-name "$video_model"
    --run-expert
    --no-run-mllm
    --run-name "$RUN_NAME"
    --no-run-av3-action-sync-proxy
    --av3-event-clap-device "$AV3_EVENT_CLAP_DEVICE"
    --av3-event-clap-sample-rate "$AV3_EVENT_CLAP_SAMPLE_RATE"
    --av3-event-clap-max-duration-sec "$AV3_EVENT_CLAP_MAX_DURATION_SEC"
  )
  if [[ -n "$AV3_EVENT_CLAP_MODEL_DIR" ]]; then
    args+=(--av3-event-clap-model-dir "$AV3_EVENT_CLAP_MODEL_DIR")
  fi
  if [[ -n "$IDS" ]]; then
    args+=(--ids "$IDS")
  fi
  echo "[av3_event_semantic_clap] model=${video_model} ids=${IDS:-ALL} run=${RUN_NAME}"
  "$PYTHON_BIN" "${args[@]}"
done
