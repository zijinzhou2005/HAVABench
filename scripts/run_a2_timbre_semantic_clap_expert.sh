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
RUN_NAME="${RUN_NAME:-a2_timbre_semantic_clap_$(date -u +%Y%m%d_%H%M%S)}"
A2_CLAP_MODEL_DIR="${A2_CLAP_MODEL_DIR:-models/expert_model/a2_clap}"
A2_CLAP_DEVICE="${A2_CLAP_DEVICE:-cpu}"
A2_CLAP_SAMPLE_RATE="${A2_CLAP_SAMPLE_RATE:-48000}"
A2_CLAP_MAX_DURATION_SEC="${A2_CLAP_MAX_DURATION_SEC:-20}"
A2_TIMBRE_SAMPLE_RATE="${A2_TIMBRE_SAMPLE_RATE:-16000}"
A2_TIMBRE_MAX_DURATION_SEC="${A2_TIMBRE_MAX_DURATION_SEC:-20}"
A2_TIMBRE_HOP_LENGTH="${A2_TIMBRE_HOP_LENGTH:-256}"

read -r -a VIDEO_MODEL_ARGS <<< "$VIDEO_MODELS"

for video_model in "${VIDEO_MODEL_ARGS[@]}"; do
  args=(
    src/evaluate.py
    --target A2_Timbre_Correctness
    --video-model-name "$video_model"
    --run-expert
    --no-run-mllm
    --run-name "$RUN_NAME"
    --a2-timbre-sample-rate "$A2_TIMBRE_SAMPLE_RATE"
    --a2-timbre-max-duration-sec "$A2_TIMBRE_MAX_DURATION_SEC"
    --a2-timbre-hop-length "$A2_TIMBRE_HOP_LENGTH"
    --a2-clap-model-dir "$A2_CLAP_MODEL_DIR"
    --a2-clap-device "$A2_CLAP_DEVICE"
    --a2-clap-sample-rate "$A2_CLAP_SAMPLE_RATE"
    --a2-clap-max-duration-sec "$A2_CLAP_MAX_DURATION_SEC"
  )
  if [[ -n "$IDS" ]]; then
    args+=(--ids "$IDS")
  fi
  echo "[a2_timbre_semantic_clap] model=${video_model} ids=${IDS:-ALL} run=${RUN_NAME} clap_model=${A2_CLAP_MODEL_DIR}"
  "$PYTHON_BIN" "${args[@]}"
done
