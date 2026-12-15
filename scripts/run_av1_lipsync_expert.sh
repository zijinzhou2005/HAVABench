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
RUN_NAME="${RUN_NAME:-av1_lipsync_expert_$(date -u +%Y%m%d_%H%M%S)}"
RUN_EXTERNAL="${RUN_EXTERNAL:-${RUN_AV1_LIPSYNC_EXTERNAL:-1}}"
EXTERNAL_COMMAND="${AV1_LIPSYNC_EXTERNAL_COMMAND:-}"
EXTERNAL_MODEL_DIR="${AV1_LIPSYNC_EXTERNAL_MODEL_DIR:-models/expert_model/av1_lipsync}"
EXTERNAL_SCORE_FIELD="${AV1_LIPSYNC_EXTERNAL_SCORE_FIELD:-}"
EXTERNAL_TIMEOUT_SEC="${AV1_LIPSYNC_EXTERNAL_TIMEOUT_SEC:-300}"
EXTERNAL_CWD="${AV1_LIPSYNC_EXTERNAL_CWD:-}"
EXTERNAL_REQUIRE_MODEL_DIR="${AV1_LIPSYNC_EXTERNAL_REQUIRE_MODEL_DIR:-1}"

read -r -a VIDEO_MODEL_ARGS <<< "$VIDEO_MODELS"

for video_model in "${VIDEO_MODEL_ARGS[@]}"; do
  args=(
    src/evaluate.py
    --target AV1_Lip_Sync
    --video-model-name "$video_model"
    --run-expert
    --no-run-mllm
    --run-name "$RUN_NAME"
    --av1-lipsync-external-model-dir "$EXTERNAL_MODEL_DIR"
    --av1-lipsync-external-timeout-sec "$EXTERNAL_TIMEOUT_SEC"
  )
  if [[ -n "$IDS" ]]; then
    args+=(--ids "$IDS")
  fi
  if [[ "$RUN_EXTERNAL" == "0" || "$RUN_EXTERNAL" == "false" || "$RUN_EXTERNAL" == "False" ]]; then
    args+=(--no-run-av1-lipsync-external)
  fi
  if [[ "$EXTERNAL_REQUIRE_MODEL_DIR" == "0" || "$EXTERNAL_REQUIRE_MODEL_DIR" == "false" || "$EXTERNAL_REQUIRE_MODEL_DIR" == "False" ]]; then
    args+=(--no-av1-lipsync-external-require-model-dir)
  fi
  if [[ -n "$EXTERNAL_COMMAND" ]]; then
    args+=(--av1-lipsync-external-command "$EXTERNAL_COMMAND")
  fi
  if [[ -n "$EXTERNAL_SCORE_FIELD" ]]; then
    args+=(--av1-lipsync-external-score-field "$EXTERNAL_SCORE_FIELD")
  fi
  if [[ -n "$EXTERNAL_CWD" ]]; then
    args+=(--av1-lipsync-external-cwd "$EXTERNAL_CWD")
  fi
  echo "[av1_lipsync_expert] model=${video_model} ids=${IDS:-ALL} run=${RUN_NAME} external=${RUN_EXTERNAL} model_dir=${EXTERNAL_MODEL_DIR}"
  "$PYTHON_BIN" "${args[@]}"
done
