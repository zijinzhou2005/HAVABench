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
RUN_NAME="${RUN_NAME:-avt5_ui_semantic_expert_$(date -u +%Y%m%d_%H%M%S)}"
RUN_EXTERNAL="${RUN_EXTERNAL:-${RUN_AVT5_UI_SEMANTIC_EXTERNAL:-1}}"
EXTERNAL_COMMAND="${AVT5_UI_SEMANTIC_EXTERNAL_COMMAND:-}"
EXTERNAL_MODEL_DIR="${AVT5_UI_SEMANTIC_EXTERNAL_MODEL_DIR:-models/expert_model/avt5_ui_semantic}"
EXTERNAL_SCORE_FIELD="${AVT5_UI_SEMANTIC_EXTERNAL_SCORE_FIELD:-}"
EXTERNAL_TIMEOUT_SEC="${AVT5_UI_SEMANTIC_EXTERNAL_TIMEOUT_SEC:-300}"
EXTERNAL_CWD="${AVT5_UI_SEMANTIC_EXTERNAL_CWD:-}"
EXTERNAL_REQUIRE_MODEL_DIR="${AVT5_UI_SEMANTIC_EXTERNAL_REQUIRE_MODEL_DIR:-1}"

read -r -a VIDEO_MODEL_ARGS <<< "$VIDEO_MODELS"

for video_model in "${VIDEO_MODEL_ARGS[@]}"; do
  args=(
    src/evaluate.py
    --target AVT5_UI_Screen_Layout_Reconstruction
    --video-model-name "$video_model"
    --run-expert
    --no-run-mllm
    --run-name "$RUN_NAME"
    --no-run-visible-text-ocr
    --no-run-avt5-ui-layout-proxy
    --avt5-ui-semantic-external-model-dir "$EXTERNAL_MODEL_DIR"
    --avt5-ui-semantic-external-timeout-sec "$EXTERNAL_TIMEOUT_SEC"
  )
  if [[ -n "$IDS" ]]; then
    args+=(--ids "$IDS")
  fi
  if [[ "$RUN_EXTERNAL" == "0" || "$RUN_EXTERNAL" == "false" || "$RUN_EXTERNAL" == "False" ]]; then
    args+=(--no-run-avt5-ui-semantic-external)
  fi
  if [[ "$EXTERNAL_REQUIRE_MODEL_DIR" == "0" || "$EXTERNAL_REQUIRE_MODEL_DIR" == "false" || "$EXTERNAL_REQUIRE_MODEL_DIR" == "False" ]]; then
    args+=(--no-avt5-ui-semantic-external-require-model-dir)
  fi
  if [[ -n "$EXTERNAL_COMMAND" ]]; then
    args+=(--avt5-ui-semantic-external-command "$EXTERNAL_COMMAND")
  fi
  if [[ -n "$EXTERNAL_SCORE_FIELD" ]]; then
    args+=(--avt5-ui-semantic-external-score-field "$EXTERNAL_SCORE_FIELD")
  fi
  if [[ -n "$EXTERNAL_CWD" ]]; then
    args+=(--avt5-ui-semantic-external-cwd "$EXTERNAL_CWD")
  fi
  echo "[avt5_ui_semantic_expert] model=${video_model} ids=${IDS:-ALL} run=${RUN_NAME} external=${RUN_EXTERNAL} model_dir=${EXTERNAL_MODEL_DIR}"
  "$PYTHON_BIN" "${args[@]}"
done
