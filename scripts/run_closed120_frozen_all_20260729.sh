#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

INPUT_SET_ROOT="${INPUT_SET_ROOT:-outputs/closed_api_evaluation_20260729/model_specific120_inputs}"
OUTPUT_SET_ROOT="${OUTPUT_SET_ROOT:-outputs/frozen_subset_routes_20260729}"
RUN_PREFIX="${RUN_PREFIX:-20260729}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

models=(
  "wan27|Wan 2.7"
  "seedance20_standard|Seedance 2.0"
  "veo31_fast|Veo 3.1 Fast"
)

mkdir -p "$OUTPUT_SET_ROOT"
for entry in "${models[@]}"; do
  IFS='|' read -r model label <<<"$entry"
  input_root="$INPUT_SET_ROOT/$model"
  run_root="$OUTPUT_SET_ROOT/${RUN_PREFIX}_${model}_frozen120"
  if [[ -f "$run_root/COMPLETED" ]]; then
    echo "[skip] $model already complete"
    continue
  fi

  mkdir -p "$run_root/logs"
  echo "[start] $model"
  MODEL="$model" \
  MODEL_LABEL="$label" \
  PROMPT_ROOT="$input_root/prompt_root" \
  VIDEO_ROOT="$input_root/video_root" \
  IMAGE_ROOT="data/image" \
  SKIP_GENERATION_WAIT=1 \
  STOP_MOVA_SERVER=0 \
  GENERATION_VIDEO_DIR="$input_root/video_root/$model" \
  GENERATION_EXPECTED_COUNT=120 \
  RUN_LEGACY_EVIDENCE=1 \
  RUN_STAMP="${RUN_PREFIX}_${model}_frozen120" \
  RUN_ROOT="$run_root" \
  LEGACY_ROOT="$run_root/legacy" \
  bash scripts/run_mova_frozen_subset_after_selected280_20260729.sh \
    >"$run_root/logs/driver.log" 2>&1
  echo "[complete] $model"
done

touch "$OUTPUT_SET_ROOT/${RUN_PREFIX}_closed120_all_COMPLETED"
echo "[done] closed-model frozen evaluation"
