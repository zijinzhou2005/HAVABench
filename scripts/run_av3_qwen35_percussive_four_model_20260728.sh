#!/usr/bin/env bash
set -euo pipefail

ROOT="${HAVABENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${ROOT}/.venv-qwen35-20260728/bin/python"
MANIFEST="${ROOT}/outputs/evaluator_controls_20260728/av3_family_probe/percussive_four_model_manifest.csv"
OUTPUT_ROOT="${ROOT}/outputs/evaluator_controls_20260728/av3_family_probe/qwen35_percussive_four_model"
UNITS=(ltx23_AV3_001 magi_AV3_001 nava_AV3_001 ovi_AV3_001)

cd "${ROOT}"
mkdir -p "${OUTPUT_ROOT}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

pids=()
for gpu in 0 1 2 3; do
  unit_id="${UNITS[$gpu]}"
  CUDA_VISIBLE_DEVICES="${gpu}" \
    "${PYTHON}" agents/code/run_qwen35_av3_visual_events_20260728.py \
      --device cuda:0 \
      --manifest "${MANIFEST}" \
      --unit-ids "${unit_id}" \
      --output-dir "${OUTPUT_ROOT}/${unit_id}" \
      >"${OUTPUT_ROOT}/${unit_id}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done

for unit_id in "${UNITS[@]}"; do
  echo "===== ${unit_id} ====="
  tail -n 8 "${OUTPUT_ROOT}/${unit_id}.log"
done
echo "AV3_QWEN35_PERCUSSIVE_FOUR_MODEL_DONE status=${status}"
exit "${status}"
