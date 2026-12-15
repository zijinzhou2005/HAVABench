#!/usr/bin/env bash
set -euo pipefail

ROOT="${HAVABENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${ROOT}/.venv-qwen35-20260728/bin/python"
OUTPUT_ROOT="${ROOT}/outputs/evaluator_controls_20260728/av3_qwen35_visual_events"
IDS=(AV3_015 AV3_019 AV3_029 AV3_040)

cd "${ROOT}"
mkdir -p "${OUTPUT_ROOT}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

pids=()
for gpu in 0 1 2 3; do
  sample_id="${IDS[$gpu]}"
  CUDA_VISIBLE_DEVICES="${gpu}" \
    "${PYTHON}" agents/code/run_qwen35_av3_visual_events_20260728.py \
      --device cuda:0 \
      --sample-ids "${sample_id}" \
      --output-dir "${OUTPUT_ROOT}/${sample_id}" \
      >"${OUTPUT_ROOT}/${sample_id}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done

for sample_id in "${IDS[@]}"; do
  echo "===== ${sample_id} ====="
  tail -n 8 "${OUTPUT_ROOT}/${sample_id}.log"
done
echo "AV3_QWEN35_VISUAL_DONE status=${status}"
exit "${status}"
