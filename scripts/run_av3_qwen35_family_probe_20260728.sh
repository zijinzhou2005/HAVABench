#!/usr/bin/env bash
set -euo pipefail

ROOT="${HAVABENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${ROOT}/.venv-qwen35-20260728/bin/python"
MANIFEST="${ROOT}/outputs/evaluator_controls_20260728/av3_family_probe/nava_six_family_manifest.csv"
OUTPUT_ROOT="${ROOT}/outputs/evaluator_controls_20260728/av3_family_probe/qwen35_visual"
IDS=(AV3_001 AV3_011 AV3_017 AV3_027 AV3_031 AV3_035)

cd "${ROOT}"
mkdir -p "${OUTPUT_ROOT}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

pids=()
for gpu in 0 1 2 3 4 5; do
  sample_id="${IDS[$gpu]}"
  CUDA_VISIBLE_DEVICES="${gpu}" \
    "${PYTHON}" agents/code/run_qwen35_av3_visual_events_20260728.py \
      --device cuda:0 \
      --manifest "${MANIFEST}" \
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
echo "AV3_QWEN35_FAMILY_PROBE_DONE status=${status}"
exit "${status}"
