#!/usr/bin/env bash
set -euo pipefail

ROOT="${HAVABENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${ROOT}/.venv-qwen35-20260728/bin/python"
MANIFEST="${ROOT}/outputs/evaluator_controls_20260728/av3_family_probe/discrete_four_model_manifest.csv"
OUTPUT_ROOT="${ROOT}/outputs/evaluator_controls_20260728/av3_family_probe/qwen35_discrete_four_model"
MODELS=(ltx23 magi nava ovi)

cd "${ROOT}"
mkdir -p "${OUTPUT_ROOT}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

pids=()
for gpu in 0 1 2 3 4 5 6 7; do
  model="${MODELS[$((gpu / 2))]}"
  if (( gpu % 2 == 0 )); then
    ids=(021 023 025)
  else
    ids=(022 024 026)
  fi
  units=()
  for suffix in "${ids[@]}"; do
    units+=("${model}_AV3_${suffix}")
  done
  shard="${model}_$((gpu % 2))"
  CUDA_VISIBLE_DEVICES="${gpu}" \
    "${PYTHON}" agents/code/run_qwen35_av3_visual_events_20260728.py \
      --device cuda:0 \
      --manifest "${MANIFEST}" \
      --unit-ids "${units[@]}" \
      --output-dir "${OUTPUT_ROOT}/${shard}" \
      >"${OUTPUT_ROOT}/${shard}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done

for model in "${MODELS[@]}"; do
  for split in 0 1; do
    shard="${model}_${split}"
    echo "===== ${shard} ====="
    tail -n 8 "${OUTPUT_ROOT}/${shard}.log"
  done
done
echo "AV3_QWEN35_DISCRETE_FOUR_MODEL_DONE status=${status}"
exit "${status}"
