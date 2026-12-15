#!/usr/bin/env bash
set -euo pipefail

ROOT="${HAVABENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONTROL_DIR="${1:-${ROOT}/outputs/evaluator_controls_20260728/av1_latentsync/AV1_017}"
GPU_ID="${GPU_ID:-0}"
RESULT_DIR="${CONTROL_DIR}/results"

mkdir -p "${RESULT_DIR}"

for video in "${CONTROL_DIR}"/*.mp4; do
  stem="$(basename "${video}" .mp4)"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" \
    "${ROOT}/envs/av_experts_20260728/bin/python" \
    "${ROOT}/agents/code/run_latentsync_av1_expert_20260728.py" \
    --video "${video}" \
    --model-dir "${ROOT}/models/expert_model/latentsync" \
    >"${RESULT_DIR}/${stem}.json" \
    2>"${RESULT_DIR}/${stem}.log"
  printf '[done] %s\n' "${stem}"
done
