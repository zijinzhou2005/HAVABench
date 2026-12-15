#!/usr/bin/env bash
set -euo pipefail

ROOT="${HAVABENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${ROOT}/.venv-qwen3-asr-20260728/bin/python"
MANIFEST="${ROOT}/outputs/evaluator_controls_20260728/av3_control_suite/moss_audio_manifest.csv"
OUTPUT_ROOT="${ROOT}/outputs/evaluator_controls_20260728/av3_moss_audio_controls"

cd "${ROOT}"
mkdir -p "${OUTPUT_ROOT}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

run_shard() {
  local gpu="$1"
  local shard="$2"
  shift 2
  CUDA_VISIBLE_DEVICES="${gpu}" \
    "${PYTHON}" agents/code/run_moss_audio_av3_events_20260728.py \
      --device cuda:0 \
      --manifest "${MANIFEST}" \
      --sample-ids "$@" \
      --output-dir "${OUTPUT_ROOT}/${shard}" \
      >"${OUTPUT_ROOT}/${shard}.log" 2>&1
}

run_shard 0 shard0 \
  AV3_029_original AV3_029_shift_-0200ms AV3_029_shift_+0200ms &
pid0=$!
run_shard 1 shard1 \
  AV3_029_shift_-0400ms AV3_029_shift_+0400ms &
pid1=$!
run_shard 2 shard2 \
  AV3_029_shift_-0800ms AV3_029_shift_+0800ms &
pid2=$!
run_shard 3 shard3 \
  AV3_029_wrong_source AV3_029_silence &
pid3=$!

status=0
for pid in "${pid0}" "${pid1}" "${pid2}" "${pid3}"; do
  wait "${pid}" || status=1
done

for shard in shard0 shard1 shard2 shard3; do
  echo "===== ${shard} ====="
  tail -n 10 "${OUTPUT_ROOT}/${shard}.log"
done
echo "AV3_MOSS_AUDIO_CONTROLS_DONE status=${status}"
exit "${status}"
