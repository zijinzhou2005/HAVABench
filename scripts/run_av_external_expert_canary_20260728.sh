#!/usr/bin/env bash
set -euo pipefail

ROOT="${HAVABENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${ROOT}/envs/av_experts_20260728/bin/python"
OUTPUT_ROOT="${ROOT}/outputs/evaluator_external_expert_canary_20260728"

cd "${ROOT}"

"${PYTHON}" src/evaluate.py \
  --model-name nava \
  --target AV1_Lip_Sync \
  --ids 17 \
  --output-root "${OUTPUT_ROOT}" \
  --run-name latentsync_av1_nava17 \
  --no-auto-download-experts \
  --av1-lipsync-external-model-dir "${ROOT}/models/expert_model/latentsync" \
  --av1-lipsync-external-score-field normalized_100.av1_lipsync_external_100 \
  --av1-lipsync-external-timeout-sec 600 \
  --av1-lipsync-external-command \
  "${PYTHON} ${ROOT}/agents/code/run_latentsync_av1_expert_20260728.py --video {video} --audio {audio} --model-dir {model_dir} --sample-json {sample_json}"

"${PYTHON}" src/evaluate.py \
  --model-name ovi \
  --target AV2_Speaker_Attribution_Turn_Taking \
  --ids 3 \
  --output-root "${OUTPUT_ROOT}" \
  --run-name light_asd_av2_ovi3 \
  --no-auto-download-experts \
  --av2-active-speaker-external-model-dir "${ROOT}/models/expert_model/light_asd" \
  --av2-active-speaker-external-score-field normalized_100.av2_active_speaker_external_100 \
  --av2-active-speaker-external-timeout-sec 900 \
  --av2-active-speaker-external-command \
  "${PYTHON} ${ROOT}/agents/code/run_light_asd_av2_expert_20260728.py --video {video} --audio {audio} --model-dir {model_dir} --sample-json {sample_json}"
