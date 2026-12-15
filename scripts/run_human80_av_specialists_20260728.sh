#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ROUTE="${1:-}"
if [[ "$ROUTE" != "syncnet" && "$ROUTE" != "light-asd" ]]; then
  echo "Usage: $0 syncnet|light-asd" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
PROMPT_ROOT_BASE="${PROMPT_ROOT_BASE:-paper/aaai2027/artifacts/evaluator_development_20260728/human80_model_prompt_roots}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/evaluator_route_search_20260728/human80_av_specialists}"
RUN_STAMP="${RUN_STAMP:-20260728}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

run_syncnet() {
  local syncnet_root="${SYNCNET_ROOT:-$ROOT/videogen/syncnet_python}"
  local external_template
  printf -v external_template '%q ' \
    "$PYTHON_BIN" \
    "$ROOT/scripts/run_syncnet_lipsync_expert.py" \
    --video "{video}" \
    --audio "{audio}" \
    --model-dir "{model_dir}" \
    --sample-id "{sample_id}"
  external_template="${external_template% }"

  local entries=("nava:17" "ovi:10" "magi:57" "ltx23:15")
  local entry video_model sample_id
  for entry in "${entries[@]}"; do
    video_model="${entry%%:*}"
    sample_id="${entry##*:}"
    "$PYTHON_BIN" src/evaluate.py \
      --prompt-root "$PROMPT_ROOT_BASE/$video_model" \
      --video-root data/videos \
      --image-root data/image \
      --video-model-name "$video_model" \
      --output-root "$OUTPUT_ROOT/syncnet" \
      --run-name "human80_syncnet_${video_model}_${RUN_STAMP}" \
      --target AV1_Lip_Sync \
      --ids "$sample_id" \
      --strict-missing-video \
      --run-expert \
      --no-run-mllm \
      --no-auto-download-experts \
      --av1-lipsync-external-command "$external_template" \
      --av1-lipsync-external-model-dir "$syncnet_root" \
      --av1-lipsync-external-score-field av1_lipsync_external_100 \
      --av1-lipsync-external-timeout-sec 1800 \
      --av1-lipsync-external-cwd "$ROOT"
  done
}

run_light_asd() {
  local model_dir="${LIGHT_ASD_ROOT:-$ROOT/videogen/Light-ASD}"
  local external_template
  printf -v external_template '%q ' \
    "$PYTHON_BIN" \
    "$ROOT/scripts/run_light_asd_active_speaker_expert.py" \
    --video "{video}" \
    --audio "{audio}" \
    --sample-json "{sample_json}" \
    --model-dir "{model_dir}" \
    --sample-id "{sample_id}"
  external_template="${external_template% }"

  local entries=("nava:42" "ltx23:39" "magi:32" "ovi:3")
  local entry video_model sample_id
  for entry in "${entries[@]}"; do
    video_model="${entry%%:*}"
    sample_id="${entry##*:}"
    "$PYTHON_BIN" src/evaluate.py \
      --prompt-root "$PROMPT_ROOT_BASE/$video_model" \
      --video-root data/videos \
      --image-root data/image \
      --video-model-name "$video_model" \
      --output-root "$OUTPUT_ROOT/light_asd" \
      --run-name "human80_light_asd_${video_model}_${RUN_STAMP}" \
      --target AV2_Speaker_Attribution_Turn_Taking \
      --ids "$sample_id" \
      --strict-missing-video \
      --run-expert \
      --no-run-mllm \
      --no-auto-download-experts \
      --no-run-av2-active-speaker-proxy \
      --no-run-av2-diarization \
      --no-run-whisper-asr \
      --no-run-av2-voice-binding-external \
      --av2-active-speaker-external-command "$external_template" \
      --av2-active-speaker-external-model-dir "$model_dir" \
      --av2-active-speaker-external-score-field av2_active_speaker_external_100 \
      --av2-active-speaker-external-timeout-sec 1800 \
      --av2-active-speaker-external-cwd "$ROOT"
  done
}

if [[ "$ROUTE" == "syncnet" ]]; then
  run_syncnet
else
  run_light_asd
fi
