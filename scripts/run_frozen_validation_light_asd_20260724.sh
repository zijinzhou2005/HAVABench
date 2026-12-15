#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${LIGHT_ASD_ROOT:-$ROOT/videogen/Light-ASD}"
PROMPT_ROOT_BASE="${PROMPT_ROOT_BASE:-paper/aaai2027/artifacts/human_gold_media_20260724/evaluator_prompt_roots/validation}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/evaluator_human_validation_light_asd_20260724}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23,magi,nava,ovi}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
EXTERNAL_TIMEOUT_SEC="${EXTERNAL_TIMEOUT_SEC:-1800}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --run-stamp)
      RUN_STAMP="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--output-root PATH] [--run-stamp VALUE] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

for required in \
  "$PYTHON_BIN" \
  "$ROOT/scripts/run_light_asd_active_speaker_expert.py" \
  "$MODEL_DIR/Columbia_test.py" \
  "$MODEL_DIR/weight/finetuning_TalkSet.model" \
  "$MODEL_DIR/model/faceDetector/s3fd/sfd_face.pth"; do
  if [[ ! -e "$required" ]]; then
    echo "Required Light-ASD asset is unavailable: $required" >&2
    exit 1
  fi
done

external_command=(
  "$PYTHON_BIN"
  "$ROOT/scripts/run_light_asd_active_speaker_expert.py"
  --video "{video}"
  --audio "{audio}"
  --sample-json "{sample_json}"
  --model-dir "{model_dir}"
  --sample-id "{sample_id}"
)
printf -v external_template '%q ' "${external_command[@]}"
external_template="${external_template% }"

IFS=',' read -r -a model_list <<< "$VIDEO_MODELS"
for video_model in "${model_list[@]}"; do
  prompt_root="$PROMPT_ROOT_BASE/$video_model"
  if [[ ! -s "$prompt_root/AV/AV2_Speaker_Attribution_Turn_Taking.json" ]]; then
    echo "Frozen AV2 validation prompt root is missing: $prompt_root" >&2
    exit 1
  fi
  command=(
    "$PYTHON_BIN"
    src/evaluate.py
    --prompt-root "$prompt_root"
    --video-root data/videos
    --image-root data/image
    --video-model-name "$video_model"
    --output-root "$OUTPUT_ROOT"
    --run-name "frozen_validation_light_asd_${video_model}_${RUN_STAMP}"
    --target AV2_Speaker_Attribution_Turn_Taking
    --strict-missing-video
    --run-expert
    --no-run-mllm
    --no-auto-download-experts
    --no-run-av2-active-speaker-proxy
    --no-run-av2-diarization
    --no-run-whisper-asr
    --no-run-av2-voice-binding-external
    --av2-active-speaker-external-command "$external_template"
    --av2-active-speaker-external-model-dir "$MODEL_DIR"
    --av2-active-speaker-external-score-field av2_active_speaker_external_100
    --av2-active-speaker-external-timeout-sec "$EXTERNAL_TIMEOUT_SEC"
    --av2-active-speaker-external-cwd "$ROOT"
  )
  echo "[light-asd] model=$video_model run_stamp=$RUN_STAMP"
  if (( DRY_RUN == 1 )); then
    printf '%q ' "${command[@]}"
    printf '\n'
  else
    "${command[@]}"
  fi
done

echo "[light-asd] completed models=$VIDEO_MODELS output_root=$OUTPUT_ROOT"
