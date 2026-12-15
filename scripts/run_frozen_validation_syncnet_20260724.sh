#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
SYNCNET_ROOT="${SYNCNET_ROOT:-$ROOT/videogen/syncnet_python}"
PROMPT_ROOT_BASE="${PROMPT_ROOT_BASE:-paper/aaai2027/artifacts/human_gold_media_20260724/evaluator_prompt_roots/validation}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/evaluator_human_validation_syncnet_20260724}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23,magi,nava,ovi}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
EXTERNAL_TIMEOUT_SEC="${EXTERNAL_TIMEOUT_SEC:-900}"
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
  "$ROOT/scripts/run_syncnet_lipsync_expert.py" \
  "$SYNCNET_ROOT/data/syncnet_v2.model" \
  "$SYNCNET_ROOT/detectors/s3fd/weights/sfd_face.pth"; do
  if [[ ! -e "$required" ]]; then
    echo "Required SyncNet asset is unavailable: $required" >&2
    exit 1
  fi
done

external_command=(
  "$PYTHON_BIN"
  "$ROOT/scripts/run_syncnet_lipsync_expert.py"
  --video "{video}"
  --audio "{audio}"
  --model-dir "{model_dir}"
  --sample-id "{sample_id}"
)
printf -v external_template '%q ' "${external_command[@]}"
external_template="${external_template% }"

IFS=',' read -r -a model_list <<< "$VIDEO_MODELS"
for video_model in "${model_list[@]}"; do
  prompt_root="$PROMPT_ROOT_BASE/$video_model"
  if [[ ! -s "$prompt_root/AV/AV1_Lip_Sync.json" ]]; then
    echo "Frozen AV1 validation prompt root is missing: $prompt_root" >&2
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
    --run-name "frozen_validation_syncnet_${video_model}_${RUN_STAMP}"
    --target AV1_Lip_Sync
    --strict-missing-video
    --run-expert
    --no-run-mllm
    --no-auto-download-experts
    --av1-lipsync-external-command "$external_template"
    --av1-lipsync-external-model-dir "$SYNCNET_ROOT"
    --av1-lipsync-external-score-field av1_lipsync_external_100
    --av1-lipsync-external-timeout-sec "$EXTERNAL_TIMEOUT_SEC"
    --av1-lipsync-external-cwd "$ROOT"
  )
  echo "[syncnet] model=$video_model run_stamp=$RUN_STAMP"
  if (( DRY_RUN == 1 )); then
    printf '%q ' "${command[@]}"
    printf '\n'
  else
    "${command[@]}"
  fi
done

echo "[syncnet] completed models=$VIDEO_MODELS output_root=$OUTPUT_ROOT"
