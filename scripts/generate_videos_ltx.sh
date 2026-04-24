#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON:-python3}"

# Editable defaults. Command-line arguments still override these values.
PROMPT_JSON="${PROMPT_JSON:-data/prompts/A/A1_SpeechNaturalness.json}"
LTX_DIR="${LTX_DIR:-/home/chatgpt9/repos/magi/LTX-2}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/ltx23}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
IDS="${IDS:-}"
START_ID="${START_ID:-}"
END_ID="${END_ID:-}"
LIMIT="${LIMIT:-}"
MISSING_IMAGE_POLICY="${MISSING_IMAGE_POLICY:-error}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"

# LTX requires NUM_FRAMES = 8*K + 1. 193 frames at 24fps is about 8.04s.
HEIGHT="${HEIGHT:-1088}"
WIDTH="${WIDTH:-1920}"
NUM_FRAMES="${NUM_FRAMES:-193}"
FRAME_RATE="${FRAME_RATE:-24}"
CROP_TO_1080="${CROP_TO_1080:-1}"
CROP_WIDTH="${CROP_WIDTH:-1920}"
CROP_HEIGHT="${CROP_HEIGHT:-1080}"
CROP_X="${CROP_X:-0}"
CROP_Y="${CROP_Y:-4}"

SEED="${SEED:-10}"
SEED_STEP="${SEED_STEP:-1}"
ATTEMPTS="${ATTEMPTS:-1}"
RETRY_SLEEP="${RETRY_SLEEP:-10}"

# Optional LTX checkpoint overrides. If unset, run_ltx2_distilled.sh uses its own defaults.
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-}"
DISTILLED_CHECKPOINT_PATH="${DISTILLED_CHECKPOINT_PATH:-}"
SPATIAL_UPSAMPLER_PATH="${SPATIAL_UPSAMPLER_PATH:-}"
GEMMA_ROOT="${GEMMA_ROOT:-}"
ENHANCE_PROMPT="${ENHANCE_PROMPT:-0}"
USE_FP8_CAST="${USE_FP8_CAST:-0}"

args=(
  --prompt-json "$PROMPT_JSON"
  --ltx-dir "$LTX_DIR"
  --output-root "$OUTPUT_ROOT"
  --image-root "$IMAGE_ROOT"
  --missing-image-policy "$MISSING_IMAGE_POLICY"
  --height "$HEIGHT"
  --width "$WIDTH"
  --num-frames "$NUM_FRAMES"
  --frame-rate "$FRAME_RATE"
  --crop-width "$CROP_WIDTH"
  --crop-height "$CROP_HEIGHT"
  --crop-x "$CROP_X"
  --crop-y "$CROP_Y"
  --seed "$SEED"
  --seed-step "$SEED_STEP"
  --attempts "$ATTEMPTS"
  --retry-sleep "$RETRY_SLEEP"
)

if [[ -n "$IDS" ]]; then
  args+=(--ids "$IDS")
fi
if [[ -n "$START_ID" ]]; then
  args+=(--start-id "$START_ID")
fi
if [[ -n "$END_ID" ]]; then
  args+=(--end-id "$END_ID")
fi
if [[ -n "$LIMIT" ]]; then
  args+=(--limit "$LIMIT")
fi
if [[ -n "$CHECKPOINT_ROOT" ]]; then
  args+=(--checkpoint-root "$CHECKPOINT_ROOT")
fi
if [[ -n "$DISTILLED_CHECKPOINT_PATH" ]]; then
  args+=(--distilled-checkpoint-path "$DISTILLED_CHECKPOINT_PATH")
fi
if [[ -n "$SPATIAL_UPSAMPLER_PATH" ]]; then
  args+=(--spatial-upsampler-path "$SPATIAL_UPSAMPLER_PATH")
fi
if [[ -n "$GEMMA_ROOT" ]]; then
  args+=(--gemma-root "$GEMMA_ROOT")
fi
if [[ "${OVERWRITE:-0}" == "1" || "${OVERWRITE:-false}" == "true" ]]; then
  args+=(--overwrite)
fi
if [[ "${DRY_RUN:-0}" == "1" || "${DRY_RUN:-false}" == "true" ]]; then
  args+=(--dry-run)
fi
if [[ "$CROP_TO_1080" == "1" || "$CROP_TO_1080" == "true" ]]; then
  args+=(--crop-to-1080 --delete-raw-after-crop)
fi
if [[ "$ENHANCE_PROMPT" == "1" || "$ENHANCE_PROMPT" == "true" ]]; then
  args+=(--enhance-prompt)
fi
if [[ "$USE_FP8_CAST" == "1" || "$USE_FP8_CAST" == "true" ]]; then
  args+=(--use-fp8-cast)
fi

if (( PARALLEL_WORKERS > 1 )); then
  if [[ -z "$GPU_IDS" ]]; then
    GPU_IDS="$(seq -s, 0 $((PARALLEL_WORKERS - 1)))"
  fi

  IFS=',' read -r -a gpu_array <<< "$GPU_IDS"
  if (( ${#gpu_array[@]} < PARALLEL_WORKERS )); then
    echo "GPU_IDS has ${#gpu_array[@]} GPU(s), but PARALLEL_WORKERS=$PARALLEL_WORKERS." >&2
    exit 2
  fi

  pids=()
  for worker_index in $(seq 0 $((PARALLEL_WORKERS - 1))); do
    gpu_id="${gpu_array[$worker_index]}"
    log_prefix="[worker $worker_index/$PARALLEL_WORKERS gpu=$gpu_id]"
    echo "$log_prefix start"
    (
      export CUDA_VISIBLE_DEVICES="$gpu_id"
      exec "$PYTHON_BIN" -m video_generation.ltx \
        "${args[@]}" \
        "$@" \
        --num-shards "$PARALLEL_WORKERS" \
        --shard-index "$worker_index"
    ) &
    pids+=("$!")
  done

  status=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      status=1
    fi
  done
  exit "$status"
fi

exec "$PYTHON_BIN" -m video_generation.ltx "${args[@]}" "$@"
