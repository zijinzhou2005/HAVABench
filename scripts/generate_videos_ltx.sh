#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=runtime_dirs.sh
source "$ROOT/scripts/runtime_dirs.sh"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# Editable defaults. Command-line arguments still override these values.
PROMPT_JSON="${PROMPT_JSON:-data/prompts/A/A1_Speech_Naturalness.json}"
LTX_DIR="${LTX_DIR:-$ROOT/videogen/LTX-2}"
PYTHON_BIN="${PYTHON:-$LTX_DIR/.venv/bin/python}"
LTX_RUNNER="${LTX_RUNNER:-module}"
LTX_PIPELINE_MODULE="${LTX_PIPELINE_MODULE:-ltx_pipelines.ti2vid_two_stages}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/ltx23}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
PROMPT_FIELD="${PROMPT_FIELD:-prompt_ltx}"
IDS="${IDS:-}"
START_ID="${START_ID:-}"
END_ID="${END_ID:-}"
LIMIT="${LIMIT:-}"
OVERWRITE="${OVERWRITE:-1}"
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
FFMPEG_BIN="${FFMPEG_BIN:-ffmpeg}"

SEED="${SEED:-10}"
SEED_STEP="${SEED_STEP:-1}"
ATTEMPTS="${ATTEMPTS:-1}"
RETRY_SLEEP="${RETRY_SLEEP:-10}"

# Official LTX two-stage defaults. Edit these on the server if your model files
# live elsewhere. These are used by the direct Python module runner.
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$LTX_DIR/checkpoints}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${CHECKPOINT_ROOT}/ltx-2.3-22b-dev.safetensors}"
DISTILLED_LORA_PATH="${DISTILLED_LORA_PATH:-${CHECKPOINT_ROOT}/ltx-2.3-22b-distilled-lora-384.safetensors}"
DISTILLED_LORA_STRENGTH="${DISTILLED_LORA_STRENGTH:-0.8}"
DISTILLED_CHECKPOINT_PATH="${DISTILLED_CHECKPOINT_PATH:-${CHECKPOINT_ROOT}/ltx-2.3-22b-distilled-1.1.safetensors}"
SPATIAL_UPSAMPLER_PATH="${SPATIAL_UPSAMPLER_PATH:-${CHECKPOINT_ROOT}/ltx-2.3-spatial-upscaler-x2-1.0.safetensors}"
GEMMA_ROOT="${GEMMA_ROOT:-${CHECKPOINT_ROOT}/gemma}"
ENHANCE_PROMPT="${ENHANCE_PROMPT:-0}"
USE_FP8_CAST="${USE_FP8_CAST:-0}"
QUANTIZATION="${QUANTIZATION:-}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-}"
LTX_RUN_SCRIPT="${LTX_RUN_SCRIPT:-run_ltx2_distilled.sh}"

args=(
  --prompt-json "$PROMPT_JSON"
  --ltx-dir "$LTX_DIR"
  --runner "$LTX_RUNNER"
  --pipeline-module "$LTX_PIPELINE_MODULE"
  --run-script "$LTX_RUN_SCRIPT"
  --output-root "$OUTPUT_ROOT"
  --image-root "$IMAGE_ROOT"
  --prompt-field "$PROMPT_FIELD"
  --missing-image-policy "$MISSING_IMAGE_POLICY"
  --height "$HEIGHT"
  --width "$WIDTH"
  --num-frames "$NUM_FRAMES"
  --frame-rate "$FRAME_RATE"
  --crop-width "$CROP_WIDTH"
  --crop-height "$CROP_HEIGHT"
  --crop-x "$CROP_X"
  --crop-y "$CROP_Y"
  --ffmpeg-bin "$FFMPEG_BIN"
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
args+=(--checkpoint-root "$CHECKPOINT_ROOT")
args+=(--checkpoint-path "$CHECKPOINT_PATH")
args+=(--distilled-lora-path "$DISTILLED_LORA_PATH")
args+=(--distilled-lora-strength "$DISTILLED_LORA_STRENGTH")
args+=(--distilled-checkpoint-path "$DISTILLED_CHECKPOINT_PATH")
args+=(--spatial-upsampler-path "$SPATIAL_UPSAMPLER_PATH")
args+=(--gemma-root "$GEMMA_ROOT")

if [[ -n "$QUANTIZATION" ]]; then
  args+=(--quantization "$QUANTIZATION")
fi
if [[ -n "$NUM_INFERENCE_STEPS" ]]; then
  args+=(--num-inference-steps "$NUM_INFERENCE_STEPS")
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
