#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OVI_DIR="${OVI_DIR:-/inspire/hdd/project/qproject-fundationmodel/public/zijin/videogen/Ovi}"
export PYTHONPATH="$ROOT/src:$OVI_DIR${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON:-/inspire/hdd/project/qproject-fundationmodel/public/zijin/miniconda3/envs/ovi/bin/python}"

# Editable defaults. Command-line arguments still override these values.
PROMPT_JSON="${PROMPT_JSON:-data/prompts/A/A1_Speech_Naturalness.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/ovi}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
PROMPT_FIELD="${PROMPT_FIELD:-prompt_ovi}"
IDS="${IDS:-}"
START_ID="${START_ID:-}"
END_ID="${END_ID:-}"
LIMIT="${LIMIT:-}"
OVERWRITE="${OVERWRITE:-1}"
MISSING_IMAGE_POLICY="${MISSING_IMAGE_POLICY:-error}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"

# Ovi 1.1 defaults. Ovi internally snaps dimensions to the model target area
# while preserving aspect ratio.
CONFIG_FILE="${CONFIG_FILE:-ovi/configs/inference/inference_fusion.yaml}"
CKPT_DIR="${CKPT_DIR:-ckpts}"
MODEL_NAME="${MODEL_NAME:-960x960_10s}"
HEIGHT="${HEIGHT:-704}"
WIDTH="${WIDTH:-1280}"
SAMPLE_STEPS="${SAMPLE_STEPS:-50}"
SOLVER_NAME="${SOLVER_NAME:-unipc}"
SHIFT="${SHIFT:-5.0}"
AUDIO_GUIDANCE_SCALE="${AUDIO_GUIDANCE_SCALE:-3.0}"
VIDEO_GUIDANCE_SCALE="${VIDEO_GUIDANCE_SCALE:-4.0}"
SLG_LAYER="${SLG_LAYER:-11}"
SEED="${SEED:-103}"
SEED_STEP="${SEED_STEP:-1}"
CPU_OFFLOAD="${CPU_OFFLOAD:-0}"
FP8="${FP8:-0}"
QINT8="${QINT8:-0}"
ATTEMPTS="${ATTEMPTS:-1}"
RETRY_SLEEP="${RETRY_SLEEP:-10}"
VIDEO_NEGATIVE_PROMPT="${VIDEO_NEGATIVE_PROMPT:-jitter, bad hands, blur, distortion}"
AUDIO_NEGATIVE_PROMPT="${AUDIO_NEGATIVE_PROMPT:-robotic, muffled, echo, distorted}"

args=(
  --prompt-json "$PROMPT_JSON"
  --ovi-dir "$OVI_DIR"
  --config-file "$CONFIG_FILE"
  --ckpt-dir "$CKPT_DIR"
  --output-root "$OUTPUT_ROOT"
  --image-root "$IMAGE_ROOT"
  --prompt-field "$PROMPT_FIELD"
  --missing-image-policy "$MISSING_IMAGE_POLICY"
  --model-name "$MODEL_NAME"
  --height "$HEIGHT"
  --width "$WIDTH"
  --sample-steps "$SAMPLE_STEPS"
  --solver-name "$SOLVER_NAME"
  --shift "$SHIFT"
  --audio-guidance-scale "$AUDIO_GUIDANCE_SCALE"
  --video-guidance-scale "$VIDEO_GUIDANCE_SCALE"
  --slg-layer "$SLG_LAYER"
  --seed "$SEED"
  --seed-step "$SEED_STEP"
  --attempts "$ATTEMPTS"
  --retry-sleep "$RETRY_SLEEP"
  --video-negative-prompt "$VIDEO_NEGATIVE_PROMPT"
  --audio-negative-prompt "$AUDIO_NEGATIVE_PROMPT"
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
if [[ "${OVERWRITE:-0}" == "1" || "${OVERWRITE:-false}" == "true" ]]; then
  args+=(--overwrite)
fi
if [[ "${DRY_RUN:-0}" == "1" || "${DRY_RUN:-false}" == "true" ]]; then
  args+=(--dry-run)
fi
if [[ "$CPU_OFFLOAD" == "1" || "$CPU_OFFLOAD" == "true" ]]; then
  args+=(--cpu-offload)
fi
if [[ "$FP8" == "1" || "$FP8" == "true" ]]; then
  args+=(--fp8)
fi
if [[ "$QINT8" == "1" || "$QINT8" == "true" ]]; then
  args+=(--qint8)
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
      exec "$PYTHON_BIN" -m video_generation.ovi \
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

exec "$PYTHON_BIN" -m video_generation.ovi "${args[@]}" "$@"
