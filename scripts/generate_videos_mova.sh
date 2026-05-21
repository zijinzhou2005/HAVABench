#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON:-python3}"

# Editable defaults. Command-line arguments still override these values.
PROMPT_JSON="${PROMPT_JSON:-data/prompts/A/A1_Speech_Naturalness.json}"
MOVA_DIR="${MOVA_DIR:-/inspire/hdd/project/qproject-fundationmodel/public/zijin/MOVA}"
RUN_SCRIPT="${RUN_SCRIPT:-scripts/run_h200_single.sh}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/mova720}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
PROMPT_FIELD="${PROMPT_FIELD:-prompt_mova}"
DEFAULT_REF_PATH="${DEFAULT_REF_PATH:-data/image/_mova_white_ref.png}"
CREATE_DEFAULT_REF="${CREATE_DEFAULT_REF:-true}"
LOG_ROOT="${LOG_ROOT:-}"
IDS="${IDS:-}"
START_ID="${START_ID:-}"
END_ID="${END_ID:-}"
LIMIT="${LIMIT:-}"
OVERWRITE="${OVERWRITE:-1}"
MISSING_IMAGE_POLICY="${MISSING_IMAGE_POLICY:-default}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
MASTER_PORT="${MASTER_PORT:-6200}"
CP_SIZE="${CP_SIZE:-1}"

# MOVA 720p defaults. Adjust these on the server if you switch checkpoints.
CKPT_PATH="${CKPT_PATH:-/inspire/hdd/project/qproject-fundationmodel/public/zijin/checkpoints/MOVA-720p}"
HEIGHT="${HEIGHT:-720}"
WIDTH="${WIDTH:-1280}"
NUM_FRAMES="${NUM_FRAMES:-193}"
FPS="${FPS:-24}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-25}"
CFG_SCALE="${CFG_SCALE:-5.0}"
SIGMA_SHIFT="${SIGMA_SHIFT:-5.0}"
SEED="${SEED:-42}"
SEED_STEP="${SEED_STEP:-1}"
ATTN_TYPE="${ATTN_TYPE:-fa}"
OFFLOAD="${OFFLOAD:-none}"
REMOVE_VIDEO_DIT="${REMOVE_VIDEO_DIT:-false}"
ATTEMPTS="${ATTEMPTS:-1}"
RETRY_SLEEP="${RETRY_SLEEP:-10}"
PRINT_LOG_TAIL_LINES="${PRINT_LOG_TAIL_LINES:-200}"

args=(
  --prompt-json "$PROMPT_JSON"
  --mova-dir "$MOVA_DIR"
  --run-script "$RUN_SCRIPT"
  --output-root "$OUTPUT_ROOT"
  --image-root "$IMAGE_ROOT"
  --prompt-field "$PROMPT_FIELD"
  --default-ref-path "$DEFAULT_REF_PATH"
  --missing-image-policy "$MISSING_IMAGE_POLICY"
  --ckpt-path "$CKPT_PATH"
  --height "$HEIGHT"
  --width "$WIDTH"
  --num-frames "$NUM_FRAMES"
  --fps "$FPS"
  --num-inference-steps "$NUM_INFERENCE_STEPS"
  --cfg-scale "$CFG_SCALE"
  --sigma-shift "$SIGMA_SHIFT"
  --seed "$SEED"
  --seed-step "$SEED_STEP"
  --attn-type "$ATTN_TYPE"
  --offload "$OFFLOAD"
  --cp-size "$CP_SIZE"
  --master-port "$MASTER_PORT"
  --attempts "$ATTEMPTS"
  --retry-sleep "$RETRY_SLEEP"
  --print-log-tail-lines "$PRINT_LOG_TAIL_LINES"
)

if [[ "$CREATE_DEFAULT_REF" != "1" && "$CREATE_DEFAULT_REF" != "true" ]]; then
  args+=(--no-create-default-ref)
fi

if [[ -n "$LOG_ROOT" ]]; then
  args+=(--log-root "$LOG_ROOT")
fi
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
if [[ "$REMOVE_VIDEO_DIT" == "1" || "$REMOVE_VIDEO_DIT" == "true" ]]; then
  args+=(--remove-video-dit)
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
    worker_port=$((MASTER_PORT + worker_index))
    log_prefix="[worker $worker_index/$PARALLEL_WORKERS gpu=$gpu_id]"
    echo "$log_prefix start"
    (
      export CUDA_VISIBLE_DEVICES="$gpu_id"
      exec "$PYTHON_BIN" -m video_generation.mova \
        "${args[@]}" \
        "$@" \
        --num-shards "$PARALLEL_WORKERS" \
        --shard-index "$worker_index" \
        --cp-size 1 \
        --cuda-visible-devices "$gpu_id" \
        --master-port "$worker_port"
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

exec "$PYTHON_BIN" -m video_generation.mova "${args[@]}" "$@"
