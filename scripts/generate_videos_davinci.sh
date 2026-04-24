#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON:-python3}"

# Editable defaults. Command-line arguments still override these values.
PROMPT_JSON="${PROMPT_JSON:-data/prompts/A/A1_SpeechNaturalness.json}"
DAVINCI_DIR="${DAVINCI_MAGIHUMAN_DIR:-/inspire/hdd/project/qproject-fundationmodel/public/zijin/videogen/daVinci-MagiHuman/daVinci-MagiHuman}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/magi}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
PROFILE="${PROFILE:-base}"
IDS="${IDS:-}"
START_ID="${START_ID:-}"
END_ID="${END_ID:-}"
LIMIT="${LIMIT:-}"
SECONDS="${SECONDS:-4}"
GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
CP_SIZE="${CP_SIZE:-1}"
MASTER_PORT="${MASTER_PORT:-6013}"
MISSING_IMAGE_POLICY="${MISSING_IMAGE_POLICY:-error}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"

args=(
  --prompt-json "$PROMPT_JSON"
  --davinci-dir "$DAVINCI_DIR"
  --output-root "$OUTPUT_ROOT"
  --image-root "$IMAGE_ROOT"
  --profile "$PROFILE"
  --seconds "$SECONDS"
  --missing-image-policy "$MISSING_IMAGE_POLICY"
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
      exec "$PYTHON_BIN" -m video_generation.davinci \
        "${args[@]}" \
        "$@" \
        --gpus-per-node 1 \
        --cp-size 1 \
        --master-port "$worker_port" \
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

exec "$PYTHON_BIN" -m video_generation.davinci \
  "${args[@]}" \
  --gpus-per-node "$GPUS_PER_NODE" \
  --cp-size "$CP_SIZE" \
  --master-port "$MASTER_PORT" \
  "$@"
