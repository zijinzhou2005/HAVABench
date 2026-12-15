#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=runtime_dirs.sh
source "$ROOT/scripts/runtime_dirs.sh"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON:-python3}"

# Editable defaults. Command-line arguments still override these values.
PROMPT_JSON="${PROMPT_JSON:-data/prompts/A/A1_Speech_Naturalness.json}"
DAVINCI_DIR="${DAVINCI_MAGIHUMAN_DIR:-$ROOT/videogen/daVinci-MagiHuman/daVinci-MagiHuman}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/magi}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
PROMPT_FIELD="${PROMPT_FIELD:-prompt_magi}"
PROFILE="${PROFILE:-sr_1080p}"
CONFIG_PATH="${CONFIG_PATH:-}"
IDS="${IDS:-}"
START_ID="${START_ID:-}"
END_ID="${END_ID:-}"
LIMIT="${LIMIT:-}"
OVERWRITE="${OVERWRITE:-1}"
VIDEO_SECONDS="${VIDEO_SECONDS:-8}"
GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
CP_SIZE="${CP_SIZE:-1}"
MASTER_PORT="${MASTER_PORT:-6013}"
MISSING_IMAGE_POLICY="${MISSING_IMAGE_POLICY:-error}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"

# daVinci example configs contain /path/to/checkpoints placeholders.
# Set CHECKPOINT_ROOT to the directory that contains base/, distill/,
# stable-audio-open-1.0/, t5gemma-9b-9b-ul2/, Wan2.2-TI2V-5B/, etc.
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${CHECKPOINT_ROOT:+$CHECKPOINT_ROOT/base}}"
DISTILL_CHECKPOINT="${DISTILL_CHECKPOINT:-${CHECKPOINT_ROOT:+$CHECKPOINT_ROOT/distill}}"
AUDIO_MODEL_PATH="${AUDIO_MODEL_PATH:-${CHECKPOINT_ROOT:+$CHECKPOINT_ROOT/stable-audio-open-1.0}}"
TEXT_MODEL_PATH="${TEXT_MODEL_PATH:-${CHECKPOINT_ROOT:+$CHECKPOINT_ROOT/t5gemma-9b-9b-ul2}}"
VAE_MODEL_PATH="${VAE_MODEL_PATH:-${CHECKPOINT_ROOT:+$CHECKPOINT_ROOT/Wan2.2-TI2V-5B}}"
TURBO_VAE_CONFIG="${TURBO_VAE_CONFIG:-${CHECKPOINT_ROOT:+$CHECKPOINT_ROOT/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json}}"
TURBO_VAE_CKPT="${TURBO_VAE_CKPT:-${CHECKPOINT_ROOT:+$CHECKPOINT_ROOT/turbo_vae/checkpoint-340000.ckpt}}"
SR_540P_CHECKPOINT="${SR_540P_CHECKPOINT:-${CHECKPOINT_ROOT:+$CHECKPOINT_ROOT/540p_sr}}"
SR_1080P_CHECKPOINT="${SR_1080P_CHECKPOINT:-${CHECKPOINT_ROOT:+$CHECKPOINT_ROOT/1080p_sr}}"

args=(
  --prompt-json "$PROMPT_JSON"
  --davinci-dir "$DAVINCI_DIR"
  --output-root "$OUTPUT_ROOT"
  --image-root "$IMAGE_ROOT"
  --prompt-field "$PROMPT_FIELD"
  --profile "$PROFILE"
  --seconds "$VIDEO_SECONDS"
  --missing-image-policy "$MISSING_IMAGE_POLICY"
)

if [[ -n "$CONFIG_PATH" ]]; then
  args+=(--config-path "$CONFIG_PATH")
fi

case "$PROFILE" in
  distill)
    if [[ -n "$DISTILL_CHECKPOINT" ]]; then
      args+=(--engine_config.load "$DISTILL_CHECKPOINT")
    fi
    ;;
  *)
    if [[ -n "$BASE_CHECKPOINT" ]]; then
      args+=(--engine_config.load "$BASE_CHECKPOINT")
    fi
    ;;
esac

if [[ -n "$AUDIO_MODEL_PATH" ]]; then
  args+=(--evaluation_config.audio_model_path "$AUDIO_MODEL_PATH")
fi
if [[ -n "$TEXT_MODEL_PATH" ]]; then
  args+=(--evaluation_config.txt_model_path "$TEXT_MODEL_PATH")
fi
if [[ -n "$VAE_MODEL_PATH" ]]; then
  args+=(--evaluation_config.vae_model_path "$VAE_MODEL_PATH")
fi
if [[ -n "$TURBO_VAE_CONFIG" ]]; then
  args+=(--evaluation_config.student_config_path "$TURBO_VAE_CONFIG")
fi
if [[ -n "$TURBO_VAE_CKPT" ]]; then
  args+=(--evaluation_config.student_ckpt_path "$TURBO_VAE_CKPT")
fi
if [[ "$PROFILE" == "sr_540p" && -n "$SR_540P_CHECKPOINT" ]]; then
  args+=(--evaluation_config.sr_model_path "$SR_540P_CHECKPOINT")
fi
if [[ "$PROFILE" == "sr_1080p" && -n "$SR_1080P_CHECKPOINT" ]]; then
  args+=(--evaluation_config.sr_model_path "$SR_1080P_CHECKPOINT")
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
