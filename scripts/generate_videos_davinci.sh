#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON:-python3}"

# Editable defaults. Command-line arguments still override these values.
PROMPT_JSON="${PROMPT_JSON:-data/prompts/A/A1_SpeechNaturalness.json}"
DAVINCI_DIR="${DAVINCI_MAGIHUMAN_DIR:-/home/chatgpt9/repos/magi/daVinci-MagiHuman}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/magi}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
PROFILE="${PROFILE:-base}"
IDS="${IDS:-}"
START_ID="${START_ID:-}"
END_ID="${END_ID:-}"
LIMIT="${LIMIT:-}"
SECONDS="${SECONDS:-4}"
GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
CP_SIZE="${CP_SIZE:-$GPUS_PER_NODE}"
MASTER_PORT="${MASTER_PORT:-6013}"
MISSING_IMAGE_POLICY="${MISSING_IMAGE_POLICY:-error}"

args=(
  --prompt-json "$PROMPT_JSON"
  --davinci-dir "$DAVINCI_DIR"
  --output-root "$OUTPUT_ROOT"
  --image-root "$IMAGE_ROOT"
  --profile "$PROFILE"
  --seconds "$SECONDS"
  --gpus-per-node "$GPUS_PER_NODE"
  --cp-size "$CP_SIZE"
  --master-port "$MASTER_PORT"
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

exec "$PYTHON_BIN" -m video_generation.davinci "${args[@]}" "$@"
