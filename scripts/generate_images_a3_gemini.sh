#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PROMPT_JSON="${PROMPT_JSON:-data/prompts/AV/AV1_Lip_Sync.json}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-4}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-9}"
RETRY_INITIAL_DELAY_SEC="${RETRY_INITIAL_DELAY_SEC:-2}"
RETRY_MAX_DELAY_SEC="${RETRY_MAX_DELAY_SEC:-60}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
LOG_DIR="${LOG_DIR:-outputs/logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/generate_images_a3_gemini.log}"

mkdir -p "$LOG_DIR"

args=(
  --prompt-json "$PROMPT_JSON"
  --image-root "$IMAGE_ROOT"
  --only-ti2v
  --max-attempts "$MAX_ATTEMPTS"
  --retry-initial-delay-sec "$RETRY_INITIAL_DELAY_SEC"
  --retry-max-delay-sec "$RETRY_MAX_DELAY_SEC"
  --max-tokens "$MAX_TOKENS"
)

if [[ "${OVERWRITE:-0}" == "1" || "${OVERWRITE:-false}" == "true" ]]; then
  args+=(--overwrite)
fi
if [[ "${DRY_RUN:-0}" == "1" || "${DRY_RUN:-false}" == "true" ]]; then
  args+=(--dry-run)
fi
if [[ "${QUIET:-0}" == "1" || "${QUIET:-false}" == "true" ]]; then
  args+=(--quiet)
fi
if [[ -n "${IDS:-}" ]]; then
  args+=(--ids "$IDS")
fi
if [[ -n "${START_ID:-}" ]]; then
  args+=(--start-id "$START_ID")
fi
if [[ -n "${END_ID:-}" ]]; then
  args+=(--end-id "$END_ID")
fi
if [[ -n "${LIMIT:-}" ]]; then
  args+=(--limit "$LIMIT")
fi

echo "Prompt JSON: $PROMPT_JSON"
echo "Image root: $IMAGE_ROOT"
echo "Parallel workers: $PARALLEL_WORKERS"
echo "Log file: $LOG_FILE"

exec env PARALLEL_WORKERS="$PARALLEL_WORKERS" \
  bash scripts/generate_images_gemini.sh "${args[@]}" "$@" 2>&1 | tee "$LOG_FILE"
