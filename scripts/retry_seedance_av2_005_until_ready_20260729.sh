#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SAMPLE_ID="AV2_005"
METRIC="AV2_Speaker_Attribution_Turn_Taking"
OUTPUT_ROOT="outputs/closed_api_generation_20260728/model_specific80/seedance20_standard"
SAMPLE_ROOT="$OUTPUT_ROOT/samples/$METRIC/$SAMPLE_ID"
VIDEO="$SAMPLE_ROOT/$SAMPLE_ID.mp4"
STATE="$SAMPLE_ROOT/state.json"
RUN_ROOT="outputs/closed_api_generation_20260728/model_specific80/seedance20_standard_retry"
LOG="$RUN_ROOT/retry.log"
EXIT_FILE="$RUN_ROOT/retry.exit"
ATTEMPTS_FILE="$RUN_ROOT/attempts"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-48}"
RETRY_SECONDS="${RETRY_SECONDS:-900}"
PYTHON="${PYTHON:-$ROOT/.venv-qwen35-20260728/bin/python}"

mkdir -p "$RUN_ROOT"
rm -f "$EXIT_FILE"

is_ready() {
  [[ -f "$VIDEO" ]] && [[ "$(stat -c %s "$VIDEO")" -gt 1024 ]]
}

if is_ready; then
  echo "[ready] $VIDEO" | tee -a "$LOG"
  printf '0\n' >"$EXIT_FILE"
  exit 0
fi

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  printf '%s\n' "$attempt" >"$ATTEMPTS_FILE"
  echo "[$(date -u +%FT%TZ)] attempt=$attempt/$MAX_ATTEMPTS" | tee -a "$LOG"

  ARKCLI_CALLER_TYPE=ai_agent \
  ARKCLI_CALLER_NAME=codex \
  ARKCLI_SKILL_NAME=arkcli-gen \
  "$PYTHON" agents/code/run_seedance20_closed80.py \
    --manifest \
      paper/aaai2027/artifacts/closed_api_model_specific_80_20260728/seedance20_standard/prompts_80.csv \
    --reference-root \
      paper/aaai2027/artifacts/closed_api_model_specific_80_20260728/seedance20_standard/privacy_safe_reference_images \
    --output-root "$OUTPUT_ROOT" \
    --sample-id "$SAMPLE_ID" \
    --retry-failed \
    --submit-workers 1 \
    --poll-workers 1 \
    --poll-seconds 15 \
    >>"$LOG" 2>&1

  if is_ready && [[ "$(jq -r '.status // empty' "$STATE" 2>/dev/null)" == "succeeded" ]]; then
    echo "[$(date -u +%FT%TZ)] succeeded" | tee -a "$LOG"
    touch "$RUN_ROOT/COMPLETED"
    printf '0\n' >"$EXIT_FILE"
    exit 0
  fi

  if [[ "$attempt" -lt "$MAX_ATTEMPTS" ]]; then
    sleep "$RETRY_SECONDS"
  fi
done

echo "[$(date -u +%FT%TZ)] exhausted attempts" | tee -a "$LOG"
printf '1\n' >"$EXIT_FILE"
exit 1
