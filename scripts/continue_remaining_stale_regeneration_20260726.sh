#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_ROOT="${1:-}"
if [[ -z "$RUN_ROOT" ]]; then
  echo "Usage: $0 RUN_ROOT" >&2
  exit 2
fi
MANIFEST="$RUN_ROOT/regeneration_manifest.json"
LTX_PID_FILE="$RUN_ROOT/ltx23.pid"
if [[ ! -s "$MANIFEST" || ! -s "$LTX_PID_FILE" ]]; then
  echo "Manifest or LTX PID file is missing under $RUN_ROOT" >&2
  exit 1
fi

verify_model() {
  local model="$1"
  python agents/code/verify_remaining_stale_regeneration_20260726.py \
    --manifest "$MANIFEST" \
    --video-model "$model"
}

ltx_pid="$(cat "$LTX_PID_FILE")"
echo "[sequence] waiting for LTX pid=$ltx_pid"
while kill -0 "$ltx_pid" 2>/dev/null; do
  sleep 30
done
if [[ ! -s "$RUN_ROOT/LTX23_COMPLETED" ]]; then
  echo "LTX exited without a completion marker" >&2
  exit 1
fi
verify_model ltx23

for model in ovi magi nava; do
  echo "[sequence] starting model=$model"
  bash scripts/run_remaining_stale_regeneration_20260726.sh \
    --run-root "$RUN_ROOT" \
    --model "$model"
  verify_model "$model"
done

python agents/code/verify_remaining_stale_regeneration_20260726.py \
  --manifest "$MANIFEST" \
  --output "$RUN_ROOT/regeneration_receipt.json"
printf 'completed_at_utc=%s\nvideos=240\nstatus=verified\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  >"$RUN_ROOT/ALL_MEDIA_VERIFIED"
echo "[sequence] all 240 remaining videos verified"
