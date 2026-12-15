#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GENERATION_ROOT="${GENERATION_ROOT:-outputs/mova_generation_20260727/selected280}"
GENERATION_EXIT="${GENERATION_EXIT:-$GENERATION_ROOT/selected280_client.exit}"
RUN_STAMP="${RUN_STAMP:-20260729_mova_frozen280}"
RUN_ROOT="${RUN_ROOT:-outputs/frozen_subset_routes_20260729/$RUN_STAMP}"
POLL_SEC="${POLL_SEC:-30}"

mkdir -p "$RUN_ROOT/logs"
printf '%s\n' "$$" >"$RUN_ROOT/watcher.pid"

while [[ ! -f "$GENERATION_EXIT" ]]; do
  sleep "$POLL_SEC"
done
status="$(cat "$GENERATION_EXIT")"
if [[ "$status" != "0" ]]; then
  echo "MOVA selected-280 generation failed with exit=$status" >&2
  exit 20
fi

.venv-qwen35-20260728/bin/python \
  agents/code/build_mova_selected_eval_inputs_20260729.py \
  --selection \
    paper/aaai2027/artifacts/mova_selected280_20260727/selection_280.csv \
  --video-model mova720_selected280 \
  --video-root data/videos \
  --output-root "$GENERATION_ROOT/eval_inputs" \
  >"$RUN_ROOT/logs/build_eval_inputs.log" 2>&1

SKIP_GENERATION_WAIT=1 \
SERVER_SESSION=havabench_mova_full1328_server \
RUN_STAMP="$RUN_STAMP" \
RUN_ROOT="$RUN_ROOT" \
bash scripts/run_mova_frozen_subset_after_selected280_20260729.sh \
  >"$RUN_ROOT/logs/driver.log" 2>&1

touch "$RUN_ROOT/COMPLETED"
echo "[done] MOVA selected-280 generation and frozen evaluation"
