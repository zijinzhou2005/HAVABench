#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_ROOT="${RUN_ROOT:-outputs/mainline_then_resume_mova_20260728}"
FORMAL_STAMP="${FORMAL_STAMP:-20260728_frozen_routes_retry1}"

mkdir -p "$RUN_ROOT/logs"
rm -f \
  "$RUN_ROOT/FORMAL_EVALUATION_COMPLETED" \
  "$RUN_ROOT/MOVA_RESUMED" \
  "$RUN_ROOT/resume_exit_code"

status=0
finish() {
  status=$?
  printf '%s\n' "$status" >"$RUN_ROOT/resume_exit_code"
}
trap finish EXIT

env \
  SKIP_GENERATION_WAIT=1 \
  RUN_STAMP="$FORMAL_STAMP" \
  bash scripts/run_post_regeneration_formal_eval_20260728.sh \
  >"$RUN_ROOT/logs/formal_evaluation_retry1.log" 2>&1
touch "$RUN_ROOT/FORMAL_EVALUATION_COMPLETED"

bash scripts/start_mova_selected280_remote.sh \
  >"$RUN_ROOT/logs/mova_resume.log" 2>&1
touch "$RUN_ROOT/MOVA_RESUMED"
