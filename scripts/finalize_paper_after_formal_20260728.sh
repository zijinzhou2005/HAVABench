#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_ROOT="${RUN_ROOT:-outputs/mainline_then_resume_mova_20260728}"
POLL_SEC="${POLL_SEC:-60}"
FAILURE_STATUS_FILE="${FAILURE_STATUS_FILE:-$RUN_ROOT/exit_code}"

mkdir -p "$RUN_ROOT/logs"
rm -f "$RUN_ROOT/PAPER_ARTIFACTS_BUILT" "$RUN_ROOT/paper_finalize_exit_code"

status=0
finish() {
  status=$?
  printf '%s\n' "$status" >"$RUN_ROOT/paper_finalize_exit_code"
}
trap finish EXIT

while [[ ! -f "$RUN_ROOT/FORMAL_EVALUATION_COMPLETED" ]]; do
  if [[ -s "$FAILURE_STATUS_FILE" && "$(<"$FAILURE_STATUS_FILE")" != "0" ]]; then
    echo "Formal-evaluation pipeline failed before completion." >&2
    exit 3
  fi
  sleep "$POLL_SEC"
done

python paper/aaai2027/scripts/update_formal_results_narrative_20260728.py
PYTHONPATH=paper/aaai2027/scripts python - <<'PY'
from build_paper_figures import (
    build_autoresearch,
    build_model_profile_radar,
    build_supplement_failure_figures,
)

build_model_profile_radar()
build_autoresearch()
build_supplement_failure_figures()
PY
bash paper/aaai2027/build.sh >"$RUN_ROOT/logs/build_paper.log" 2>&1
cp paper/aaai2027/build/main.pdf HAVABench_AAAI2027.pdf
cp paper/aaai2027/build/supplement.pdf HAVABench_AAAI2027_supplement.pdf
touch "$RUN_ROOT/PAPER_ARTIFACTS_BUILT"
