#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_ROOT="${RUN_ROOT:-outputs/mainline_then_resume_mova_20260728}"
NAVA_RUN_ROOT="${NAVA_RUN_ROOT:-outputs/nava_missing26_sharded_20260728}"
OVI_PYTHON="${OVI_PYTHON:-python3}"
FORMAL_STAMP="${FORMAL_STAMP:-20260728_frozen_routes}"
POLL_SEC="${POLL_SEC:-30}"

mkdir -p "$RUN_ROOT/logs"
rm -f \
  "$RUN_ROOT/exit_code" \
  "$RUN_ROOT/NAVA_COMPLETED" \
  "$RUN_ROOT/OVI_COMPLETED" \
  "$RUN_ROOT/MEDIA_GATE_PASSED" \
  "$RUN_ROOT/FORMAL_EVALUATION_COMPLETED" \
  "$RUN_ROOT/MOVA_RESUMED"
printf '%s\n' "$$" >"$RUN_ROOT/driver.pid"

status=0
finish() {
  status=$?
  printf '%s\n' "$status" >"$RUN_ROOT/exit_code"
}
trap finish EXIT

while tmux has-session -t havabench_nava_missing_driver 2>/dev/null; do
  sleep "$POLL_SEC"
done
if [[ ! -s "$NAVA_RUN_ROOT/exit_code" || "$(<"$NAVA_RUN_ROOT/exit_code")" != "0" ]]; then
  echo "NAVA missing-media run failed." >&2
  exit 3
fi
touch "$RUN_ROOT/NAVA_COMPLETED"

env \
  PYTHON="$OVI_PYTHON" \
  PARALLEL_WORKERS=8 \
  GPU_IDS=0,1,2,3,4,5,6,7 \
  OVERWRITE=1 \
  bash scripts/regenerate_refined_formal_media_20260728.sh ovi \
  >"$RUN_ROOT/logs/ovi_refined80.log" 2>&1
touch "$RUN_ROOT/OVI_COMPLETED"

"$OVI_PYTHON" agents/code/build_prompt_media_regeneration_manifest_20260728.py \
  >"$RUN_ROOT/logs/media_gate.log" 2>&1
"$OVI_PYTHON" - <<'PY'
import json
from pathlib import Path

path = Path(
    "paper/aaai2027/artifacts/prompt_refinement_20260728/"
    "formal_media_regeneration_manifest.json"
)
payload = json.loads(path.read_text(encoding="utf-8"))
assert payload["expected_media"] == 320, payload
assert payload["regeneration_required"] == 0, payload["status_counts"]
assert payload["status_counts"] == {"verified_current": 320}, payload["status_counts"]
PY
touch "$RUN_ROOT/MEDIA_GATE_PASSED"

env \
  SKIP_GENERATION_WAIT=1 \
  RUN_STAMP="$FORMAL_STAMP" \
  bash scripts/run_post_regeneration_formal_eval_20260728.sh \
  >"$RUN_ROOT/logs/formal_evaluation.log" 2>&1
touch "$RUN_ROOT/FORMAL_EVALUATION_COMPLETED"

bash scripts/start_mova_selected280_remote.sh \
  >"$RUN_ROOT/logs/mova_resume.log" 2>&1
touch "$RUN_ROOT/MOVA_RESUMED"
