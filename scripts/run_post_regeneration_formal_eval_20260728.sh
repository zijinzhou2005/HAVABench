#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv-qwen35-20260728/bin/python}"
ASR_PYTHON="${ASR_PYTHON:-$ROOT/.venv-qwen3-asr-20260728/bin/python}"
GENERATION_PID_FILE="${GENERATION_PID_FILE:-agents/local/refined_formal_regeneration_20260728/pid}"
GENERATION_LOG="${GENERATION_LOG:-agents/local/refined_formal_regeneration_20260728/run.log}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-outputs/formal_metric_routes_20260728/$RUN_STAMP}"
POLL_SEC="${POLL_SEC:-60}"
SKIP_GENERATION_WAIT="${SKIP_GENERATION_WAIT:-0}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

mkdir -p "$RUN_ROOT/logs"
printf '%s\n' "$$" >"$RUN_ROOT/driver.pid"

if [[ "$SKIP_GENERATION_WAIT" != "1" && "$SKIP_GENERATION_WAIT" != "true" ]]; then
  generation_pid="$(cat "$GENERATION_PID_FILE")"
  echo "[wait] generation_pid=$generation_pid"
  while kill -0 "$generation_pid" 2>/dev/null; do
    sleep "$POLL_SEC"
  done

  if ! grep -q '^ALL_DONE$' "$GENERATION_LOG"; then
    echo "Generation process ended without ALL_DONE." >&2
    tail -200 "$GENERATION_LOG" >&2 || true
    exit 1
  fi
else
  echo "[wait] skipped; enforcing the 320-file receipt gate directly"
fi

"$PYTHON" agents/code/build_prompt_media_regeneration_manifest_20260728.py \
  >"$RUN_ROOT/logs/media_gate.log" 2>&1
"$PYTHON" - <<'PY'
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
print("[media-gate] verified_current=320/320")
PY
touch "$RUN_ROOT/MEDIA_GATE_PASSED"

CANARY_DIR="$RUN_ROOT/qwen35_canary"
NUM_SHARDS=8 \
NUM_FRAMES=12 \
MAX_NEW_TOKENS=512 \
OUTPUT_DIR="$CANARY_DIR" \
bash scripts/run_qwen35_formal_route_evidence_20260728.sh \
  --metrics V1_Visual_Temporal_Consistency \
  --limit 1

"$PYTHON" - "$CANARY_DIR/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert summary["records"] == 8, summary
assert summary["ok"] == 8, summary
assert summary["error"] == 0, summary
assert summary["route_results"] == 8, summary
print("[qwen35-canary] 8/8 passed")
PY
touch "$RUN_ROOT/QWEN35_CANARY_PASSED"

FULL_DIR="$RUN_ROOT/qwen35_formal"
NUM_SHARDS=8 \
NUM_FRAMES=24 \
MAX_NEW_TOKENS=768 \
OUTPUT_DIR="$FULL_DIR" \
bash scripts/run_qwen35_formal_route_evidence_20260728.sh

"$PYTHON" - "$FULL_DIR/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert summary["records"] == 3328, summary
assert summary["error"] == 0, summary
assert summary["route_results"] == 1632, summary
print("[qwen35-full] records=3328 errors=0 direct_routes=1632")
PY
touch "$RUN_ROOT/QWEN35_FORMAL_COMPLETED"

ASR_CANARY_DIR="$RUN_ROOT/qwen3_asr_canary"
NUM_SHARDS=8 \
BATCH_SIZE=1 \
OUTPUT_DIR="$ASR_CANARY_DIR" \
PYTHON="$ASR_PYTHON" \
bash scripts/run_qwen3_asr_formal_evidence_20260728.sh \
  --metrics AT1_Text_Recall \
  --limit 1

"$PYTHON" - "$ASR_CANARY_DIR/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert summary["records"] == 8, summary
assert summary["ok"] == 8, summary
assert summary["error"] == 0, summary
print("[qwen3-asr-canary] 8/8 passed")
PY
touch "$RUN_ROOT/QWEN3_ASR_CANARY_PASSED"

ASR_FULL_DIR="$RUN_ROOT/qwen3_asr_formal"
NUM_SHARDS=8 \
BATCH_SIZE=8 \
OUTPUT_DIR="$ASR_FULL_DIR" \
PYTHON="$ASR_PYTHON" \
bash scripts/run_qwen3_asr_formal_evidence_20260728.sh

"$PYTHON" - "$ASR_FULL_DIR/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert summary["records"] == 3136, summary
assert summary["error"] == 0, summary
print("[qwen3-asr-full] records=3136 errors=0")
PY
touch "$RUN_ROOT/QWEN3_ASR_FORMAL_COMPLETED"

AT3_DIR="$RUN_ROOT/qwen35_at3_semantic"
NUM_SHARDS=8 \
MAX_NEW_TOKENS=384 \
ASR_RESULTS="$ASR_FULL_DIR/all_results.json" \
OUTPUT_DIR="$AT3_DIR" \
bash scripts/run_qwen35_at3_semantic_20260728.sh

"$PYTHON" - "$AT3_DIR/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert summary["records"] == 192, summary
assert summary["ok"] == 192, summary
assert summary["error"] == 0, summary
assert summary["route_results"] == 192, summary
print("[qwen35-at3] records=192 errors=0 routes=192")
PY
touch "$RUN_ROOT/QWEN35_AT3_COMPLETED"

AV_SPECIALIST_DIR="$RUN_ROOT/av1_av2_specialists"
OUTPUT_ROOT="$AV_SPECIALIST_DIR" \
RUN_STAMP="$RUN_STAMP" \
bash scripts/run_formal_av1_av2_specialists_20260728.sh

"$PYTHON" - "$AV_SPECIALIST_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
av1 = list((root / "av1").rglob("all_results.json"))
av2 = list((root / "av2").rglob("all_results.json"))
assert len(av1) == 4, av1
assert len(av2) == 4, av2
assert all(len(json.loads(path.read_text(encoding="utf-8"))) == 60 for path in av1)
assert all(len(json.loads(path.read_text(encoding="utf-8"))) == 48 for path in av2)
print("[av-specialists] AV1=240 AV2=192")
PY
touch "$RUN_ROOT/AV1_AV2_SPECIALISTS_COMPLETED"

AV3_SPECIALIST_DIR="$RUN_ROOT/av3_specialists"
OUTPUT_ROOT="$AV3_SPECIALIST_DIR" \
RUN_STAMP="$RUN_STAMP" \
bash scripts/run_formal_av3_specialists_20260728.sh

"$PYTHON" - "$AV3_SPECIALIST_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
paths = list(root.rglob("all_results.json"))
assert len(paths) == 4, paths
assert all(len(json.loads(path.read_text(encoding="utf-8"))) == 76 for path in paths)
print("[av3-specialists] AV3=304")
PY
touch "$RUN_ROOT/AV3_SPECIALISTS_COMPLETED"

"$PYTHON" src/eval_tools/compile_formal_metric_routes_20260728.py \
  --run-root "$RUN_ROOT" \
  --output-dir "$RUN_ROOT/compiled" \
  >"$RUN_ROOT/logs/compile_formal_routes.log" 2>&1

"$PYTHON" - "$RUN_ROOT/compiled/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert manifest["metrics"] == 20, manifest
assert manifest["prompt_cases"] == 1328, manifest
assert manifest["evaluated_videos"] == 5312, manifest
assert manifest["usable_route_results"] == 5312, manifest
assert manifest["unusable_route_results"] == 0, manifest
print("[formal-compiler] usable_routes=5312/5312")
PY
touch "$RUN_ROOT/FORMAL_ROUTES_COMPILED"

"$PYTHON" paper/aaai2027/scripts/export_formal_metric_routes_20260728.py \
  --run-root "$RUN_ROOT" \
  >"$RUN_ROOT/logs/export_paper_results.log" 2>&1

"$PYTHON" - <<'PY'
import csv
import json
from pathlib import Path

manifest_path = Path(
    "paper/aaai2027/results/"
    "formal_metric_route_results_20x4_20260728_manifest.json"
)
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
assert manifest["metrics"] == 20, manifest
assert manifest["result_cells"] == 80, manifest
assert manifest["videos_evaluated"] == 5312, manifest
csv_path = Path(
    "paper/aaai2027/results/formal_metric_route_results_20x4_20260728.csv"
)
with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 20, len(rows)
print("[paper-export] metrics=20 cells=80 videos=5312")
PY
touch "$RUN_ROOT/PAPER_RESULTS_EXPORTED"

echo "$RUN_ROOT" >outputs/formal_metric_routes_20260728/LATEST
touch "$RUN_ROOT/COMPLETED"
echo "[done] $RUN_ROOT"
