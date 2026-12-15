#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv-qwen35-20260728/bin/python}"
ASR_PYTHON="${ASR_PYTHON:-$ROOT/.venv-qwen3-asr-20260728/bin/python}"
PIPELINE_ROOT="${PIPELINE_ROOT:-outputs/mainline_then_resume_mova_20260728}"
FORMAL_STAMP="${FORMAL_STAMP:-20260728_frozen_routes_retry1}"
FORMAL_ROOT="${FORMAL_ROOT:-outputs/formal_metric_routes_20260728/$FORMAL_STAMP}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

mkdir -p "$PIPELINE_ROOT/logs" "$FORMAL_ROOT/logs"
rm -f \
  "$PIPELINE_ROOT/formal_continuation_exit_code" \
  "$PIPELINE_ROOT/FORMAL_EVALUATION_COMPLETED" \
  "$PIPELINE_ROOT/MOVA_RESUMED"

status=0
finish() {
  status=$?
  printf '%s\n' "$status" >"$PIPELINE_ROOT/formal_continuation_exit_code"
}
trap finish EXIT

QWEN35_DIR="$FORMAL_ROOT/qwen35_formal"
mapfile -t failed_keys < <(
  "$PYTHON" - "$QWEN35_DIR/all_results.json" <<'PY'
import json
import sys
from pathlib import Path

rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for row in rows:
    if row.get("status") != "ok":
        print(f"{row['video_model']}:{row['metric']}:{row['sample_id']}")
PY
)
if (( ${#failed_keys[@]} > 0 )); then
  REPAIR_DIR="$FORMAL_ROOT/qwen35_repair"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
    agents/code/run_qwen35_formal_route_evidence_20260728.py \
    --device cuda:0 \
    --num-shards 1 \
    --shard-index 0 \
    --num-frames 24 \
    --max-new-tokens 1536 \
    --retry-max-new-tokens 2048 \
    --output-dir "$REPAIR_DIR" \
    --record-keys "${failed_keys[@]}" \
    >"$FORMAL_ROOT/logs/qwen35_repair.log" 2>&1
  "$PYTHON" agents/code/repair_qwen35_formal_results_20260728.py \
    --formal-dir "$QWEN35_DIR" \
    --repair-results "$REPAIR_DIR/shard_00/results.json" \
    >"$FORMAL_ROOT/logs/qwen35_repair_merge.log" 2>&1
fi

"$PYTHON" - "$QWEN35_DIR/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert summary["records"] == 3328, summary
assert summary["ok"] == 3328, summary
assert summary["error"] == 0, summary
assert summary["route_results"] == 1632, summary
print("[qwen35-full] records=3328 errors=0 direct_routes=1632")
PY
touch "$FORMAL_ROOT/QWEN35_FORMAL_COMPLETED"

ASR_CANARY_DIR="$FORMAL_ROOT/qwen3_asr_canary"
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
touch "$FORMAL_ROOT/QWEN3_ASR_CANARY_PASSED"

ASR_FULL_DIR="$FORMAL_ROOT/qwen3_asr_formal"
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
touch "$FORMAL_ROOT/QWEN3_ASR_FORMAL_COMPLETED"

AT3_DIR="$FORMAL_ROOT/qwen35_at3_semantic"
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
touch "$FORMAL_ROOT/QWEN35_AT3_COMPLETED"

AV_SPECIALIST_DIR="$FORMAL_ROOT/av1_av2_specialists"
OUTPUT_ROOT="$AV_SPECIALIST_DIR" \
RUN_STAMP="$FORMAL_STAMP" \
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
touch "$FORMAL_ROOT/AV1_AV2_SPECIALISTS_COMPLETED"

AV3_SPECIALIST_DIR="$FORMAL_ROOT/av3_specialists"
OUTPUT_ROOT="$AV3_SPECIALIST_DIR" \
RUN_STAMP="$FORMAL_STAMP" \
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
touch "$FORMAL_ROOT/AV3_SPECIALISTS_COMPLETED"

"$PYTHON" src/eval_tools/compile_formal_metric_routes_20260728.py \
  --run-root "$FORMAL_ROOT" \
  --output-dir "$FORMAL_ROOT/compiled" \
  >"$FORMAL_ROOT/logs/compile_formal_routes.log" 2>&1

"$PYTHON" - "$FORMAL_ROOT/compiled/manifest.json" <<'PY'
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
touch "$FORMAL_ROOT/FORMAL_ROUTES_COMPILED"

"$PYTHON" paper/aaai2027/scripts/export_formal_metric_routes_20260728.py \
  --run-root "$FORMAL_ROOT" \
  >"$FORMAL_ROOT/logs/export_paper_results.log" 2>&1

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
touch "$FORMAL_ROOT/PAPER_RESULTS_EXPORTED"

echo "$FORMAL_ROOT" >outputs/formal_metric_routes_20260728/LATEST
touch "$FORMAL_ROOT/COMPLETED"
touch "$PIPELINE_ROOT/FORMAL_EVALUATION_COMPLETED"

bash scripts/start_mova_selected280_remote.sh \
  >"$PIPELINE_ROOT/logs/mova_resume.log" 2>&1
touch "$PIPELINE_ROOT/MOVA_RESUMED"
echo "[done] $FORMAL_ROOT; MOVA resumed"
