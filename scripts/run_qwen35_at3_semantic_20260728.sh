#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv-qwen35-20260728/bin/python}"
ASR_RESULTS="${ASR_RESULTS:?Set ASR_RESULTS to qwen3_asr_formal/all_results.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/qwen35_at3_semantic_20260728/$(date -u +%Y%m%d_%H%M%S)}"
NUM_SHARDS="${NUM_SHARDS:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-384}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

mkdir -p "$OUTPUT_DIR/logs"
pids=()
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
  CUDA_VISIBLE_DEVICES="$shard" "$PYTHON" \
    agents/code/run_qwen35_at3_semantic_20260728.py \
    --device cuda:0 \
    --asr-results "$ASR_RESULTS" \
    --num-shards "$NUM_SHARDS" \
    --shard-index "$shard" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --output-dir "$OUTPUT_DIR" \
    "$@" \
    >"$OUTPUT_DIR/logs/shard_${shard}.log" 2>&1 &
  pids+=("$!")
done

failures=0
for pid in "${pids[@]}"; do
  wait "$pid" || failures=$((failures + 1))
done
if (( failures > 0 )); then
  echo "Qwen3.5 AT3 semantic evaluation failed in $failures shard(s)." >&2
  exit 1
fi

"$PYTHON" - "$OUTPUT_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("shard_*/results.json")):
    rows.extend(json.loads(path.read_text(encoding="utf-8")))
(root / "all_results.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
summary = {
    "records": len(rows),
    "ok": sum(row.get("status") == "ok" for row in rows),
    "error": sum(row.get("status") != "ok" for row in rows),
    "route_results": sum(
        isinstance(row.get("metric_route_result"), dict) for row in rows
    ),
}
(root / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(json.dumps(summary))
PY
