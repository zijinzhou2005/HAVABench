#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CANARY_ROOT="${CANARY_ROOT:-paper/aaai2027/artifacts/evaluator_canary_20260724}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
REGEN_RUN_ROOT="${REGEN_RUN_ROOT:-outputs/frozen_canary_regeneration_20260724/$RUN_STAMP}"
PIPELINE_ROOT="${PIPELINE_ROOT:-outputs/evaluator_canary_pipeline_20260724/$RUN_STAMP}"
DRY_RUN=0
FORCE_REGENERATION=0

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_frozen_validation_canary_end_to_end_20260724.sh [options]

Runs the complete frozen validation canary on one 8-GPU H100/H200 node:
  1. regenerate and verify the four stale AT3/V3 videos when the package has
     only 36 ready rows;
  2. promote the executable canary to 40 rows;
  3. run Qwen3-Omni direct/specialized judging, local experts, and analysis.

Options:
  --run-stamp VALUE
  --force-regeneration
  --dry-run
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --run-stamp)
      RUN_STAMP="$2"
      REGEN_RUN_ROOT="outputs/frozen_canary_regeneration_20260724/$RUN_STAMP"
      PIPELINE_ROOT="outputs/evaluator_canary_pipeline_20260724/$RUN_STAMP"
      shift 2
      ;;
    --force-regeneration)
      FORCE_REGENERATION=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "HAVABench Python executable is unavailable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -f "$CANARY_ROOT/summary.json" ]]; then
  echo "Frozen canary summary is unavailable: $CANARY_ROOT/summary.json" >&2
  exit 1
fi

ready_rows() {
  "$PYTHON_BIN" -c \
    'import json,sys; print(int(json.load(open(sys.argv[1], encoding="utf-8"))["ready_rows"]))' \
    "$CANARY_ROOT/summary.json"
}

current_ready_rows="$(ready_rows)"
case "$current_ready_rows" in
  36|40)
    ;;
  *)
    echo "Expected 36 or 40 ready canary rows, found $current_ready_rows" >&2
    exit 1
    ;;
esac

if [[ "$FORCE_REGENERATION" == "1" || "$current_ready_rows" == "36" ]]; then
  regen_args=(--run-stamp "$RUN_STAMP" --run-root "$REGEN_RUN_ROOT")
  if [[ "$DRY_RUN" == "1" ]]; then
    regen_args+=(--dry-run)
  fi
  bash scripts/run_frozen_canary_regeneration_20260724.sh "${regen_args[@]}"
else
  echo "[end-to-end] canary already has 40 ready rows; regeneration skipped"
fi

if [[ "$DRY_RUN" != "1" ]]; then
  current_ready_rows="$(ready_rows)"
  if [[ "$current_ready_rows" != "40" ]]; then
    echo "Canary promotion failed: expected 40 ready rows, found $current_ready_rows" >&2
    exit 1
  fi
fi

pipeline_args=(--run-stamp "$RUN_STAMP" --pipeline-root "$PIPELINE_ROOT")
if [[ "$DRY_RUN" == "1" ]]; then
  pipeline_args+=(--dry-run)
fi
bash scripts/run_frozen_evaluator_canary_pipeline_20260724.sh "${pipeline_args[@]}"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[end-to-end] dry-run complete current_ready_rows=$(ready_rows) planned_ready_rows=40"
else
  echo "[end-to-end] completed run_stamp=$RUN_STAMP ready_rows=$(ready_rows)"
fi
