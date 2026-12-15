#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
VALIDATION_PIPELINE_ROOT="${VALIDATION_PIPELINE_ROOT:-}"
PAIRED_PIPELINE_ROOT="${PAIRED_PIPELINE_ROOT:-}"
DRY_RUN=0
FORCE_REGENERATION=0

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_frozen_goal_evaluator_end_to_end_20260724.sh [options]

Runs both frozen evaluator gates on one offline 8-GPU H100/H200 node:
  1. regenerate/promote four stale videos and run the 40-row human-validation canary;
  2. run the 72-row same-semantic-prompt LTX/Ovi discrimination canary;
  3. keep direct Qwen, specialized Qwen, expert, and analysis outputs separate.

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

VALIDATION_PIPELINE_ROOT="${VALIDATION_PIPELINE_ROOT:-outputs/evaluator_canary_pipeline_20260724/$RUN_STAMP}"
PAIRED_PIPELINE_ROOT="${PAIRED_PIPELINE_ROOT:-outputs/evaluator_paired_canary_pipeline_20260724/$RUN_STAMP}"

validation_args=(--run-stamp "$RUN_STAMP")
if [[ "$FORCE_REGENERATION" == "1" ]]; then
  validation_args+=(--force-regeneration)
fi
if [[ "$DRY_RUN" == "1" ]]; then
  validation_args+=(--dry-run)
fi

PIPELINE_ROOT="$VALIDATION_PIPELINE_ROOT" \
bash scripts/run_frozen_validation_canary_end_to_end_20260724.sh \
  "${validation_args[@]}"

paired_args=(--run-stamp "$RUN_STAMP" --pipeline-root "$PAIRED_PIPELINE_ROOT")
if [[ "$DRY_RUN" == "1" ]]; then
  paired_args+=(--dry-run)
fi
bash scripts/run_frozen_paired_evaluator_canary_20260724.sh "${paired_args[@]}"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[goal-pipeline] dry-run complete run_stamp=$RUN_STAMP"
else
  echo "[goal-pipeline] completed run_stamp=$RUN_STAMP"
  echo "[goal-pipeline] validation=$VALIDATION_PIPELINE_ROOT"
  echo "[goal-pipeline] paired=$PAIRED_PIPELINE_ROOT"
fi
