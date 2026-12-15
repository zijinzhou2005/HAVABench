#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_STAMP="${RUN_STAMP:-}"
previous_arg=""
for arg in "$@"; do
  if [[ "$previous_arg" == "--run-stamp" ]]; then
    RUN_STAMP="$arg"
    break
  fi
  previous_arg="$arg"
done
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
CANARY_ROOT="${CANARY_ROOT:-paper/aaai2027/artifacts/evaluator_paired_canary_20260724}"
EXPECTED_MANIFEST="${EXPECTED_MANIFEST:-$CANARY_ROOT/paired_ready_72.csv}"
PIPELINE_ROOT="${PIPELINE_ROOT:-outputs/evaluator_paired_canary_pipeline_20260724/$RUN_STAMP}"

export RUN_STAMP
export CANARY_ROOT
export EXPECTED_MANIFEST
export PIPELINE_ROOT

exec bash scripts/run_frozen_evaluator_canary_pipeline_20260724.sh "$@"
