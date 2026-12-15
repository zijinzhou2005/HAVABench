#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STATE_ROOT="outputs/frozen_subset_routes_20260729"
mkdir -p "$STATE_ROOT"
printf '%s\n' "$$" >"$STATE_ROOT/closed120_remote_driver.pid"

bash scripts/run_closed120_frozen_all_20260729.sh
status=$?
printf '%s\n' "$status" >"$STATE_ROOT/closed120_remote_driver.exit"
exit "$status"
