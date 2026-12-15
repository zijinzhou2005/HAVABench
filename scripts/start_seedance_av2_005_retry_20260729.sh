#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${SESSION:-havabench_seedance_av2_005_retry}"
RUN_ROOT="$ROOT/outputs/closed_api_generation_20260728/model_specific80/seedance20_standard_retry"

cd "$ROOT"
mkdir -p "$RUN_ROOT"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session=$SESSION"
  echo "status=already_running"
  exit 0
fi

command=$(cat <<EOF
cd $(printf %q "$ROOT")
bash scripts/retry_seedance_av2_005_until_ready_20260729.sh
EOF
)
tmux new-session -d -s "$SESSION" "bash -lc $(printf %q "$command")"

echo "session=$SESSION"
echo "status=started"
echo "log=$RUN_ROOT/retry.log"
