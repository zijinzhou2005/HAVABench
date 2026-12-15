#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${SESSION:-havabench_wan_frozen80_after_mova}"
RUN_ROOT="${RUN_ROOT:-$ROOT/outputs/frozen_subset_routes_20260729/20260729_wan27_frozen80}"

cd "$ROOT"
mkdir -p "$RUN_ROOT/logs"
rm -f "$RUN_ROOT/driver.exit"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Session already exists: $SESSION" >&2
  exit 2
fi

command=$(cat <<EOF
set -o pipefail
cd $(printf %q "$ROOT")
bash scripts/run_post_mova_extension_then_continue_20260729.sh \
  >$(printf %q "$RUN_ROOT/logs/driver.log") 2>&1
status=\$?
printf '%s\n' "\$status" >$(printf %q "$RUN_ROOT/driver.exit")
exit "\$status"
EOF
)
tmux new-session -d -s "$SESSION" "bash -lc $(printf %q "$command")"

echo "session=$SESSION"
echo "run_root=$RUN_ROOT"
