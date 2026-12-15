#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${SESSION:-havabench_mova_transition_after238}"
RUN_ROOT="$ROOT/outputs/mova_generation_20260729/transition_after_238"

cd "$ROOT"
mkdir -p "$RUN_ROOT"
rm -f "$RUN_ROOT/transition.exit"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session=$SESSION"
  echo "status=already_running"
  exit 0
fi

command=$(cat <<EOF
set -o pipefail
cd $(printf %q "$ROOT")
bash scripts/transition_mova_to_frozen_eval_after_238_20260729.sh \
  >$(printf %q "$RUN_ROOT/transition.log") 2>&1
status=\$?
printf '%s\n' "\$status" >$(printf %q "$RUN_ROOT/transition.exit")
exit "\$status"
EOF
)
tmux new-session -d -s "$SESSION" "bash -lc $(printf %q "$command")"

echo "session=$SESSION"
echo "status=started"
echo "log=$RUN_ROOT/transition.log"
