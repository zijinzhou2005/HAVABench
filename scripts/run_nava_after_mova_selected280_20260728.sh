#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MOVA_CLIENT_SESSION="${MOVA_CLIENT_SESSION:-havabench_mova_selected280_client}"
MOVA_SERVER_SESSION="${MOVA_SERVER_SESSION:-havabench_mova_selected280_server}"
MOVA_CLIENT_EXIT="${MOVA_CLIENT_EXIT:-outputs/mova_generation_20260727/selected280/selected280_client.exit}"
RUN_ROOT="${RUN_ROOT:-outputs/nava_missing26_sharded_20260728}"

mkdir -p "$RUN_ROOT"
while tmux has-session -t "$MOVA_CLIENT_SESSION" 2>/dev/null; do
  sleep 30
done

if [[ ! -s "$MOVA_CLIENT_EXIT" || "$(<"$MOVA_CLIENT_EXIT")" != "0" ]]; then
  echo "MOVA selected280 did not finish successfully; NAVA was not started." >&2
  printf '3\n' >"$RUN_ROOT/after_mova.exit"
  exit 3
fi

if tmux has-session -t "$MOVA_SERVER_SESSION" 2>/dev/null; then
  tmux send-keys -t "$MOVA_SERVER_SESSION" C-c
  for _ in $(seq 1 24); do
    if ! tmux has-session -t "$MOVA_SERVER_SESSION" 2>/dev/null; then
      break
    fi
    sleep 5
  done
fi
if tmux has-session -t "$MOVA_SERVER_SESSION" 2>/dev/null; then
  tmux kill-session -t "$MOVA_SERVER_SESSION"
fi
sleep 20

set +e
bash scripts/run_nava_missing_sharded_20260728.sh \
  >"$RUN_ROOT/runner.log" 2>&1
status=$?
set -e
printf '%s\n' "$status" >"$RUN_ROOT/after_mova.exit"
exit "$status"
