#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER_URL="http://127.0.0.1:30002"
SERVER_SESSION="havabench_mova_full1328_server"
FULL_CLIENT_SESSION="havabench_mova_full1328_client"
SELECTED_CLIENT_SESSION="havabench_mova_selected280_client"
RUN_ROOT="${ROOT}/outputs/mova_generation_20260727/selected280"
CLIENT_LOG="${RUN_ROOT}/logs/selected280_client.log"
CLIENT_EXIT="${RUN_ROOT}/selected280_client.exit"
PYTHON="python3"

cd "$ROOT"

if ! curl -fsS "$SERVER_URL/health" >/dev/null; then
  echo "Existing MOVA server is not healthy: $SERVER_URL" >&2
  exit 2
fi
if ! tmux has-session -t "$SERVER_SESSION" 2>/dev/null; then
  echo "Existing MOVA server session is missing: $SERVER_SESSION" >&2
  exit 3
fi

if tmux has-session -t "$FULL_CLIENT_SESSION" 2>/dev/null; then
  tmux send-keys -t "$FULL_CLIENT_SESSION" C-c
  for _ in $(seq 1 30); do
    tmux has-session -t "$FULL_CLIENT_SESSION" 2>/dev/null || break
    sleep 1
  done
  tmux kill-session -t "$FULL_CLIENT_SESSION" 2>/dev/null || true
fi
touch outputs/mova_generation_20260729/full1328_continuation/PAUSED_FOR_SELECTED280

if tmux has-session -t "$SELECTED_CLIENT_SESSION" 2>/dev/null; then
  echo "Selected-280 client already exists: $SELECTED_CLIENT_SESSION" >&2
  exit 4
fi

mkdir -p "$RUN_ROOT/logs"
rm -f "$CLIENT_EXIT"
client_cmd=$(cat <<EOF
set -o pipefail
cd $(printf %q "$ROOT")
$(printf %q "$PYTHON") agents/code/run_mova_selected80_via_sglang.py \
  --server $(printf %q "$SERVER_URL") \
  --selection paper/aaai2027/artifacts/mova_selected280_20260727/selection_280.csv \
  --expected-jobs 280 \
  --output-root data/videos/mova720_selected280 \
  --reuse-root data/videos/mova720_selected80 \
  --run-root outputs/mova_generation_20260727/selected280 \
  >>$(printf %q "$CLIENT_LOG") 2>&1
status=\$?
printf '%s\n' "\$status" >$(printf %q "$CLIENT_EXIT")
exit "\$status"
EOF
)
tmux new-session -d -s "$SELECTED_CLIENT_SESSION" \
  "bash -lc $(printf %q "$client_cmd")"

echo "server_session=$SERVER_SESSION"
echo "client_session=$SELECTED_CLIENT_SESSION"
echo "selection=paper/aaai2027/artifacts/mova_selected280_20260727/selection_280.csv"
echo "current_media=$(find -L data/videos/mova720_selected280 -type f -name '*.mp4' -size +1024c | wc -l)"
