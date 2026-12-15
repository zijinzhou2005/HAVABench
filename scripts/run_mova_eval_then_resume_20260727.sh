#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_ROOT="outputs/mova_selected80_evaluation_20260727/20260727_eval_then_resume"
CLIENT_SESSION="havabench_mova_selected280_client"
SERVER_SESSION="havabench_mova_selected280_server"

mkdir -p "$RUN_ROOT"
rm -f "$RUN_ROOT/COMPLETED" "$RUN_ROOT/wrapper.exit"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"

if tmux has-session -t "$CLIENT_SESSION" 2>/dev/null; then
  tmux send-keys -t "$CLIENT_SESSION" C-c
  sleep 3
  tmux kill-session -t "$CLIENT_SESSION" 2>/dev/null || true
fi

set +e
MOVA_SERVER_SESSION="$SERVER_SESSION" \
MOVA_SERVER_EXIT="outputs/mova_generation_20260727/selected280/sglang_server.exit" \
RUN_STAMP="20260727_eval_then_resume" \
RUN_ROOT="$RUN_ROOT" \
bash scripts/run_mova_selected80_eval_after_generation.sh
eval_status=$?
set -e

resume_status=99
if [[ "$eval_status" == "0" ]]; then
  bash scripts/start_mova_selected280_remote.sh
  resume_status=$?
fi

{
  printf 'eval_status=%s\n' "$eval_status"
  printf 'resume_status=%s\n' "$resume_status"
} >"$RUN_ROOT/wrapper.exit"

exit "$eval_status"
