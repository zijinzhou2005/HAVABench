#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TARGET_LOG="outputs/mova_generation_20260727/selected280/logs/selected280_client.log"
TARGET_PATTERN="[238/280] VT1_011 generated"
TARGET_VIDEO="data/videos/mova720_selected280/VT/VT1_Subject_Scene_Grounding/VT1_011.mp4"
FROZEN_VIDEO_DIR="data/videos/mova720_selected80"
MOVA_RUN="outputs/frozen_subset_routes_20260729/20260729_mova_frozen80"
WAN_RUN="outputs/frozen_subset_routes_20260729/20260729_wan27_frozen80"
TRANSITION_ROOT="outputs/mova_generation_20260729/transition_after_238"
POLL_SECONDS="${POLL_SECONDS:-10}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-1800}"

OLD_MOVA_WATCHER="havabench_mova_frozen80_after280"
OLD_WAN_WATCHER="havabench_wan_frozen80_after_mova"
SELECTED_CLIENT="havabench_mova_selected280_client"
NEW_MOVA_WATCHER="havabench_mova_frozen80_after238"

mkdir -p "$TRANSITION_ROOT" "$MOVA_RUN/logs" "$WAN_RUN/logs"
printf '%s\n' "$$" >"$TRANSITION_ROOT/transition.pid"

deadline=$((SECONDS + MAX_WAIT_SECONDS))
while ! grep -Fq "$TARGET_PATTERN" "$TARGET_LOG"; do
  if (( SECONDS >= deadline )); then
    echo "Timed out waiting for: $TARGET_PATTERN" >&2
    exit 20
  fi
  if ! tmux has-session -t "$SELECTED_CLIENT" 2>/dev/null; then
    echo "MOVA selected-280 client exited before target completed." >&2
    exit 21
  fi
  sleep "$POLL_SECONDS"
done

if [[ ! -f "$TARGET_VIDEO" ]] || [[ "$(stat -c %s "$TARGET_VIDEO")" -le 1024 ]]; then
  echo "Target completion was logged but media is missing: $TARGET_VIDEO" >&2
  exit 22
fi
touch "$TRANSITION_ROOT/TARGET_238_COMPLETED"

# Stop the old waiters first so an intentional client interrupt is not
# interpreted as a failed generation run.
tmux kill-session -t "$OLD_WAN_WATCHER" 2>/dev/null || true
tmux kill-session -t "$OLD_MOVA_WATCHER" 2>/dev/null || true

if tmux has-session -t "$SELECTED_CLIENT" 2>/dev/null; then
  tmux send-keys -t "$SELECTED_CLIENT" C-c
  for _ in $(seq 1 30); do
    tmux has-session -t "$SELECTED_CLIENT" 2>/dev/null || break
    sleep 1
  done
  tmux kill-session -t "$SELECTED_CLIENT" 2>/dev/null || true
fi
touch "$TRANSITION_ROOT/SELECTED280_CLIENT_STOPPED"

frozen_count="$(
  find -L "$FROZEN_VIDEO_DIR" -type f -name '*.mp4' -size +1024c | wc -l
)"
if [[ "$frozen_count" != "80" ]]; then
  echo "Frozen MOVA media gate failed: expected 80, found $frozen_count." >&2
  exit 23
fi
touch "$TRANSITION_ROOT/FROZEN80_MEDIA_GATE_PASSED"

rm -f "$MOVA_RUN/driver.exit" "$WAN_RUN/driver.exit"
if tmux has-session -t "$NEW_MOVA_WATCHER" 2>/dev/null; then
  echo "New MOVA watcher already exists: $NEW_MOVA_WATCHER" >&2
  exit 24
fi

mova_command=$(cat <<EOF
set -o pipefail
cd $(printf %q "$ROOT")
SKIP_GENERATION_WAIT=1 \
GENERATION_VIDEO_DIR=$(printf %q "$FROZEN_VIDEO_DIR") \
GENERATION_EXPECTED_COUNT=80 \
bash scripts/run_mova_frozen_subset_after_selected280_20260729.sh \
  >$(printf %q "$MOVA_RUN/logs/driver.log") 2>&1
status=\$?
printf '%s\n' "\$status" >$(printf %q "$MOVA_RUN/driver.exit")
exit "\$status"
EOF
)
tmux new-session -d -s "$NEW_MOVA_WATCHER" \
  "bash -lc $(printf %q "$mova_command")"

bash scripts/start_wan_frozen80_after_mova_remote.sh \
  >"$TRANSITION_ROOT/start_wan_watcher.log"

touch "$TRANSITION_ROOT/COMPLETED"
echo "[transitioned] MOVA generation -> frozen evaluation after item 238"
