#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${SESSION:-havabench_seedance_frozen80_then_mova}"
RUN_ROOT="${RUN_ROOT:-$ROOT/outputs/frozen_subset_routes_20260729/20260729_seedance20_frozen80}"
INPUT_ROOT="$ROOT/outputs/closed_api_evaluation_20260728/model_specific80_inputs/seedance20_standard"
WAN_RUN="$ROOT/outputs/frozen_subset_routes_20260729/20260729_wan27_frozen80"

cd "$ROOT"
mkdir -p "$RUN_ROOT/logs"

count="$(
  find -L "$INPUT_ROOT/video_root/seedance20_standard" \
    -type f -name '*.mp4' -size +1024c | wc -l
)"
if [[ "$count" != "80" ]]; then
  echo "Seedance media gate failed: expected 80, found $count." >&2
  exit 2
fi
if [[ ! -f "$WAN_RUN/COMPLETED" ]]; then
  echo "Wan frozen subset prerequisite is incomplete." >&2
  exit 3
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Session already exists: $SESSION" >&2
  exit 4
fi

command=$(cat <<EOF
set -o pipefail
cd $(printf %q "$ROOT")
CONTINUE_MOVA_FULL=1 \
MOVA_RUN=$(printf %q "$WAN_RUN") \
MODEL=seedance20_standard \
MODEL_LABEL=$(printf %q "Seedance 2.0") \
INPUT_ROOT=$(printf %q "$INPUT_ROOT") \
RUN_STAMP=20260729_seedance20_frozen80 \
RUN_ROOT=$(printf %q "$RUN_ROOT") \
PAPER_REQUIRE=$(printf %q "mova wan27 seedance20_standard") \
bash scripts/run_wan_frozen80_after_mova_20260729.sh \
  >$(printf %q "$RUN_ROOT/logs/driver.log") 2>&1
status=\$?
printf '%s\n' "\$status" >$(printf %q "$RUN_ROOT/driver.exit")
exit "\$status"
EOF
)
tmux new-session -d -s "$SESSION" "bash -lc $(printf %q "$command")"

echo "session=$SESSION"
echo "run_root=$RUN_ROOT"
