#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_ROOT="${RUN_ROOT:-outputs/frozen_validation_regeneration_20260724/20260723_2336}"
FREEZE_ROOT="${FREEZE_ROOT:-paper/aaai2027/artifacts/prompt_freeze_20260724}"
MAGI_PYTHON="${MAGI_PYTHON:-python3}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root)
      RUN_ROOT="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--run-root PATH] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

if [[ ! -s "$RUN_ROOT/regeneration_manifest.json" ]]; then
  echo "Prepared regeneration manifest is missing under $RUN_ROOT" >&2
  exit 1
fi
if [[ ! -x "$MAGI_PYTHON" ]]; then
  echo "Magi Python executable is unavailable: $MAGI_PYTHON" >&2
  exit 1
fi
if (( DRY_RUN == 0 )); then
  gpu_count="$(nvidia-smi -L | wc -l)"
  if (( gpu_count < 6 )); then
    echo "Six visible GPUs are required; found $gpu_count" >&2
    exit 1
  fi
fi

LOG_ROOT="$RUN_ROOT/logs/magi"
mkdir -p "$LOG_ROOT"

run_group() {
  local name="$1"
  shift
  echo "[regenerate] group=$name"
  if (( DRY_RUN == 1 )); then
    printf '  %q ' "$@"
    printf '\n'
    return 0
  fi
  "$@" >"$LOG_ROOT/$name.stdout.log" 2>"$LOG_ROOT/$name.stderr.log"
}

magi_at=(
  env
  PYTHON="$MAGI_PYTHON"
  PROMPT_JSON="$FREEZE_ROOT/data/prompts/AT/AT3_Contextual_Speech_Appropriateness.json"
  OUTPUT_ROOT=data/videos/magi
  IDS=2,18,37
  PROFILE=sr_1080p
  VIDEO_SECONDS=8
  PARALLEL_WORKERS=3
  GPU_IDS=0,1,2
  MASTER_PORT=6200
  OVERWRITE=1
  bash scripts/generate_videos_davinci.sh
  --seed 5000
)
magi_v=(
  env
  PYTHON="$MAGI_PYTHON"
  PROMPT_JSON="$FREEZE_ROOT/data/prompts/V/V3_Motion_Continuity.json"
  OUTPUT_ROOT=data/videos/magi
  IDS=2,18,37
  PROFILE=sr_1080p
  VIDEO_SECONDS=8
  PARALLEL_WORKERS=3
  GPU_IDS=3,4,5
  MASTER_PORT=6300
  OVERWRITE=1
  bash scripts/generate_videos_davinci.sh
  --seed 6000
)

pids=()
run_group magi_at "${magi_at[@]}" &
pids+=("$!")
run_group magi_v "${magi_v[@]}" &
pids+=("$!")

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
if (( status != 0 )); then
  echo "One or more Magi regeneration groups failed; inspect $LOG_ROOT" >&2
  exit "$status"
fi

if (( DRY_RUN == 0 )); then
  printf 'completed_at_utc=%s\nmodel=magi\nvideos=6\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    >"$RUN_ROOT/MAGI_COMPLETED"
fi
echo "[regenerate] Magi batch completed"
