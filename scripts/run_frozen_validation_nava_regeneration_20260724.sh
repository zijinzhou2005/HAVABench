#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_ROOT="${RUN_ROOT:-outputs/frozen_validation_regeneration_20260724/20260723_2336}"
FREEZE_ROOT="${FREEZE_ROOT:-paper/aaai2027/artifacts/prompt_freeze_20260724}"
CONTROLLER_PYTHON="${CONTROLLER_PYTHON:-python3}"
NAVA_PYTHON="${NAVA_PYTHON:-python3}"
METRIC=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root)
      RUN_ROOT="$2"
      shift 2
      ;;
    --metric)
      METRIC="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 --metric at3|v3 [--run-root PATH] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "$METRIC" in
  at3)
    DIMENSION=AT
    METRIC_NAME=AT3_Contextual_Speech_Appropriateness
    SEED_VALUE=7000
    ;;
  v3)
    DIMENSION=V
    METRIC_NAME=V3_Motion_Continuity
    SEED_VALUE=8000
    ;;
  *)
    echo "--metric must be at3 or v3" >&2
    exit 2
    ;;
esac

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

if [[ ! -s "$RUN_ROOT/regeneration_manifest.json" ]]; then
  echo "Prepared regeneration manifest is missing under $RUN_ROOT" >&2
  exit 1
fi
if [[ ! -x "$CONTROLLER_PYTHON" || ! -x "$NAVA_PYTHON" ]]; then
  echo "Required NAVA Python executable is unavailable" >&2
  exit 1
fi
if (( DRY_RUN == 0 )); then
  gpu_count="$(nvidia-smi -L | wc -l)"
  if (( gpu_count < 8 )); then
    echo "Eight visible GPUs are required; found $gpu_count" >&2
    exit 1
  fi
fi

LOG_ROOT="$RUN_ROOT/logs/nava"
mkdir -p "$LOG_ROOT"
command=(
  env
  PYTHON="$CONTROLLER_PYTHON"
  NAVA_PYTHON_BIN="$NAVA_PYTHON"
  PROMPT_JSON="$FREEZE_ROOT/data/prompts/$DIMENSION/$METRIC_NAME.json"
  OUTPUT_ROOT=data/videos/nava
  IDS=2,18,37
  OVERWRITE=1
  PARALLEL_MODE=ddp
  NPROC_PER_NODE=8
  MASTER_PORT=29507
  SEED="$SEED_VALUE"
  bash scripts/generate_videos_nava.sh
)

echo "[regenerate] model=nava metric=$METRIC_NAME videos=3"
if (( DRY_RUN == 1 )); then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

"${command[@]}" \
  >"$LOG_ROOT/$METRIC.stdout.log" \
  2>"$LOG_ROOT/$METRIC.stderr.log"
printf 'completed_at_utc=%s\nmodel=nava\nmetric=%s\nvideos=3\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  "$METRIC_NAME" \
  >"$RUN_ROOT/NAVA_${METRIC^^}_COMPLETED"
echo "[regenerate] NAVA $METRIC batch completed"
