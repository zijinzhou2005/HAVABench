#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_ROOT="${RUN_ROOT:-outputs/frozen_validation_regeneration_20260724/20260723_2336}"
FREEZE_ROOT="${FREEZE_ROOT:-paper/aaai2027/artifacts/prompt_freeze_20260724}"
LTX_PYTHON="${LTX_PYTHON:-$ROOT/videogen/LTX-2/.venv/bin/python}"
OVI_PYTHON="${OVI_PYTHON:-python3}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_frozen_validation_ltx_ovi_regeneration_20260724.sh [options]

Regenerates the eight remaining frozen validation videos for LTX-Video 2.3
and Ovi on GPUs 0-7. The stale files must already be archived by
prepare_frozen_validation_regeneration_20260724.py.

Options:
  --run-root PATH
  --dry-run
EOF
}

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
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

MANIFEST="$RUN_ROOT/regeneration_manifest.json"
if [[ ! -s "$MANIFEST" ]]; then
  echo "Prepared regeneration manifest is missing: $MANIFEST" >&2
  exit 1
fi
if [[ ! -x "$LTX_PYTHON" || ! -x "$OVI_PYTHON" ]]; then
  echo "Required LTX/Ovi Python executable is unavailable" >&2
  exit 1
fi
if (( DRY_RUN == 0 )); then
  gpu_count="$(nvidia-smi -L | wc -l)"
  if (( gpu_count < 8 )); then
    echo "Eight visible GPUs are required; found $gpu_count" >&2
    exit 1
  fi
fi

LOG_ROOT="$RUN_ROOT/logs/ltx_ovi"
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

ltx_at=(
  env
  PYTHON="$LTX_PYTHON"
  PROMPT_JSON="$FREEZE_ROOT/data/prompts/AT/AT3_Contextual_Speech_Appropriateness.json"
  OUTPUT_ROOT=data/videos/ltx23
  IDS=18,37
  PARALLEL_WORKERS=2
  GPU_IDS=0,1
  OVERWRITE=1
  SEED=1000
  bash scripts/generate_videos_ltx.sh
)
ltx_v=(
  env
  PYTHON="$LTX_PYTHON"
  PROMPT_JSON="$FREEZE_ROOT/data/prompts/V/V3_Motion_Continuity.json"
  OUTPUT_ROOT=data/videos/ltx23
  IDS=18,37
  PARALLEL_WORKERS=2
  GPU_IDS=2,3
  OVERWRITE=1
  SEED=2000
  bash scripts/generate_videos_ltx.sh
)
ovi_at=(
  env
  PYTHON="$OVI_PYTHON"
  PROMPT_JSON="$FREEZE_ROOT/data/prompts/AT/AT3_Contextual_Speech_Appropriateness.json"
  OUTPUT_ROOT=data/videos/ovi
  IDS=2,37
  PARALLEL_WORKERS=2
  GPU_IDS=4,5
  OVERWRITE=1
  SEED=3000
  bash scripts/generate_videos_ovi.sh
)
ovi_v=(
  env
  PYTHON="$OVI_PYTHON"
  PROMPT_JSON="$FREEZE_ROOT/data/prompts/V/V3_Motion_Continuity.json"
  OUTPUT_ROOT=data/videos/ovi
  IDS=2,37
  PARALLEL_WORKERS=2
  GPU_IDS=6,7
  OVERWRITE=1
  SEED=4000
  bash scripts/generate_videos_ovi.sh
)

pids=()
run_group ltx_at "${ltx_at[@]}" &
pids+=("$!")
run_group ltx_v "${ltx_v[@]}" &
pids+=("$!")
run_group ovi_at "${ovi_at[@]}" &
pids+=("$!")
run_group ovi_v "${ovi_v[@]}" &
pids+=("$!")

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
if (( status != 0 )); then
  echo "One or more LTX/Ovi regeneration groups failed; inspect $LOG_ROOT" >&2
  exit "$status"
fi

if (( DRY_RUN == 0 )); then
  printf 'completed_at_utc=%s\nmodels=ltx23,ovi\nvideos=8\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    >"$RUN_ROOT/LTX_OVI_COMPLETED"
fi
echo "[regenerate] LTX/Ovi batch completed"
