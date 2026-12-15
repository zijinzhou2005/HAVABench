#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_ROOT=""
MODEL=""
DRY_RUN=0
FREEZE_ROOT="${FREEZE_ROOT:-paper/aaai2027/artifacts/prompt_freeze_20260724}"
LTX_PYTHON="${LTX_PYTHON:-$ROOT/videogen/LTX-2/.venv/bin/python}"
OVI_PYTHON="${OVI_PYTHON:-python3}"
MAGI_PYTHON="${MAGI_PYTHON:-python3}"
CONTROLLER_PYTHON="${CONTROLLER_PYTHON:-python3}"
NAVA_PYTHON="${NAVA_PYTHON:-python3}"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_remaining_stale_regeneration_20260726.sh \
    --run-root PATH --model ltx23|magi|nava|ovi [--dry-run]

The prepared run root must contain regeneration_manifest.json and
remaining_ids.env. LTX, Magi, and Ovi split AT3/V3 across 6+2 GPUs.
NAVA runs AT3 and V3 sequentially with eight-process DDP.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root)
      RUN_ROOT="$2"
      shift 2
      ;;
    --model)
      MODEL="$2"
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

if [[ -z "$RUN_ROOT" || -z "$MODEL" ]]; then
  usage >&2
  exit 2
fi
case "$MODEL" in
  ltx23|magi|nava|ovi) ;;
  *)
    echo "Unsupported model: $MODEL" >&2
    exit 2
    ;;
esac

MANIFEST="$RUN_ROOT/regeneration_manifest.json"
IDS_ENV="$RUN_ROOT/remaining_ids.env"
if [[ ! -s "$MANIFEST" || ! -s "$IDS_ENV" ]]; then
  echo "Prepared manifest or ID file is missing under $RUN_ROOT" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$IDS_ENV"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

if (( DRY_RUN == 0 )); then
  gpu_count="$(nvidia-smi -L | wc -l)"
  if (( gpu_count < 8 )); then
    echo "Eight visible GPUs are required; found $gpu_count" >&2
    exit 1
  fi
fi

LOG_ROOT="$RUN_ROOT/logs/$MODEL"
mkdir -p "$LOG_ROOT"

run_group() {
  local name="$1"
  shift
  echo "[regenerate] model=$MODEL group=$name"
  if (( DRY_RUN == 1 )); then
    printf '  %q ' "$@"
    printf '\n'
    return 0
  fi
  "$@" >"$LOG_ROOT/$name.stdout.log" 2>"$LOG_ROOT/$name.stderr.log"
}

run_split_model() {
  local wrapper="$1"
  local python_bin="$2"
  local output_root="$3"
  local prompt_field="$4"
  local at3_ids="$5"
  local v3_ids="$6"
  shift 6
  local -a common_extra=("$@")
  local -a at3=(
    env PYTHON="$python_bin"
    PROMPT_JSON="$FREEZE_ROOT/data/prompts/AT/AT3_Contextual_Speech_Appropriateness.json"
    PROMPT_FIELD="$prompt_field" OUTPUT_ROOT="$output_root" IDS="$at3_ids"
    PARALLEL_WORKERS=6 GPU_IDS=0,1,2,3,4,5 MASTER_PORT=6200
    OVERWRITE=1 SEED=11000
    bash "$wrapper" "${common_extra[@]}"
  )
  local -a v3=(
    env PYTHON="$python_bin"
    PROMPT_JSON="$FREEZE_ROOT/data/prompts/V/V3_Motion_Continuity.json"
    PROMPT_FIELD="$prompt_field" OUTPUT_ROOT="$output_root" IDS="$v3_ids"
    PARALLEL_WORKERS=2 GPU_IDS=6,7 MASTER_PORT=6300 OVERWRITE=1 SEED=12000
    bash "$wrapper" "${common_extra[@]}"
  )
  local status=0
  run_group at3 "${at3[@]}" &
  local at3_pid=$!
  run_group v3 "${v3[@]}" &
  local v3_pid=$!
  wait "$at3_pid" || status=1
  wait "$v3_pid" || status=1
  return "$status"
}

case "$MODEL" in
  ltx23)
    run_split_model \
      scripts/generate_videos_ltx.sh "$LTX_PYTHON" data/videos/ltx23 prompt_ltx \
      "$LTX23_AT3_IDS" "$LTX23_V3_IDS"
    ;;
  magi)
    PROFILE=sr_1080p VIDEO_SECONDS=8 \
      run_split_model \
        scripts/generate_videos_davinci.sh "$MAGI_PYTHON" data/videos/magi prompt_magi \
        "$MAGI_AT3_IDS" "$MAGI_V3_IDS"
    ;;
  ovi)
    run_split_model \
      scripts/generate_videos_ovi.sh "$OVI_PYTHON" data/videos/ovi prompt_ovi \
      "$OVI_AT3_IDS" "$OVI_V3_IDS"
    ;;
  nava)
    for metric in at3 v3; do
      if [[ "$metric" == "at3" ]]; then
        dimension=AT
        metric_name=AT3_Contextual_Speech_Appropriateness
        ids="$NAVA_AT3_IDS"
        seed=13000
        port=29507
      else
        dimension=V
        metric_name=V3_Motion_Continuity
        ids="$NAVA_V3_IDS"
        seed=14000
        port=29508
      fi
      command=(
        env PYTHON="$CONTROLLER_PYTHON" NAVA_PYTHON_BIN="$NAVA_PYTHON"
        PROMPT_JSON="$FREEZE_ROOT/data/prompts/$dimension/$metric_name.json"
        PROMPT_FIELD=prompt_ovi OUTPUT_ROOT=data/videos/nava IDS="$ids"
        OVERWRITE=1 PARALLEL_MODE=ddp NPROC_PER_NODE=8
        MASTER_PORT="$port" SEED="$seed"
        bash scripts/generate_videos_nava.sh
      )
      run_group "$metric" "${command[@]}"
    done
    ;;
esac

if (( DRY_RUN == 0 )); then
  printf 'completed_at_utc=%s\nmodel=%s\nvideos=60\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$MODEL" \
    >"$RUN_ROOT/${MODEL^^}_COMPLETED"
fi
echo "[regenerate] model=$MODEL completed"
