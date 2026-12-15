#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FREEZE_ROOT="${FREEZE_ROOT:-paper/aaai2027/artifacts/prompt_freeze_20260724}"
OUTPUT_BASE="${OUTPUT_BASE:-data/videos}"
RUN_ROOT=""
WORKER=""
DRY_RUN=0
ONLY_IDS="${ONLY_IDS:-}"

LTX_PYTHON="${LTX_PYTHON:-$ROOT/videogen/LTX-2/.venv/bin/python}"
OVI_PYTHON="${OVI_PYTHON:-python3}"
MAGI_PYTHON="${MAGI_PYTHON:-python3}"
CONTROLLER_PYTHON="${CONTROLLER_PYTHON:-python3}"
NAVA_PYTHON="${NAVA_PYTHON:-python3}"

usage() {
  echo "Usage: $0 --worker ltx-ovi|ovi|magi|nava --run-root PATH [--dry-run]"
  echo "GPU layout: ltx-ovi=8, ovi=8 (GPUs 4-7), magi=4, nava=8."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --worker)
      WORKER="$2"
      shift 2
      ;;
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

if [[ -z "$RUN_ROOT" || ! -s "$RUN_ROOT/regeneration_manifest.json" ]]; then
  echo "--run-root must contain regeneration_manifest.json" >&2
  exit 2
fi
case "$WORKER" in
  ltx-ovi) REQUIRED_GPUS=8 ;;
  ovi) REQUIRED_GPUS=8 ;;
  magi) REQUIRED_GPUS=4 ;;
  nava) REQUIRED_GPUS=8 ;;
  *)
    echo "--worker must be ltx-ovi, ovi, magi, or nava" >&2
    exit 2
    ;;
esac

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

if (( DRY_RUN == 0 )); then
  gpu_count="$(nvidia-smi -L | wc -l)"
  if (( gpu_count < REQUIRED_GPUS )); then
    echo "$WORKER requires $REQUIRED_GPUS visible GPUs; found $gpu_count" >&2
    exit 1
  fi
fi

LOG_ROOT="$RUN_ROOT/logs/prompt_corrections/$WORKER"
mkdir -p "$LOG_ROOT"

dimensions=(A AV AVT AVT)
metrics=(
  A1_Speech_Naturalness
  AV3_Action_Sync
  AVT1_In_Video_Text_Consistency
  AVT2_Format_Fidelity
)
ids=(42 59 2 55)

run_group() {
  local name="$1"
  shift
  echo "[prompt-correction] worker=$WORKER group=$name"
  if (( DRY_RUN == 1 )); then
    printf '  %q ' "$@"
    printf '\n'
    return 0
  fi
  "$@" >"$LOG_ROOT/$name.stdout.log" 2>"$LOG_ROOT/$name.stderr.log"
}

should_run_id() {
  local id="$1"
  [[ -z "$ONLY_IDS" || ",$ONLY_IDS," == *",$id,"* ]]
}

run_ltx_ovi() {
  local pids=()
  local index dimension metric id gpu seed model
  for index in 0 1 2 3; do
    dimension="${dimensions[$index]}"
    metric="${metrics[$index]}"
    id="${ids[$index]}"
    if ! should_run_id "$id"; then
      echo "[prompt-correction] worker=$WORKER skip id=$id"
      continue
    fi
    gpu="$index"
    seed=$((9100 + index))
    run_group "ltx_${id}" \
      env CUDA_VISIBLE_DEVICES="$gpu" PYTHON="$LTX_PYTHON" \
      PROMPT_JSON="$FREEZE_ROOT/data/prompts/$dimension/$metric.json" \
      OUTPUT_ROOT="$OUTPUT_BASE/ltx23" IDS="$id" PARALLEL_WORKERS=1 \
      OVERWRITE=1 SEED="$seed" bash scripts/generate_videos_ltx.sh &
    pids+=("$!")
  done
  for index in 0 1 2 3; do
    dimension="${dimensions[$index]}"
    metric="${metrics[$index]}"
    id="${ids[$index]}"
    if ! should_run_id "$id"; then
      continue
    fi
    gpu=$((index + 4))
    seed=$((9200 + index))
    run_group "ovi_${id}" \
      env CUDA_VISIBLE_DEVICES="$gpu" PYTHON="$OVI_PYTHON" \
      PROMPT_JSON="$FREEZE_ROOT/data/prompts/$dimension/$metric.json" \
      OUTPUT_ROOT="$OUTPUT_BASE/ovi" IDS="$id" PARALLEL_WORKERS=1 \
      OVERWRITE=1 SEED="$seed" bash scripts/generate_videos_ovi.sh &
    pids+=("$!")
  done
  wait_groups "${pids[@]}"
}

run_ovi() {
  local pids=()
  local index dimension metric id gpu seed
  for index in 0 1 2 3; do
    dimension="${dimensions[$index]}"
    metric="${metrics[$index]}"
    id="${ids[$index]}"
    if ! should_run_id "$id"; then
      echo "[prompt-correction] worker=$WORKER skip id=$id"
      continue
    fi
    gpu=$((index + 4))
    seed=$((9200 + index))
    run_group "ovi_${id}" \
      env CUDA_VISIBLE_DEVICES="$gpu" PYTHON="$OVI_PYTHON" \
      PROMPT_JSON="$FREEZE_ROOT/data/prompts/$dimension/$metric.json" \
      OUTPUT_ROOT="$OUTPUT_BASE/ovi" IDS="$id" PARALLEL_WORKERS=1 \
      OVERWRITE=1 SEED="$seed" bash scripts/generate_videos_ovi.sh &
    pids+=("$!")
  done
  wait_groups "${pids[@]}"
}

run_magi() {
  local pids=()
  local index dimension metric id seed port
  for index in 0 1 2 3; do
    dimension="${dimensions[$index]}"
    metric="${metrics[$index]}"
    id="${ids[$index]}"
    if ! should_run_id "$id"; then
      echo "[prompt-correction] worker=$WORKER skip id=$id"
      continue
    fi
    seed=$((9300 + index))
    port=$((6400 + index))
    run_group "magi_${id}" \
      env CUDA_VISIBLE_DEVICES="$index" PYTHON="$MAGI_PYTHON" \
      PROMPT_JSON="$FREEZE_ROOT/data/prompts/$dimension/$metric.json" \
      OUTPUT_ROOT="$OUTPUT_BASE/magi" IDS="$id" PARALLEL_WORKERS=1 \
      PROFILE=sr_1080p VIDEO_SECONDS=8 MASTER_PORT="$port" OVERWRITE=1 \
      bash scripts/generate_videos_davinci.sh --seed "$seed" &
    pids+=("$!")
  done
  wait_groups "${pids[@]}"
}

run_nava() {
  local index dimension metric id seed port
  for index in 0 1 2 3; do
    dimension="${dimensions[$index]}"
    metric="${metrics[$index]}"
    id="${ids[$index]}"
    if ! should_run_id "$id"; then
      echo "[prompt-correction] worker=$WORKER skip id=$id"
      continue
    fi
    seed=$((9400 + index))
    port=$((29600 + index))
    run_group "nava_${id}" \
      env PYTHON="$CONTROLLER_PYTHON" NAVA_PYTHON_BIN="$NAVA_PYTHON" \
      PROMPT_JSON="$FREEZE_ROOT/data/prompts/$dimension/$metric.json" \
      OUTPUT_ROOT="$OUTPUT_BASE/nava" IDS="$id" OVERWRITE=1 \
      PARALLEL_MODE=ddp NPROC_PER_NODE=8 MASTER_PORT="$port" SEED="$seed" \
      bash scripts/generate_videos_nava.sh
  done
}

wait_groups() {
  local status=0
  local pid
  for pid in "$@"; do
    if ! wait "$pid"; then
      status=1
    fi
  done
  if (( status != 0 )); then
    echo "One or more $WORKER groups failed; inspect $LOG_ROOT" >&2
    return "$status"
  fi
}

case "$WORKER" in
  ltx-ovi) run_ltx_ovi ;;
  ovi) run_ovi ;;
  magi) run_magi ;;
  nava) run_nava ;;
esac

if (( DRY_RUN == 0 )); then
  printf 'completed_at_utc=%s\nworker=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$WORKER" \
    >"$RUN_ROOT/${WORKER^^}_PROMPT_CORRECTIONS_COMPLETED"
fi
echo "[prompt-correction] worker=$WORKER completed"
