#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
FREEZE_ROOT="${FREEZE_ROOT:-paper/aaai2027/artifacts/prompt_freeze_20260724}"
CANARY_ROOT="${CANARY_ROOT:-paper/aaai2027/artifacts/evaluator_canary_20260724}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-outputs/frozen_canary_regeneration_20260724/$RUN_STAMP}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
LTX_DIR="${LTX_DIR:-$ROOT/videogen/LTX-2}"
LTX_PYTHON_BIN="${LTX_PYTHON_BIN:-${PYTHON:-$LTX_DIR/.venv/bin/python}}"
OVI_DIR="${OVI_DIR:-$ROOT/videogen/Ovi}"
OVI_PYTHON_BIN="${OVI_PYTHON_BIN:-${PYTHON:-python3}}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_frozen_canary_regeneration_20260724.sh [options]

Regenerates exactly four stale validation-canary videos from the frozen prompts:
  ltx23: AT3_002, V3_002
  ovi:   AT3_018, V3_018

Existing media is archived under RUN_ROOT before generation. On success the
script verifies media/hash/probe invariants and promotes the frozen executable
canary from 36 to 40 rows. It does not change any frozen generation or
evaluation prompt.

Options:
  --run-stamp VALUE
  --run-root PATH
  --gpu-ids CSV       One to four visible GPU ids. Default: 0,1,2,3.
  --dry-run
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --run-stamp)
      RUN_STAMP="$2"
      shift 2
      ;;
    --run-root)
      RUN_ROOT="$2"
      shift 2
      ;;
    --gpu-ids)
      GPU_IDS="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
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

IFS=',' read -r -a GPU_ARRAY <<< "$GPU_IDS"
if (( ${#GPU_ARRAY[@]} < 1 || ${#GPU_ARRAY[@]} > 4 )); then
  echo "--gpu-ids must contain between one and four GPU ids" >&2
  exit 2
fi

TASK_MODELS=(ltx23 ltx23 ovi ovi)
TASK_DIMS=(AT V AT V)
TASK_METRICS=(
  AT3_Contextual_Speech_Appropriateness
  V3_Motion_Continuity
  AT3_Contextual_Speech_Appropriateness
  V3_Motion_Continuity
)
TASK_IDS=(2 2 18 18)
TASK_SAMPLE_IDS=(AT3_002 V3_002 AT3_018 V3_018)

preflight() {
  local required_executable
  for required_executable in \
    "$PYTHON_BIN" \
    "$LTX_PYTHON_BIN" \
    "$OVI_PYTHON_BIN"; do
    if [[ ! -x "$required_executable" ]]; then
      echo "Required Python executable is unavailable: $required_executable" >&2
      exit 1
    fi
  done
  if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    echo "ffmpeg and ffprobe are required for canary regeneration" >&2
    exit 1
  fi

  local required_path
  for required_path in \
    "$LTX_DIR/checkpoints/ltx-2.3-22b-dev.safetensors" \
    "$LTX_DIR/checkpoints/ltx-2.3-22b-distilled-lora-384.safetensors" \
    "$LTX_DIR/checkpoints/ltx-2.3-spatial-upscaler-x2-1.0.safetensors" \
    "$LTX_DIR/checkpoints/gemma/gemma-3-12b-it-qat-q4_0-unquantized/config.json" \
    "$OVI_DIR/ovi/configs/inference/inference_fusion.yaml" \
    "$OVI_DIR/ckpts/Ovi/model_960x960_10s.safetensors" \
    "$OVI_DIR/ckpts/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth" \
    "$OVI_DIR/ckpts/Wan2.2-TI2V-5B/Wan2.2_VAE.pth" \
    "$OVI_DIR/ckpts/MMAudio/ext_weights/v1-16.pth" \
    "$OVI_DIR/ckpts/MMAudio/ext_weights/best_netG.pt"; do
    if [[ ! -f "$required_path" ]]; then
      echo "Required offline generation asset is unavailable: $required_path" >&2
      exit 1
    fi
  done

  local task_index
  for task_index in "${!TASK_MODELS[@]}"; do
    local model="${TASK_MODELS[$task_index]}"
    local dimension="${TASK_DIMS[$task_index]}"
    local metric="${TASK_METRICS[$task_index]}"
    local numeric_id="${TASK_IDS[$task_index]}"
    local sample_id="${TASK_SAMPLE_IDS[$task_index]}"
    local prompt_json="$FREEZE_ROOT/data/prompts/$dimension/$metric.json"
    local source="data/videos/$model/$dimension/$metric/$sample_id.mp4"
    if [[ ! -s "$source" ]]; then
      echo "Stale source media is missing or empty: $source" >&2
      exit 1
    fi
    if [[ "$model" == "ltx23" ]]; then
      DRY_RUN=1 \
      PYTHON="$LTX_PYTHON_BIN" \
      PROMPT_JSON="$prompt_json" \
      OUTPUT_ROOT="data/videos/ltx23" \
      IDS="$numeric_id" \
      PARALLEL_WORKERS=1 \
      GPU_IDS=0 \
      bash scripts/generate_videos_ltx.sh >/dev/null
    else
      DRY_RUN=1 \
      PYTHON="$OVI_PYTHON_BIN" \
      PROMPT_JSON="$prompt_json" \
      OUTPUT_ROOT="data/videos/ovi" \
      IDS="$numeric_id" \
      PARALLEL_WORKERS=1 \
      GPU_IDS=0 \
      bash scripts/generate_videos_ovi.sh >/dev/null
    fi
  done
}

archive_media() {
  local task_index="$1"
  local model="${TASK_MODELS[$task_index]}"
  local dimension="${TASK_DIMS[$task_index]}"
  local metric="${TASK_METRICS[$task_index]}"
  local sample_id="${TASK_SAMPLE_IDS[$task_index]}"
  local relative_path="$dimension/$metric/$sample_id.mp4"
  local source="data/videos/$model/$relative_path"
  local archive="$RUN_ROOT/archive/$model/$relative_path"

  if [[ ! -s "$source" ]]; then
    echo "stale source media is missing or empty: $source" >&2
    return 1
  fi
  mkdir -p "$(dirname "$archive")"
  cp -a "$source" "$archive"
}

run_task() {
  local task_index="$1"
  local gpu_id="$2"
  local model="${TASK_MODELS[$task_index]}"
  local dimension="${TASK_DIMS[$task_index]}"
  local metric="${TASK_METRICS[$task_index]}"
  local numeric_id="${TASK_IDS[$task_index]}"
  local sample_id="${TASK_SAMPLE_IDS[$task_index]}"
  local prompt_json="$FREEZE_ROOT/data/prompts/$dimension/$metric.json"
  local log_dir="$RUN_ROOT/logs/$model/$metric"
  mkdir -p "$log_dir"

  echo "[regenerate] model=$model sample=$sample_id gpu=$gpu_id"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  frozen_prompt=$prompt_json"
    return 0
  fi

  if [[ "$model" == "ltx23" ]]; then
    CUDA_VISIBLE_DEVICES="$gpu_id" \
    PYTHON="$LTX_PYTHON_BIN" \
    PROMPT_JSON="$prompt_json" \
    OUTPUT_ROOT="data/videos/ltx23" \
    IDS="$numeric_id" \
    PARALLEL_WORKERS=1 \
    GPU_IDS=0 \
    OVERWRITE=1 \
    bash scripts/generate_videos_ltx.sh \
      >"$log_dir/$sample_id.stdout.log" \
      2>"$log_dir/$sample_id.stderr.log"
  else
    CUDA_VISIBLE_DEVICES="$gpu_id" \
    PYTHON="$OVI_PYTHON_BIN" \
    PROMPT_JSON="$prompt_json" \
    OUTPUT_ROOT="data/videos/ovi" \
    IDS="$numeric_id" \
    PARALLEL_WORKERS=1 \
    GPU_IDS=0 \
    OVERWRITE=1 \
    bash scripts/generate_videos_ovi.sh \
      >"$log_dir/$sample_id.stdout.log" \
      2>"$log_dir/$sample_id.stderr.log"
  fi
}

preflight
mkdir -p "$RUN_ROOT"
STARTED_AT_EPOCH="$(date +%s.%N)"
printf '%s\n' "$STARTED_AT_EPOCH" >"$RUN_ROOT/started_at_epoch.txt"

if [[ "$DRY_RUN" != "1" ]]; then
  gpu_count="$(nvidia-smi -L | wc -l)"
  for gpu_id in "${GPU_ARRAY[@]}"; do
    if (( gpu_id < 0 || gpu_id >= gpu_count )); then
      echo "GPU id $gpu_id is outside visible range 0..$((gpu_count - 1))" >&2
      exit 2
    fi
  done
  for task_index in "${!TASK_MODELS[@]}"; do
    archive_media "$task_index"
  done
fi

worker_count="${#GPU_ARRAY[@]}"
pids=()
for worker_index in "${!GPU_ARRAY[@]}"; do
  (
    for ((task_index = worker_index; task_index < ${#TASK_MODELS[@]}; task_index += worker_count)); do
      run_task "$task_index" "${GPU_ARRAY[$worker_index]}"
    done
  ) &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
if (( status != 0 )); then
  printf 'generation_failed\n' >"$RUN_ROOT/FAILED"
  echo "one or more regeneration tasks failed; archived media is under $RUN_ROOT/archive" >&2
  exit "$status"
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[regenerate] dry run complete"
  exit 0
fi

RECEIPT="$RUN_ROOT/regeneration_receipt.json"
"$PYTHON_BIN" agents/code/verify_regenerated_canary_media_20260724.py \
  --run-root "$RUN_ROOT" \
  --started-at-epoch "$STARTED_AT_EPOCH" \
  --output "$RECEIPT"

"$PYTHON_BIN" agents/code/build_frozen_qwen_canary_package_20260724.py \
  --freeze-root "$FREEZE_ROOT" \
  --output-root "$CANARY_ROOT" \
  --regeneration-receipt "$RECEIPT"

printf 'completed_at_utc=%s\nreceipt=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  "$RECEIPT" \
  >"$RUN_ROOT/COMPLETED"
echo "[regenerate] completed and promoted canary: $RECEIPT"
