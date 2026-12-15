#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# shellcheck source=gemini_env.sh
source "$ROOT/scripts/gemini_env.sh"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PROMPT_ROOT_BASE="${PROMPT_ROOT_BASE:-paper/aaai2027/artifacts/human_gold_media_20260724/evaluator_prompt_roots/validation}"
DEFAULT_GEMINI_VIDEO_ROOT="outputs/_media_cache/gemini_validation_20260724/video_root"
if [[ -d "$DEFAULT_GEMINI_VIDEO_ROOT" ]]; then
  VIDEO_ROOT="${VIDEO_ROOT:-$DEFAULT_GEMINI_VIDEO_ROOT}"
else
  VIDEO_ROOT="${VIDEO_ROOT:-data/videos}"
fi
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/evaluator_human_validation_gemini_20260724}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23,magi,nava,ovi}"
TARGET="${TARGET:-all}"
GEMINI_BASE_URL="${GEMINI_BASE_URL:-http://35.220.164.252:3888}"
GEMINI_MLLM_MODEL="${GEMINI_MLLM_MODEL:-gemini-3.5-flash}"
if [[ -z "${GEMINI_ENDPOINT_PATH:-}" ]]; then
  GEMINI_ENDPOINT_PATH='/v1beta/models/{model}:generateContent'
fi
MLLM_WORKERS="${MLLM_WORKERS:-2}"
MLLM_VIDEO_NUM_FRAMES="${MLLM_VIDEO_NUM_FRAMES:-64}"
MLLM_MAX_TOKENS="${MLLM_MAX_TOKENS:-4096}"
MLLM_TIMEOUT_SEC="${MLLM_TIMEOUT_SEC:-600}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
IDS=""
LIMIT=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  GEMINI_CONFIG_FILE=agents/local/gemini_flash_config.txt \
    bash scripts/run_gemini_validation_20260724.sh [options]

Runs Gemini only on the frozen 240-row validation split. The sealed test split
is never read. A/AT receive extracted audio only, V/VT receive muted video, and
AV/AVT receive muted video plus separately extracted audio.

Options:
  --video-models CSV   Subset of ltx23,magi,nava,ovi.
  --target TARGET      Metric/dimension selector. Default: all.
  --ids IDS            Optional numeric sample IDs/ranges.
  --limit N            Optional per-generator limit after filtering.
  --output-root PATH
  --run-stamp VALUE
  --workers N          Default: 2.
  --dry-run
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --video-models)
      VIDEO_MODELS="$2"; shift 2
      ;;
    --target)
      TARGET="$2"; shift 2
      ;;
    --ids)
      IDS="$2"; shift 2
      ;;
    --limit)
      LIMIT="$2"; shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"; shift 2
      ;;
    --run-stamp)
      RUN_STAMP="$2"; shift 2
      ;;
    --workers)
      MLLM_WORKERS="$2"; shift 2
      ;;
    --dry-run)
      DRY_RUN=1; shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="*"
export no_proxy="$NO_PROXY"
export PYTHONUNBUFFERED=1

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "Missing GEMINI_API_KEY. Set GEMINI_CONFIG_FILE to the ignored local key file." >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable is unavailable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -d "$PROMPT_ROOT_BASE" ]]; then
  echo "Frozen validation prompt root is unavailable: $PROMPT_ROOT_BASE" >&2
  exit 1
fi

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

IFS=',' read -r -a MODEL_ARRAY <<< "$VIDEO_MODELS"
for video_model in "${MODEL_ARRAY[@]}"; do
  case "$video_model" in
    ltx23|magi|nava|ovi) ;;
    *)
      echo "Unsupported video model: $video_model" >&2
      exit 2
      ;;
  esac

  prompt_root="$PROMPT_ROOT_BASE/$video_model"
  if [[ ! -d "$prompt_root" ]]; then
    echo "Missing frozen prompt root: $prompt_root" >&2
    exit 1
  fi

  args=(
    "$PYTHON_BIN" src/evaluate.py
    --prompt-root "$prompt_root"
    --video-root "$VIDEO_ROOT"
    --image-root "$IMAGE_ROOT"
    --video-model-name "$video_model"
    --output-root "$OUTPUT_ROOT"
    --target "$TARGET"
    --run-mllm
    --no-run-expert
    --mllm-base-url "$GEMINI_BASE_URL"
    --mllm-model "$GEMINI_MLLM_MODEL"
    --mllm-api-format gemini_native
    --mllm-endpoint-path "$GEMINI_ENDPOINT_PATH"
    --mllm-workers "$MLLM_WORKERS"
    --mllm-timeout-sec "$MLLM_TIMEOUT_SEC"
    --mllm-max-tokens "$MLLM_MAX_TOKENS"
    --mllm-temperature 0
    --mllm-video-num-frames "$MLLM_VIDEO_NUM_FRAMES"
    --mllm-retry-unparsed
    --mllm-retry-max-tokens 2048
    --run-name "gemini35_validation_${video_model}_${RUN_STAMP}"
  )
  if [[ -n "$IDS" ]]; then
    args+=(--ids "$IDS")
  fi
  if [[ -n "$LIMIT" ]]; then
    args+=(--limit "$LIMIT")
  fi

  echo "[Gemini Validation] model=$video_model target=$TARGET"
  run_cmd "${args[@]}"
done

if [[ "$DRY_RUN" != "1" ]]; then
  printf 'completed_at_utc=%s\nmodel=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$GEMINI_MLLM_MODEL" \
    >"$OUTPUT_ROOT/COMPLETED"
fi
