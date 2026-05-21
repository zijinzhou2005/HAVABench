#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f "$ROOT/.env.local" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env.local"
  set +a
fi

PYTHON_BIN="${PYTHON:-python3}"
GEMINI_BASE_URL="${GEMINI_BASE_URL:-https://apicz.boyuerichdata.com/v1}"
GEMINI_MLLM_MODEL="${GEMINI_MLLM_MODEL:-gemini-3.1-pro-preview}"
GEMINI_ENDPOINT_PATH="${GEMINI_ENDPOINT_PATH:-/v1/chat/completions}"
DEFAULT_VIDEO_MODEL_NAME="${DEFAULT_VIDEO_MODEL_NAME:-ltx23}"
DEFAULT_TARGET="${DEFAULT_TARGET:-A1_Speech_Naturalness}"
DEFAULT_WORKERS="${DEFAULT_WORKERS:-1}"
DEFAULT_TIMEOUT_SEC="${DEFAULT_TIMEOUT_SEC:-300}"
DEFAULT_MAX_TOKENS="${DEFAULT_MAX_TOKENS:-2048}"
DEFAULT_TEMPERATURE="${DEFAULT_TEMPERATURE:-0}"
DEFAULT_VIDEO_NUM_FRAMES="${DEFAULT_VIDEO_NUM_FRAMES:-32}"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_gemini_mllm_eval.sh [options] [-- extra evaluate.py args]

Runs HAVABench MLLM evaluation through a Gemini/OpenAI-compatible chat API.
The script loads .env.local and maps GEMINI_API_KEY to MLLM_API_KEY.

Options:
  --video-model-name NAME       Generated video folder under data/videos. Default: ltx23.
  --target TARGET               Metric/dimension selector. Default: A1_Speech_Naturalness.
  --ids IDS                     Sample ids/ranges, e.g. 1 or 1,3-5.
  --limit N                     Evaluate at most N samples.
  --model NAME                  Gemini model name. Default: gemini-3.1-pro-preview.
  --base-url URL                OpenAI-compatible base URL. Default: https://apicz.boyuerichdata.com/v1.
  --endpoint-path PATH          Endpoint path. Default: /v1/chat/completions.
  --workers N                   Concurrent API requests. Default: 1.
  --timeout-sec N               Per-request timeout. Default: 300.
  --max-tokens N                Max generated tokens. Default: 2048.
  --temperature VALUE           Sampling temperature. Default: 0.
  --video-num-frames N          num_frames field for video_url. Default: 32.
  --run-name NAME               Optional output run name.
  --help                        Show this help.

Example smoke test:
  bash scripts/run_gemini_mllm_eval.sh --target A1_Speech_Naturalness --ids 1 --limit 1

For V/AV/VT/AVT targets, the evaluator uploads video data_url content.
For A/AT targets, it extracts audio from the video and uploads audio data_url content.
EOF
}

VIDEO_MODEL_NAME="$DEFAULT_VIDEO_MODEL_NAME"
TARGET="$DEFAULT_TARGET"
IDS=""
LIMIT=""
MODEL="$GEMINI_MLLM_MODEL"
BASE_URL="$GEMINI_BASE_URL"
ENDPOINT_PATH="$GEMINI_ENDPOINT_PATH"
WORKERS="$DEFAULT_WORKERS"
TIMEOUT_SEC="$DEFAULT_TIMEOUT_SEC"
MAX_TOKENS="$DEFAULT_MAX_TOKENS"
TEMPERATURE="$DEFAULT_TEMPERATURE"
VIDEO_NUM_FRAMES="$DEFAULT_VIDEO_NUM_FRAMES"
RUN_NAME=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --video-model-name|--model-name)
      VIDEO_MODEL_NAME="$2"; shift 2 ;;
    --target)
      TARGET="$2"; shift 2 ;;
    --ids)
      IDS="$2"; shift 2 ;;
    --limit)
      LIMIT="$2"; shift 2 ;;
    --model|--mllm-model)
      MODEL="$2"; shift 2 ;;
    --base-url|--mllm-base-url)
      BASE_URL="$2"; shift 2 ;;
    --endpoint-path|--mllm-endpoint-path)
      ENDPOINT_PATH="$2"; shift 2 ;;
    --workers|--mllm-workers)
      WORKERS="$2"; shift 2 ;;
    --timeout-sec|--mllm-timeout-sec)
      TIMEOUT_SEC="$2"; shift 2 ;;
    --max-tokens|--mllm-max-tokens)
      MAX_TOKENS="$2"; shift 2 ;;
    --temperature|--mllm-temperature)
      TEMPERATURE="$2"; shift 2 ;;
    --video-num-frames|--mllm-video-num-frames)
      VIDEO_NUM_FRAMES="$2"; shift 2 ;;
    --run-name)
      RUN_NAME="$2"; shift 2 ;;
    --help|-h)
      usage; exit 0 ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break ;;
    *)
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "${GEMINI_API_KEY:-}" && -z "${MLLM_API_KEY:-}" ]]; then
  echo "Missing API key. Set GEMINI_API_KEY in .env.local or export MLLM_API_KEY." >&2
  exit 2
fi

export MLLM_API_KEY="${MLLM_API_KEY:-$GEMINI_API_KEY}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

args=(
  src/evaluate.py
  --video-model-name "$VIDEO_MODEL_NAME"
  --target "$TARGET"
  --run-mllm
  --no-run-expert
  --mllm-base-url "$BASE_URL"
  --mllm-model "$MODEL"
  --mllm-api-format openai_chat
  --mllm-endpoint-path "$ENDPOINT_PATH"
  --mllm-workers "$WORKERS"
  --mllm-timeout-sec "$TIMEOUT_SEC"
  --mllm-max-tokens "$MAX_TOKENS"
  --mllm-temperature "$TEMPERATURE"
  --mllm-video-num-frames "$VIDEO_NUM_FRAMES"
)

if [[ -n "$IDS" ]]; then
  args+=(--ids "$IDS")
fi
if [[ -n "$LIMIT" ]]; then
  args+=(--limit "$LIMIT")
fi
if [[ -n "$RUN_NAME" ]]; then
  args+=(--run-name "$RUN_NAME")
fi

exec "$PYTHON_BIN" "${args[@]}" "${EXTRA_ARGS[@]}"
