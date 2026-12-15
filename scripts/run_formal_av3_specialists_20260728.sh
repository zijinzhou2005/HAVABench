#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/formal_av3_specialists_20260728/$(date -u +%Y%m%d_%H%M%S)}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
VIDEO_MODELS=(ltx23 magi nava ovi)

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

mkdir -p "$OUTPUT_ROOT/logs"
pids=()
for video_model in "${VIDEO_MODELS[@]}"; do
  "$PYTHON_BIN" src/evaluate.py \
    --prompt-root data/prompts \
    --video-root data/videos \
    --image-root data/image \
    --video-model-name "$video_model" \
    --output-root "$OUTPUT_ROOT" \
    --run-name "formal_av3_${video_model}_${RUN_STAMP}" \
    --target AV3_Action_Sync \
    --strict-missing-video \
    --run-expert \
    --no-run-mllm \
    --no-auto-download-experts \
    --av3-event-clap-device cpu \
    >"$OUTPUT_ROOT/logs/${video_model}.log" 2>&1 &
  pids+=("$!")
done

failures=0
for pid in "${pids[@]}"; do
  wait "$pid" || failures=$((failures + 1))
done
if (( failures > 0 )); then
  echo "Formal AV3 specialist evaluation failed in $failures process(es)." >&2
  exit 1
fi

touch "$OUTPUT_ROOT/COMPLETED"
echo "[done] $OUTPUT_ROOT"
