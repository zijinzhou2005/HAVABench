#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PROMPT_ROOT="${PROMPT_ROOT:-paper/aaai2027/artifacts/prompt_freeze_20260724/data/prompts}"
VIDEO_ROOT="${VIDEO_ROOT:-data/videos}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
OUTPUT_ROOT="${OUTPUT_ROOT:-paper/aaai2027/artifacts/prompt_correction_regeneration_20260725/evaluation/qwen_changed}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23,ovi}"
QWEN_MODEL="${QWEN_MODEL:-qwen3-omni-30b-a3b-thinking}"
BASE_PORT="${BASE_PORT:-8901}"
ENDPOINT_COUNT="${ENDPOINT_COUNT:-8}"
RUN_STAMP="${RUN_STAMP:-20260725}"

metrics=(
  A1_Speech_Naturalness
  AV3_Action_Sync
  AVT1_In_Video_Text_Consistency
  AVT2_Format_Fidelity
)
ids=(42 59 2 55)

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

mkdir -p "$OUTPUT_ROOT/logs"
IFS=',' read -r -a model_array <<< "$VIDEO_MODELS"

pids=()
labels=()
job_index=0
for video_model in "${model_array[@]}"; do
  for metric_index in 0 1 2 3; do
    metric="${metrics[$metric_index]}"
    id="${ids[$metric_index]}"
    endpoint_index=$((job_index % ENDPOINT_COUNT))
    port=$((BASE_PORT + endpoint_index))
    label="${video_model}_${metric}_${id}"
    run_name="prompt_correction_${label}_${RUN_STAMP}"
    log_path="$OUTPUT_ROOT/logs/${label}.log"

    "$PYTHON_BIN" src/evaluate.py \
      --prompt-root "$PROMPT_ROOT" \
      --video-root "$VIDEO_ROOT" \
      --image-root "$IMAGE_ROOT" \
      --video-model-name "$video_model" \
      --output-root "$OUTPUT_ROOT/results" \
      --run-name "$run_name" \
      --target "$metric" \
      --ids "$id" \
      --strict-missing-video \
      --run-mllm \
      --no-run-expert \
      --mllm-base-url "http://127.0.0.1:$port" \
      --mllm-model "$QWEN_MODEL" \
      --mllm-api-format openai_chat \
      --mllm-workers 1 \
      --mllm-video-num-frames 128 \
      --mllm-max-tokens 4096 \
      --mllm-timeout-sec 600 \
      --mllm-temperature 0 \
      --mllm-chat-template-kwargs '{"enable_thinking": false}' \
      --mllm-retry-unparsed \
      --mllm-retry-max-tokens 1024 \
      --mllm-retry-chat-template-kwargs '{"enable_thinking": false}' \
      --no-auto-download-experts \
      >"$log_path" 2>&1 &
    pids+=("$!")
    labels+=("$label")
    job_index=$((job_index + 1))
  done
done

status=0
for index in "${!pids[@]}"; do
  if wait "${pids[$index]}"; then
    echo "[Qwen correction eval] completed ${labels[$index]}"
  else
    echo "[Qwen correction eval] failed ${labels[$index]}" >&2
    status=1
  fi
done
exit "$status"
