#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
QWEN_LOCAL_SNAPSHOT="${QWEN_LOCAL_SNAPSHOT:-$ROOT/models/MLLM/modelscope/Qwen3-Omni-30B-A3B-Thinking}"
QWEN_MODEL="${QWEN_MODEL:-qwen3-omni-30b-a3b-thinking}"
PROMPT_ROOT_BASE="${PROMPT_ROOT_BASE:-paper/aaai2027/artifacts/evaluator_development_20260728/human80_model_prompt_roots}"
VIDEO_ROOT="${VIDEO_ROOT:-data/videos}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23,magi,nava,ovi}"
BASE_PORT="${BASE_PORT:-8921}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
RUN_STAMP="${RUN_STAMP:-20260728_human80_ablation}"
RUN_ROOT="${RUN_ROOT:-outputs/evaluator_ablation_20260728/$RUN_STAMP}"
READY_TIMEOUT_SEC="${READY_TIMEOUT_SEC:-1800}"
SERVER_PID=""

WHISPER_BIN="${WHISPER_BIN:-whisper}"
WHISPER_MODEL="${WHISPER_MODEL:-tiny}"
WHISPER_MODEL_DIR="${WHISPER_MODEL_DIR:-$ROOT/models/expert_model/whisper}"
NISQA_REPO_DIR="${NISQA_REPO_DIR:-$ROOT/models/expert_model/nisqa/fe84f0f252abec382b24367d5b22498a7ce34dbb}"
NISQA_MODEL_PATH="${NISQA_MODEL_PATH:-$NISQA_REPO_DIR/weights/nisqa.tar}"
NISQA_TTS_MODEL_PATH="${NISQA_TTS_MODEL_PATH:-$NISQA_REPO_DIR/weights/nisqa_tts.tar}"
A2_CLAP_MODEL_DIR="${A2_CLAP_MODEL_DIR:-$ROOT/models/expert_model/a2_clap}"
AV3_EVENT_CLAP_MODEL_DIR="${AV3_EVENT_CLAP_MODEL_DIR:-$ROOT/models/expert_model/av3_event_clap}"
TESSERACT_BIN="${TESSERACT_BIN:-tesseract}"
TESSDATA_DIR="${TESSDATA_DIR:-/usr/share/tesseract-ocr/5/tessdata}"

BASE_URLS=""
for index in $(seq 0 $((PARALLEL_WORKERS - 1))); do
  [[ -n "$BASE_URLS" ]] && BASE_URLS+=","
  BASE_URLS+="http://127.0.0.1:$((BASE_PORT + index))"
done

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1
export PYTHONUNBUFFERED=1
export TESSDATA_PREFIX="$TESSDATA_DIR"
export PYTHON_BIN
export VLLM_BIN

stop_qwen_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 60); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 2
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_qwen_server EXIT INT TERM

preflight() {
  [[ -x "$PYTHON_BIN" ]] || { echo "Missing HAVABench Python: $PYTHON_BIN" >&2; exit 2; }
  [[ -x "$VLLM_BIN" ]] || { echo "Missing vLLM: $VLLM_BIN" >&2; exit 2; }
  [[ -f "$QWEN_LOCAL_SNAPSHOT/config.json" ]] || { echo "Missing Qwen checkpoint" >&2; exit 2; }
  [[ -f "$PROMPT_ROOT_BASE/manifest.json" ]] || { echo "Missing human-80 prompt roots" >&2; exit 2; }
  [[ "$(nvidia-smi -L | wc -l)" == "8" ]] || { echo "Expected eight visible GPUs" >&2; exit 2; }
  if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')" ]]; then
    echo "GPU processes are still active; refusing to overlap the ablation." >&2
    exit 3
  fi
}

start_qwen_server() {
  mkdir -p "$RUN_ROOT/vllm_logs/workers"
  QWEN_MODEL_VARIANT=thinking \
  MODEL="$QWEN_LOCAL_SNAPSHOT" \
  SERVED_MODEL_NAME="$QWEN_MODEL" \
  PARALLEL_WORKERS="$PARALLEL_WORKERS" \
  GPU_IDS="$GPU_IDS" \
  BASE_PORT="$BASE_PORT" \
  LOG_ROOT="$RUN_ROOT/vllm_logs/workers" \
  PREWARM_PROCESSOR=0 \
  bash scripts/serve_qwen3_omni_vllm.sh \
    >"$RUN_ROOT/vllm_logs/launcher.log" 2>&1 &
  SERVER_PID="$!"
  printf '%s\n' "$SERVER_PID" >"$RUN_ROOT/vllm_logs/launcher.pid"

  local deadline=$((SECONDS + READY_TIMEOUT_SEC))
  while (( SECONDS < deadline )); do
    local healthy=0
    local urls=()
    local url
    IFS=',' read -r -a urls <<<"$BASE_URLS"
    for url in "${urls[@]}"; do
      if curl --noproxy '*' --fail --silent --max-time 5 "$url/v1/models" >/dev/null; then
        healthy=$((healthy + 1))
      fi
    done
    echo "[vLLM] healthy=$healthy/${#urls[@]}"
    if (( healthy == ${#urls[@]} )); then
      return
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      tail -200 "$RUN_ROOT/vllm_logs/launcher.log" >&2 || true
      exit 4
    fi
    sleep 10
  done
  echo "Timed out waiting for Qwen endpoints" >&2
  exit 5
}

common_mllm_args=(
  --video-root "$VIDEO_ROOT"
  --image-root "$IMAGE_ROOT"
  --output-root "$RUN_ROOT"
  --run-mllm
  --mllm-base-urls "$BASE_URLS"
  --mllm-model "$QWEN_MODEL"
  --mllm-workers "$PARALLEL_WORKERS"
  --mllm-video-num-frames 64
  --mllm-max-tokens 4096
  --mllm-timeout-sec 900
  --mllm-chat-template-kwargs '{"enable_thinking": false}'
  --mllm-retry-unparsed
  --mllm-retry-max-tokens 2048
  --no-auto-download-experts
  --target all
)

run_mllm_only() {
  local model="$1"
  "$PYTHON_BIN" src/evaluate.py \
    "${common_mllm_args[@]}" \
    --prompt-root "$PROMPT_ROOT_BASE/$model" \
    --video-model-name "$model" \
    --no-run-expert \
    --run-name "mllm_only_${model}_${RUN_STAMP}"
}

run_evidence_conditioned() {
  local model="$1"
  local args=(
    "${common_mllm_args[@]}"
    --prompt-root "$PROMPT_ROOT_BASE/$model"
    --video-model-name "$model"
    --run-expert
    --mllm-expert-evidence-mode observations
    --run-name "expert_evidence_to_mllm_${model}_${RUN_STAMP}"
    --run-whisper-asr
    --whisper-bin "$WHISPER_BIN"
    --whisper-model "$WHISPER_MODEL"
    --whisper-model-dir "$WHISPER_MODEL_DIR"
    --whisper-device cpu
    --no-run-av1-lipsync-external
    --no-run-av2-active-speaker-external
    --no-run-av2-diarization
    --no-run-av2-voice-binding-external
    --no-run-avt5-ui-semantic-external
  )
  if [[ -f "$NISQA_MODEL_PATH" && -f "$NISQA_TTS_MODEL_PATH" ]]; then
    args+=(
      --run-nisqa
      --nisqa-python-bin "$PYTHON_BIN"
      --nisqa-repo-dir "$NISQA_REPO_DIR"
      --nisqa-quality-model "$NISQA_MODEL_PATH"
      --nisqa-tts-model "$NISQA_TTS_MODEL_PATH"
    )
  else
    args+=(--no-run-nisqa)
  fi
  if [[ -f "$A2_CLAP_MODEL_DIR/config.json" ]]; then
    args+=(--a2-clap-model-dir "$A2_CLAP_MODEL_DIR" --a2-clap-device cpu)
  else
    args+=(--no-run-a2-clap)
  fi
  if [[ ! -f "$AV3_EVENT_CLAP_MODEL_DIR/config.json" ]]; then
    AV3_EVENT_CLAP_MODEL_DIR="$A2_CLAP_MODEL_DIR"
  fi
  if [[ -f "$AV3_EVENT_CLAP_MODEL_DIR/config.json" ]]; then
    args+=(--av3-event-clap-model-dir "$AV3_EVENT_CLAP_MODEL_DIR" --av3-event-clap-device cpu)
  else
    args+=(--no-run-av3-event-clap)
  fi
  if [[ -x "$TESSERACT_BIN" ]]; then
    args+=(
      --visible-text-ocr-engine tesseract
      --visible-text-ocr-bin "$TESSERACT_BIN"
      --visible-text-ocr-langs eng+chi_sim
    )
  else
    args+=(--no-run-visible-text-ocr)
  fi
  "$PYTHON_BIN" src/evaluate.py "${args[@]}"
}

preflight
mkdir -p "$RUN_ROOT"
{
  echo "run_stamp=$RUN_STAMP"
  echo "video_models=$VIDEO_MODELS"
  echo "prompt_root_base=$PROMPT_ROOT_BASE"
  echo "qwen_model=$QWEN_MODEL"
  echo "base_urls=$BASE_URLS"
  echo "human_split=paper/aaai2027/artifacts/evaluator_development_20260728/human_ablation_split_60_20/ablation_split_60_20.csv"
} >"$RUN_ROOT/run_config.txt"

start_qwen_server
IFS=',' read -r -a models <<<"$VIDEO_MODELS"
for model in "${models[@]}"; do
  run_mllm_only "$model"
done
touch "$RUN_ROOT/MLLM_ONLY_COMPLETED"

for model in "${models[@]}"; do
  run_evidence_conditioned "$model"
done
touch "$RUN_ROOT/EVIDENCE_CONDITIONED_COMPLETED"

PYTHONPATH=src "$PYTHON_BIN" \
  agents/code/analyze_human80_evaluator_ablation_20260728.py \
  --run-root "$RUN_ROOT"
touch "$RUN_ROOT/COMPLETED"
echo "[Done] human-80 evaluator ablation: $RUN_ROOT"
