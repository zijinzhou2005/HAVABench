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
PROMPT_ROOT="${PROMPT_ROOT:-outputs/mova_generation_20260726/selected80/prompt_root}"
VIDEO_MODEL="${VIDEO_MODEL:-mova720_selected80}"
VIDEO_ROOT="${VIDEO_ROOT:-data/videos}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
GENERATION_EXIT="${GENERATION_EXIT:-outputs/mova_generation_20260726/selected80_client.exit}"
MOVA_SERVER_EXIT="${MOVA_SERVER_EXIT:-outputs/mova_generation_20260726/sglang_server.exit}"
MOVA_SERVER_SESSION="${MOVA_SERVER_SESSION:-havabench_mova_sglang_server}"
BASE_PORT="${BASE_PORT:-8921}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-outputs/mova_selected80_evaluation_20260726/$RUN_STAMP}"
GENERATION_POLL_SEC="${GENERATION_POLL_SEC:-30}"
READY_TIMEOUT_SEC="${READY_TIMEOUT_SEC:-1800}"
SKIP_GENERATION_WAIT="${SKIP_GENERATION_WAIT:-0}"
STOP_GENERATION_SERVER="${STOP_GENERATION_SERVER:-1}"
SKIP_RESULT_EXPORT="${SKIP_RESULT_EXPORT:-0}"
MEDIA_EXPECTED_COUNT="${MEDIA_EXPECTED_COUNT:-80}"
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

EXPERT_METRICS=(
  A1_Speech_Naturalness
  A2_Timbre_Correctness
  AT1_Text_Recall
  AT2_Language_Intelligibility
  AV1_Lip_Sync
  AV2_Speaker_Attribution_Turn_Taking
  AV3_Action_Sync
  AVT1_In_Video_Text_Consistency
  AVT5_UI_Screen_Layout_Reconstruction
  V1_Visual_Temporal_Consistency
  V2_Structural_Integrity_Artifacts
  V3_Motion_Continuity
  VT2_Scene_Motion_Ability_TI2V
)
if [[ -n "${EXPERT_METRICS_CSV:-}" ]]; then
  IFS=',' read -r -a EXPERT_METRICS <<<"$EXPERT_METRICS_CSV"
fi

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
export QWEN_BASE_URLS="$BASE_URLS"
export QWEN_MODEL
export PYTHON_BIN
export VLLM_BIN
export TESSDATA_PREFIX="$TESSDATA_DIR"

stop_qwen_server() {
  if [[ -z "$SERVER_PID" ]]; then
    return
  fi
  if kill -0 "$SERVER_PID" 2>/dev/null; then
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

wait_for_generation() {
  if [[ "$SKIP_GENERATION_WAIT" != "1" ]]; then
    echo "[Wait] selected-80 generation"
    while [[ ! -f "$GENERATION_EXIT" ]]; do
      sleep "$GENERATION_POLL_SEC"
    done
    local status
    status="$(cat "$GENERATION_EXIT")"
    if [[ "$status" != "0" ]]; then
      echo "Generation failed with exit=$status" >&2
      exit 20
    fi
  fi
  local count
  count="$(find -L "$VIDEO_ROOT/$VIDEO_MODEL" -type f -name '*.mp4' | wc -l)"
  if [[ "$count" != "$MEDIA_EXPECTED_COUNT" ]]; then
    echo "Expected $MEDIA_EXPECTED_COUNT MOVA videos after generation, found $count" >&2
    exit 21
  fi
}

stop_mova_server() {
  if [[ "$STOP_GENERATION_SERVER" != "1" ]]; then
    return
  fi
  if tmux has-session -t "$MOVA_SERVER_SESSION" 2>/dev/null; then
    tmux send-keys -t "$MOVA_SERVER_SESSION" C-c || true
    for _ in $(seq 1 30); do
      tmux has-session -t "$MOVA_SERVER_SESSION" 2>/dev/null || break
      sleep 2
    done
    tmux kill-session -t "$MOVA_SERVER_SESSION" 2>/dev/null || true
  fi
  pkill -TERM -f "sglang serve --model-path .*MOVA-720p" 2>/dev/null || true
  for _ in $(seq 1 60); do
    if [[ -f "$MOVA_SERVER_EXIT" ]] || ! pgrep -f "sglang serve --model-path .*MOVA-720p" >/dev/null; then
      break
    fi
    sleep 2
  done
}

wait_for_free_gpus() {
  local deadline=$((SECONDS + 600))
  while (( SECONDS < deadline )); do
    if [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; then
      return
    fi
    sleep 10
  done
  echo "Timed out waiting for MOVA GPU processes to exit" >&2
  exit 22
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
      echo "Qwen vLLM launcher exited before readiness" >&2
      tail -200 "$RUN_ROOT/vllm_logs/launcher.log" >&2 || true
      exit 23
    fi
    sleep 10
  done
  echo "Timed out waiting for Qwen endpoints" >&2
  exit 24
}

run_direct_qwen_routes() {
  bash scripts/run_qwenomni_stable_eval.sh \
    --video-model-names "$VIDEO_MODEL" \
    --target A1_Speech_Naturalness \
    --target AT2_Language_Intelligibility \
    --target AT3_Contextual_Speech_Appropriateness \
    --target VT3_Prompt_Following \
    --target VT4_Camera_Control \
    --run-name-prefix mova_selected80_direct \
    --output-root "$RUN_ROOT/qwen_direct" \
    --mllm-workers 8 \
    --mllm-video-num-frames 128 \
    --mllm-max-tokens 4096 \
    --mllm-timeout-sec 900 \
    --strict-missing-video \
    -- \
    --prompt-root "$PROMPT_ROOT" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT"
}

run_specialized_qwen_routes() {
  bash scripts/run_qwen_specialized_metric_judge.sh \
    --metrics A2,AV1,AV2,AV3,V1,V2,V3,VT1,VT2 \
    --prompt-root "$PROMPT_ROOT" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --video-models "$VIDEO_MODEL" \
    --base-urls "$BASE_URLS" \
    --model "$QWEN_MODEL" \
    --workers 8 \
    --num-frames 64 \
    --max-tokens 4096 \
    --timeout-sec 900 \
    --disable-thinking \
    --output-dir "$RUN_ROOT/qwen_specialized"

  local task
  local metric
  local wrapper
  local output
  for task_metric_wrapper_output in \
    "visible_text:AVT1_In_Video_Text_Consistency:run_qwen_visible_text_judge.sh:qwen_avt1" \
    "format_fidelity:AVT2_Format_Fidelity:run_qwen_format_fidelity_judge.sh:qwen_avt2" \
    "rare_scene:AVT3_Fictional_Rare_Scene_Coherence:run_qwen_rare_scene_judge.sh:qwen_avt3" \
    "dense_prompt:AVT4_Dense_Prompt_Compliance:run_qwen_dense_prompt_judge.sh:qwen_avt4" \
    "ui_layout:AVT5_UI_Screen_Layout_Reconstruction:run_qwen_ui_layout_judge.sh:qwen_avt5"; do
    IFS=: read -r task metric wrapper output <<<"$task_metric_wrapper_output"
    bash "scripts/$wrapper" \
      --prompt-json "$PROMPT_ROOT/AVT/$metric.json" \
      --video-root "$VIDEO_ROOT" \
      --image-root "$IMAGE_ROOT" \
      --video-models "$VIDEO_MODEL" \
      --base-urls "$BASE_URLS" \
      --model "$QWEN_MODEL" \
      --workers 8 \
      --num-frames 64 \
      --max-tokens 4096 \
      --timeout-sec 900 \
      --retry-unparsed \
      --output-dir "$RUN_ROOT/$output"
  done
}

run_expert_metric() {
  local metric="$1"
  local cmd=(
    "$PYTHON_BIN" src/evaluate.py
    --prompt-root "$PROMPT_ROOT"
    --video-root "$VIDEO_ROOT"
    --image-root "$IMAGE_ROOT"
    --video-model-name "$VIDEO_MODEL"
    --output-root "$RUN_ROOT/expert"
    --run-name "mova_selected80_expert_${metric}_${RUN_STAMP}"
    --target "$metric"
    --strict-missing-video
    --no-run-mllm
    --run-expert
    --no-auto-download-experts
    --run-whisper-asr
    --whisper-bin "$WHISPER_BIN"
    --whisper-model "$WHISPER_MODEL"
    --whisper-model-dir "$WHISPER_MODEL_DIR"
    --whisper-device cuda
    --no-run-av1-lipsync-external
    --no-run-av2-active-speaker-external
    --no-run-av2-diarization
    --no-run-av2-voice-binding-external
    --no-run-avt5-ui-semantic-external
  )
  if [[ "$metric" == "A1_Speech_Naturalness" ]]; then
    cmd+=(
      --run-nisqa
      --nisqa-python-bin "$PYTHON_BIN"
      --nisqa-repo-dir "$NISQA_REPO_DIR"
      --nisqa-quality-model "$NISQA_MODEL_PATH"
      --nisqa-tts-model "$NISQA_TTS_MODEL_PATH"
    )
  else
    cmd+=(--no-run-nisqa)
  fi
  if [[ -f "$A2_CLAP_MODEL_DIR/config.json" ]]; then
    cmd+=(--a2-clap-model-dir "$A2_CLAP_MODEL_DIR" --a2-clap-device cuda)
  else
    cmd+=(--no-run-a2-clap)
  fi
  if [[ ! -f "$AV3_EVENT_CLAP_MODEL_DIR/config.json" ]]; then
    AV3_EVENT_CLAP_MODEL_DIR="$A2_CLAP_MODEL_DIR"
  fi
  if [[ -f "$AV3_EVENT_CLAP_MODEL_DIR/config.json" ]]; then
    cmd+=(--av3-event-clap-model-dir "$AV3_EVENT_CLAP_MODEL_DIR" --av3-event-clap-device cuda)
  else
    cmd+=(--no-run-av3-event-clap)
  fi
  if [[ -x "$TESSERACT_BIN" ]]; then
    cmd+=(
      --visible-text-ocr-engine tesseract
      --visible-text-ocr-bin "$TESSERACT_BIN"
      --visible-text-ocr-langs eng+chi_sim
    )
  else
    cmd+=(--no-run-visible-text-ocr)
  fi
  "${cmd[@]}"
}

preflight() {
  [[ -x "$PYTHON_BIN" ]] || { echo "Missing HAVABench Python" >&2; exit 2; }
  [[ -x "$VLLM_BIN" ]] || { echo "Missing vLLM" >&2; exit 2; }
  [[ -f "$QWEN_LOCAL_SNAPSHOT/config.json" ]] || { echo "Missing Qwen checkpoint" >&2; exit 2; }
  [[ -f "$PROMPT_ROOT/manifest.json" ]] || { echo "Missing selected-80 prompt root" >&2; exit 2; }
  [[ "$(nvidia-smi -L | wc -l)" == "8" ]] || { echo "Expected eight visible GPUs" >&2; exit 2; }
}

preflight
mkdir -p "$RUN_ROOT"
{
  echo "run_stamp=$RUN_STAMP"
  echo "run_root=$RUN_ROOT"
  echo "video_model=$VIDEO_MODEL"
  echo "prompt_root=$PROMPT_ROOT"
  echo "qwen_model=$QWEN_MODEL"
  echo "base_urls=$BASE_URLS"
} >"$RUN_ROOT/run_config.txt"

wait_for_generation
stop_mova_server
wait_for_free_gpus
start_qwen_server
run_direct_qwen_routes
run_specialized_qwen_routes
stop_qwen_server

for metric in "${EXPERT_METRICS[@]}"; do
  run_expert_metric "$metric"
done

if [[ "$SKIP_RESULT_EXPORT" != "1" ]]; then
  "$PYTHON_BIN" agents/code/export_mova_selected80_results.py \
    --run-root "$RUN_ROOT" \
    --video-root "$VIDEO_ROOT/$VIDEO_MODEL"
fi

touch "$RUN_ROOT/COMPLETED"
echo "[Done] MOVA selected-80 evaluation: $RUN_ROOT"
