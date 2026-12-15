#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PROMPT_ROOT="${PROMPT_ROOT:-paper/aaai2027/artifacts/media_execution_plan_20260724/ready_prompt_root}"
VIDEO_ROOT="${VIDEO_ROOT:-data/videos}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
QWEN_LOCAL_SNAPSHOT="${QWEN_LOCAL_SNAPSHOT:-$ROOT/models/MLLM/modelscope/Qwen3-Omni-30B-A3B-Thinking}"
QWEN_MODEL="${QWEN_MODEL:-qwen3-omni-30b-a3b-thinking}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23,magi,nava,ovi}"
BASE_PORT="${BASE_PORT:-8921}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-8}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
MLLM_VIDEO_NUM_FRAMES="${MLLM_VIDEO_NUM_FRAMES:-128}"
MLLM_MAX_TOKENS="${MLLM_MAX_TOKENS:-4096}"
MLLM_TIMEOUT_SEC="${MLLM_TIMEOUT_SEC:-900}"
READY_TIMEOUT_SEC="${READY_TIMEOUT_SEC:-1800}"
READY_POLL_SEC="${READY_POLL_SEC:-10}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
PIPELINE_ROOT="${PIPELINE_ROOT:-outputs/frozen_ready_full_pipeline_20260724/$RUN_STAMP}"
RUN_QWEN=1
RUN_EXPERT=1
RUN_NISQA="${RUN_NISQA:-1}"
RUN_CLAP="${RUN_CLAP:-auto}"
RUN_OCR="${RUN_OCR:-auto}"
DEFAULT_TESSERACT_BIN="tesseract"
DEFAULT_TESSDATA_DIR="/usr/share/tesseract-ocr/5/tessdata"
VISIBLE_TEXT_OCR_BIN="${VISIBLE_TEXT_OCR_BIN:-}"
VISIBLE_TEXT_OCR_LANGS="${VISIBLE_TEXT_OCR_LANGS:-eng+chi_sim}"
if [[ -z "$VISIBLE_TEXT_OCR_BIN" && -x "$DEFAULT_TESSERACT_BIN" ]]; then
  VISIBLE_TEXT_OCR_BIN="$DEFAULT_TESSERACT_BIN"
fi
if [[ -z "${TESSDATA_PREFIX:-}" && -d "$DEFAULT_TESSDATA_DIR" ]]; then
  export TESSDATA_PREFIX="$DEFAULT_TESSDATA_DIR"
fi
RUN_ANALYSIS=1
WHISPER_BIN="${WHISPER_BIN:-whisper}"
WHISPER_MODEL="${WHISPER_MODEL:-tiny}"
WHISPER_MODEL_DIR="${WHISPER_MODEL_DIR:-$ROOT/models/expert_model/whisper}"
WHISPER_DEVICE="${WHISPER_DEVICE:-cuda}"
NISQA_REPO_DIR="${NISQA_REPO_DIR:-$ROOT/models/expert_model/nisqa/fe84f0f252abec382b24367d5b22498a7ce34dbb}"
NISQA_MODEL_PATH="${NISQA_MODEL_PATH:-$NISQA_REPO_DIR/weights/nisqa.tar}"
NISQA_TTS_MODEL_PATH="${NISQA_TTS_MODEL_PATH:-$NISQA_REPO_DIR/weights/nisqa_tts.tar}"
A2_CLAP_MODEL_DIR="${A2_CLAP_MODEL_DIR:-$ROOT/models/expert_model/a2_clap}"
AV3_EVENT_CLAP_MODEL_DIR="${AV3_EVENT_CLAP_MODEL_DIR:-$ROOT/models/expert_model/av3_event_clap}"
DRY_RUN=0
SERVER_PID=""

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

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_frozen_ready_full_pipeline_20260724.sh [options]

Runs the frozen, media-current subset: 1,264 prompt samples and 5,056
four-generator evaluation rows. AT3 and the changed V3 replace-16 samples are
excluded by the generated prompt root.

Options:
  --video-models CSV    Any subset of ltx23,magi,nava,ovi.
  --run-stamp VALUE
  --pipeline-root PATH
  --skip-qwen
  --skip-expert
  --skip-analysis
  --dry-run

For four available 8-GPU nodes, assign one video model to each node. For fewer
nodes, pass multiple comma-separated models. The script is fully offline and
never downloads expert assets.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --video-models)
      VIDEO_MODELS="$2"
      shift 2
      ;;
    --run-stamp)
      RUN_STAMP="$2"
      shift 2
      ;;
    --pipeline-root)
      PIPELINE_ROOT="$2"
      shift 2
      ;;
    --skip-qwen)
      RUN_QWEN=0
      shift
      ;;
    --skip-expert)
      RUN_EXPERT=0
      shift
      ;;
    --skip-analysis)
      RUN_ANALYSIS=0
      shift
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
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/havabench_matplotlib}"
mkdir -p "$MPLCONFIGDIR"
ulimit -c 0 || true
export QWEN_LOCAL_SNAPSHOT
export QWEN_MODEL
export PYTHON_BIN
export VLLM_BIN

ocr_assets_ready() {
  if [[ "$RUN_OCR" == "0" || "$RUN_OCR" == "false" ]]; then
    return 1
  fi
  if [[ -z "$VISIBLE_TEXT_OCR_BIN" || ! -x "$VISIBLE_TEXT_OCR_BIN" ]]; then
    return 1
  fi
  local available_langs
  available_langs="$("$VISIBLE_TEXT_OCR_BIN" --list-langs 2>/dev/null || true)"
  local requested_langs=()
  local lang
  IFS='+' read -r -a requested_langs <<< "$VISIBLE_TEXT_OCR_LANGS"
  for lang in "${requested_langs[@]}"; do
    if ! grep -Fxq "$lang" <<< "$available_langs"; then
      return 1
    fi
  done
  return 0
}

IFS=',' read -r -a MODEL_ARRAY <<< "$VIDEO_MODELS"
if (( ${#MODEL_ARRAY[@]} < 1 )); then
  echo "--video-models must not be empty" >&2
  exit 2
fi
for video_model in "${MODEL_ARRAY[@]}"; do
  case "$video_model" in
    ltx23|magi|nava|ovi)
      ;;
    *)
      echo "unsupported video model: $video_model" >&2
      exit 2
      ;;
  esac
done

build_base_urls() {
  local urls=()
  local index
  for ((index = 0; index < PARALLEL_WORKERS; index++)); do
    urls+=("http://127.0.0.1:$((BASE_PORT + index))")
  done
  local IFS=,
  printf '%s' "${urls[*]}"
}

QWEN_BASE_URLS="$(build_base_urls)"
export QWEN_BASE_URLS

server_alive() {
  [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null
}

stop_server() {
  if [[ -z "$SERVER_PID" ]]; then
    return
  fi
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    local waited=0
    while kill -0 "$SERVER_PID" 2>/dev/null && (( waited < 90 )); do
      sleep 2
      waited=$((waited + 2))
    done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      kill -KILL "$SERVER_PID" 2>/dev/null || true
    fi
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}

trap stop_server EXIT INT TERM

endpoint_healthy() {
  local base_url="$1"
  curl --noproxy '*' --fail --silent --show-error --max-time 5 \
    "${base_url%/}/v1/models" >/dev/null
}

wait_for_endpoints() {
  local deadline=$((SECONDS + READY_TIMEOUT_SEC))
  local urls=()
  local url
  IFS=',' read -r -a urls <<< "$QWEN_BASE_URLS"
  while (( SECONDS < deadline )); do
    if ! server_alive; then
      echo "vLLM launcher exited before endpoints became healthy" >&2
      return 1
    fi
    local healthy=0
    for url in "${urls[@]}"; do
      if endpoint_healthy "$url"; then
        healthy=$((healthy + 1))
      fi
    done
    echo "[full] healthy_endpoints=$healthy/${#urls[@]}"
    if (( healthy == ${#urls[@]} )); then
      return 0
    fi
    sleep "$READY_POLL_SEC"
  done
  echo "timed out waiting for Qwen endpoints" >&2
  return 1
}

preflight() {
  if [[ "$PARALLEL_WORKERS" != "8" || "$GPU_IDS" != "0,1,2,3,4,5,6,7" ]]; then
    echo "full pipeline requires eight workers on GPU ids 0..7" >&2
    exit 2
  fi
  if [[ ! -x "$PYTHON_BIN" || ! -x "$VLLM_BIN" ]]; then
    echo "HAVABench Python or vLLM executable is unavailable" >&2
    exit 1
  fi
  if [[ ! -f "$QWEN_LOCAL_SNAPSHOT/config.json" ]]; then
    echo "Qwen local snapshot is unavailable: $QWEN_LOCAL_SNAPSHOT" >&2
    exit 1
  fi
  if [[ ! -d "$PROMPT_ROOT" ]]; then
    echo "frozen ready prompt root is unavailable: $PROMPT_ROOT" >&2
    exit 1
  fi
  if [[ "$RUN_EXPERT" == "1" ]]; then
    if [[ ! -x "$WHISPER_BIN" ]]; then
      echo "Whisper executable is unavailable: $WHISPER_BIN" >&2
      exit 1
    fi

    local whisper_model_path="$WHISPER_MODEL"
    if [[ "$WHISPER_MODEL" != */* && "$WHISPER_MODEL" != *.pt ]]; then
      whisper_model_path="$WHISPER_MODEL_DIR/$WHISPER_MODEL.pt"
    fi
    if [[ ! -f "$whisper_model_path" ]]; then
      echo "Offline Whisper checkpoint is unavailable: $whisper_model_path" >&2
      exit 1
    fi

    if [[ "$RUN_NISQA" == "1" ]]; then
      local required_nisqa_path
      for required_nisqa_path in \
        "$NISQA_REPO_DIR/run_predict.py" \
        "$NISQA_MODEL_PATH" \
        "$NISQA_TTS_MODEL_PATH"; do
        if [[ ! -f "$required_nisqa_path" ]]; then
          echo "Offline NISQA asset is unavailable: $required_nisqa_path" >&2
          exit 1
        fi
      done
    fi

    if [[ "$RUN_CLAP" == "1" || "$RUN_CLAP" == "true" ]]; then
      if [[ ! -f "$A2_CLAP_MODEL_DIR/config.json" ]]; then
        echo "RUN_CLAP is forced but A2 CLAP is unavailable: $A2_CLAP_MODEL_DIR" >&2
        exit 1
      fi
    fi
    if [[ "$RUN_OCR" == "1" || "$RUN_OCR" == "true" ]]; then
      if ! ocr_assets_ready; then
        echo "RUN_OCR is forced but the Tesseract binary/language packs are unavailable" >&2
        exit 1
      fi
    fi
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    local gpu_count
    gpu_count="$(nvidia-smi -L | wc -l)"
    if [[ "$gpu_count" != "8" ]]; then
      echo "expected exactly eight visible GPUs, found $gpu_count" >&2
      exit 1
    fi
  fi
}

start_server() {
  mkdir -p "$PIPELINE_ROOT/vllm_logs"
  QWEN_MODEL_VARIANT=thinking \
  MODEL="$QWEN_LOCAL_SNAPSHOT" \
  SERVED_MODEL_NAME="$QWEN_MODEL" \
  PARALLEL_WORKERS="$PARALLEL_WORKERS" \
  GPU_IDS="$GPU_IDS" \
  BASE_PORT="$BASE_PORT" \
  LOG_ROOT="$PIPELINE_ROOT/vllm_logs/workers" \
  PREWARM_PROCESSOR=0 \
  bash scripts/serve_qwen3_omni_vllm.sh \
    >"$PIPELINE_ROOT/vllm_logs/launcher.log" 2>&1 &
  SERVER_PID="$!"
  printf '%s\n' "$SERVER_PID" >"$PIPELINE_ROOT/vllm_logs/launcher.pid"
  wait_for_endpoints
}

run_qwen_model() {
  local video_model="$1"
  local run_name="frozen_ready_qwen_${video_model}_${RUN_STAMP}"
  local cmd=(
    "$PYTHON_BIN" src/evaluate.py
    --prompt-root "$PROMPT_ROOT"
    --video-root "$VIDEO_ROOT"
    --image-root "$IMAGE_ROOT"
    --video-model-name "$video_model"
    --output-root "$PIPELINE_ROOT/qwen"
    --run-name "$run_name"
    --target all
    --strict-missing-video
    --run-mllm
    --no-run-expert
    --mllm-base-urls "$QWEN_BASE_URLS"
    --mllm-model "$QWEN_MODEL"
    --mllm-api-format openai_chat
    --mllm-workers 0
    --mllm-video-num-frames "$MLLM_VIDEO_NUM_FRAMES"
    --mllm-max-tokens "$MLLM_MAX_TOKENS"
    --mllm-timeout-sec "$MLLM_TIMEOUT_SEC"
    --mllm-temperature 0
    --mllm-retry-unparsed
    --mllm-retry-max-tokens 1024
    --mllm-retry-chat-template-kwargs '{"enable_thinking": false}'
    --no-auto-download-experts
  )
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}"
  fi
}

run_expert_model() {
  local video_model="$1"
  local target_metric="$2"
  local run_name="frozen_ready_expert_${video_model}_${target_metric}_${RUN_STAMP}"
  local cmd=(
    "$PYTHON_BIN" src/evaluate.py
    --prompt-root "$PROMPT_ROOT"
    --video-root "$VIDEO_ROOT"
    --image-root "$IMAGE_ROOT"
    --video-model-name "$video_model"
    --output-root "$PIPELINE_ROOT/expert"
    --run-name "$run_name"
    --target "$target_metric"
    --strict-missing-video
    --no-run-mllm
    --run-expert
    --no-auto-download-experts
    --run-whisper-asr
    --whisper-bin "$WHISPER_BIN"
    --whisper-model "$WHISPER_MODEL"
    --whisper-model-dir "$WHISPER_MODEL_DIR"
    --whisper-device "$WHISPER_DEVICE"
    --no-run-av1-lipsync-external
    --no-run-av2-active-speaker-external
    --no-run-av2-diarization
    --no-run-av2-voice-binding-external
    --no-run-avt5-ui-semantic-external
  )
  if [[ "$RUN_NISQA" == "1" ]]; then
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
  if [[ "$RUN_CLAP" != "0" && "$RUN_CLAP" != "false" && -f "$A2_CLAP_MODEL_DIR/config.json" ]]; then
    cmd+=(--a2-clap-model-dir "$A2_CLAP_MODEL_DIR" --a2-clap-device cuda)
  else
    cmd+=(--no-run-a2-clap)
  fi
  if [[ ! -f "$AV3_EVENT_CLAP_MODEL_DIR/config.json" && -f "$A2_CLAP_MODEL_DIR/config.json" ]]; then
    AV3_EVENT_CLAP_MODEL_DIR="$A2_CLAP_MODEL_DIR"
  fi
  if [[ "$RUN_CLAP" != "0" && "$RUN_CLAP" != "false" && -f "$AV3_EVENT_CLAP_MODEL_DIR/config.json" ]]; then
    cmd+=(--av3-event-clap-model-dir "$AV3_EVENT_CLAP_MODEL_DIR" --av3-event-clap-device cuda)
  else
    cmd+=(--no-run-av3-event-clap)
  fi
  if ocr_assets_ready; then
    cmd+=(
      --visible-text-ocr-engine tesseract
      --visible-text-ocr-bin "$VISIBLE_TEXT_OCR_BIN"
      --visible-text-ocr-langs "$VISIBLE_TEXT_OCR_LANGS"
    )
  else
    cmd+=(--no-run-visible-text-ocr)
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}"
  fi
}

preflight
mkdir -p "$PIPELINE_ROOT"
{
  echo "run_stamp=$RUN_STAMP"
  echo "video_models=$VIDEO_MODELS"
  echo "prompt_root=$PROMPT_ROOT"
  echo "qwen_snapshot=$QWEN_LOCAL_SNAPSHOT"
  echo "qwen_base_urls=$QWEN_BASE_URLS"
  echo "run_qwen=$RUN_QWEN"
  echo "run_expert=$RUN_EXPERT"
  echo "run_nisqa=$RUN_NISQA"
  echo "run_clap=$RUN_CLAP"
  echo "run_ocr=$RUN_OCR"
  echo "visible_text_ocr_bin=$VISIBLE_TEXT_OCR_BIN"
  echo "visible_text_ocr_langs=$VISIBLE_TEXT_OCR_LANGS"
  echo "run_analysis=$RUN_ANALYSIS"
} >"$PIPELINE_ROOT/pipeline_config.txt"

if [[ "$RUN_QWEN" == "1" ]]; then
  if [[ "$DRY_RUN" != "1" ]]; then
    start_server
  fi
  for video_model in "${MODEL_ARRAY[@]}"; do
    run_qwen_model "$video_model"
  done
  stop_server
fi

if [[ "$RUN_EXPERT" == "1" ]]; then
  expert_failure_file="$PIPELINE_ROOT/expert_runner_failures_${RUN_STAMP}.tsv"
  expert_failure_tmp="${expert_failure_file}.tmp.$$"
  expert_failures=0
  printf 'video_model\tmetric_id\treturncode\trun_stamp\n' >"$expert_failure_tmp"
  for video_model in "${MODEL_ARRAY[@]}"; do
    for target_metric in "${EXPERT_METRICS[@]}"; do
      if run_expert_model "$video_model" "$target_metric"; then
        :
      else
        returncode=$?
        expert_failures=$((expert_failures + 1))
        printf '%s\t%s\t%s\t%s\n' \
          "$video_model" "$target_metric" "$returncode" "$RUN_STAMP" \
          >>"$expert_failure_tmp"
        echo "[full] expert process failed: model=$video_model metric=$target_metric returncode=$returncode" >&2
      fi
    done
  done
  mv "$expert_failure_tmp" "$expert_failure_file"
  echo "[full] isolated expert failures=$expert_failures manifest=$expert_failure_file"
fi

if [[ "$RUN_ANALYSIS" == "1" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' \
      "$PYTHON_BIN" agents/code/analyze_frozen_evaluator_run_20260724.py \
      --pipeline-root "$PIPELINE_ROOT" --mode full
    printf '\n'
  else
    "$PYTHON_BIN" agents/code/analyze_frozen_evaluator_run_20260724.py \
      --pipeline-root "$PIPELINE_ROOT" \
      --mode full
  fi
fi

if [[ "$DRY_RUN" != "1" ]]; then
  printf 'completed_at_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    >"$PIPELINE_ROOT/COMPLETED"
fi
echo "[full] completed pipeline_root=$PIPELINE_ROOT"
