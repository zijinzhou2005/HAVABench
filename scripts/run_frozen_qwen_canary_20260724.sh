#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CANARY_ROOT="${CANARY_ROOT:-paper/aaai2027/artifacts/evaluator_canary_20260724}"
PROMPT_ROOT_BASE="${PROMPT_ROOT_BASE:-$CANARY_ROOT/prompt_roots}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/evaluator_canary_20260724}"
VIDEO_ROOT="${VIDEO_ROOT:-data/videos}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23,ovi}"
QWEN_MODEL="${QWEN_MODEL:-qwen3-omni-30b-a3b-thinking}"
QWEN_BASE_URLS="${QWEN_BASE_URLS:-${MLLM_BASE_URLS:-}}"
MLLM_WORKERS="${MLLM_WORKERS:-0}"
MLLM_VIDEO_NUM_FRAMES="${MLLM_VIDEO_NUM_FRAMES:-128}"
MLLM_MAX_TOKENS="${MLLM_MAX_TOKENS:-4096}"
MLLM_TIMEOUT_SEC="${MLLM_TIMEOUT_SEC:-600}"
WHISPER_BIN="${WHISPER_BIN:-whisper}"
WHISPER_MODEL="${WHISPER_MODEL:-tiny}"
WHISPER_MODEL_DIR="${WHISPER_MODEL_DIR:-$ROOT/models/expert_model/whisper}"
WHISPER_DEVICE="${WHISPER_DEVICE:-cuda}"
WHISPER_TIMEOUT_SEC="${WHISPER_TIMEOUT_SEC:-300}"
NISQA_REPO_DIR="${NISQA_REPO_DIR:-$ROOT/models/expert_model/nisqa/fe84f0f252abec382b24367d5b22498a7ce34dbb}"
NISQA_MODEL_PATH="${NISQA_MODEL_PATH:-$NISQA_REPO_DIR/weights/nisqa.tar}"
NISQA_TTS_MODEL_PATH="${NISQA_TTS_MODEL_PATH:-$NISQA_REPO_DIR/weights/nisqa_tts.tar}"
A2_CLAP_MODEL_DIR="${A2_CLAP_MODEL_DIR:-$ROOT/models/expert_model/a2_clap}"
AV3_EVENT_CLAP_MODEL_DIR="${AV3_EVENT_CLAP_MODEL_DIR:-$ROOT/models/expert_model/av3_event_clap}"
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
RUN_MODE="qwen"
DRY_RUN=0
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_LABEL="${RUN_LABEL:-frozen_validation_canary}"
IFS=',' read -r -a VIDEO_MODEL_LIST <<< "$VIDEO_MODELS"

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
EXPERT_DIMENSIONS=(A A AT AT AV AV AV AVT AVT V V V VT)

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_frozen_qwen_canary_20260724.sh [options]

Runs all executable rows currently recorded by the frozen validation canary.
Before regeneration this is 36 rows; after a verified AT3/V3 promotion it is
40 rows.

Options:
  --mode qwen|expert|both   Default: qwen.
  --output-root PATH        Default: outputs/evaluator_canary_20260724.
  --run-stamp VALUE         Stable suffix for both generator runs.
  --dry-run                 Print exact commands without executing.

Environment:
  QWEN_BASE_URLS            Comma-separated healthy OpenAI-compatible endpoints.
  QWEN_MODEL                Default: qwen3-omni-30b-a3b-thinking.
  PYTHON_BIN                HAVABench Python executable.
  VIDEO_MODELS              Comma-separated evaluator roots. Default: ltx23,ovi.
  PROMPT_ROOT_BASE          Directory containing one prompt root per model.
  RUN_LABEL                 Output run-name prefix. Default: frozen_validation_canary.

The script never downloads expert assets. Stale rows are excluded by the
generated prompt roots until verified regenerated media is promoted.
EOF
}

append_expert_args() {
  local -n target="$1"
  target+=(
    --run-whisper-asr
    --whisper-bin "$WHISPER_BIN"
    --whisper-model "$WHISPER_MODEL"
    --whisper-model-dir "$WHISPER_MODEL_DIR"
    --whisper-device "$WHISPER_DEVICE"
    --whisper-timeout-sec "$WHISPER_TIMEOUT_SEC"
    --no-run-av1-lipsync-external
    --no-run-av2-active-speaker-external
    --no-run-av2-diarization
    --no-run-av2-voice-binding-external
    --no-run-avt5-ui-semantic-external
  )

  if [[ "$RUN_NISQA" == "1" || "$RUN_NISQA" == "true" ]]; then
    target+=(
      --run-nisqa
      --nisqa-python-bin "$PYTHON_BIN"
      --nisqa-repo-dir "$NISQA_REPO_DIR"
      --nisqa-quality-model "$NISQA_MODEL_PATH"
      --nisqa-tts-model "$NISQA_TTS_MODEL_PATH"
    )
  else
    target+=(--no-run-nisqa)
  fi

  if [[ "$RUN_CLAP" != "0" && "$RUN_CLAP" != "false" && -f "$A2_CLAP_MODEL_DIR/config.json" ]]; then
    target+=(--a2-clap-model-dir "$A2_CLAP_MODEL_DIR" --a2-clap-device cuda)
  else
    target+=(--no-run-a2-clap)
  fi
  if [[ ! -f "$AV3_EVENT_CLAP_MODEL_DIR/config.json" && -f "$A2_CLAP_MODEL_DIR/config.json" ]]; then
    AV3_EVENT_CLAP_MODEL_DIR="$A2_CLAP_MODEL_DIR"
  fi
  if [[ "$RUN_CLAP" != "0" && "$RUN_CLAP" != "false" && -f "$AV3_EVENT_CLAP_MODEL_DIR/config.json" ]]; then
    target+=(--av3-event-clap-model-dir "$AV3_EVENT_CLAP_MODEL_DIR" --av3-event-clap-device cuda)
  else
    target+=(--no-run-av3-event-clap)
  fi

  if ocr_assets_ready; then
    target+=(
      --visible-text-ocr-engine tesseract
      --visible-text-ocr-bin "$VISIBLE_TEXT_OCR_BIN"
      --visible-text-ocr-langs "$VISIBLE_TEXT_OCR_LANGS"
    )
  else
    target+=(--no-run-visible-text-ocr)
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --mode)
      RUN_MODE="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --run-stamp)
      RUN_STAMP="$2"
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

case "$RUN_MODE" in
  qwen|expert|both)
    ;;
  *)
    echo "--mode must be qwen, expert, or both" >&2
    exit 2
    ;;
esac

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable is unavailable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -f "$CANARY_ROOT/summary.json" ]]; then
  echo "Canary package is missing: $CANARY_ROOT/summary.json" >&2
  exit 1
fi
if [[ "$RUN_MODE" != "expert" && -z "$QWEN_BASE_URLS" ]]; then
  echo "QWEN_BASE_URLS is required for --mode $RUN_MODE" >&2
  exit 2
fi

preflight_expert_assets() {
  if [[ "$RUN_MODE" == "qwen" ]]; then
    return
  fi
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

  if [[ "$RUN_NISQA" == "1" || "$RUN_NISQA" == "true" ]]; then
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
}

preflight_expert_assets

run_model() {
  local video_model="$1"
  local target_metric="${2:-all}"
  local prompt_root="$PROMPT_ROOT_BASE/$video_model"
  local run_name="${RUN_LABEL}_${RUN_MODE}_${video_model}_${RUN_STAMP}"
  if [[ "$target_metric" != "all" ]]; then
    run_name="${run_name}_${target_metric}"
  fi
  local cmd=(
    "$PYTHON_BIN" src/evaluate.py
    --prompt-root "$prompt_root"
    --video-root "$VIDEO_ROOT"
    --image-root "$IMAGE_ROOT"
    --video-model-name "$video_model"
    --output-root "$OUTPUT_ROOT"
    --run-name "$run_name"
    --target "$target_metric"
    --strict-missing-video
    --no-auto-download-experts
  )

  case "$RUN_MODE" in
    qwen)
      cmd+=(
        --run-mllm
        --no-run-expert
        --mllm-base-urls "$QWEN_BASE_URLS"
        --mllm-model "$QWEN_MODEL"
        --mllm-api-format openai_chat
        --mllm-workers "$MLLM_WORKERS"
        --mllm-video-num-frames "$MLLM_VIDEO_NUM_FRAMES"
        --mllm-max-tokens "$MLLM_MAX_TOKENS"
        --mllm-timeout-sec "$MLLM_TIMEOUT_SEC"
        --mllm-temperature 0
        --mllm-retry-unparsed
        --mllm-retry-max-tokens 1024
        --mllm-retry-chat-template-kwargs '{"enable_thinking": false}'
      )
      ;;
    expert)
      cmd+=(--no-run-mllm --run-expert)
      append_expert_args cmd
      ;;
    both)
      cmd+=(
        --run-mllm
        --run-expert
        --mllm-base-urls "$QWEN_BASE_URLS"
        --mllm-model "$QWEN_MODEL"
        --mllm-api-format openai_chat
        --mllm-workers "$MLLM_WORKERS"
        --mllm-video-num-frames "$MLLM_VIDEO_NUM_FRAMES"
        --mllm-max-tokens "$MLLM_MAX_TOKENS"
        --mllm-timeout-sec "$MLLM_TIMEOUT_SEC"
        --mllm-temperature 0
        --mllm-retry-unparsed
        --mllm-retry-max-tokens 1024
        --mllm-retry-chat-template-kwargs '{"enable_thinking": false}'
      )
      append_expert_args cmd
      ;;
  esac

  echo "[Canary] mode=$RUN_MODE model=$video_model target=$target_metric prompt_root=$prompt_root"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}"
  fi
}

run_isolated_experts() {
  local failure_file="$OUTPUT_ROOT/expert_runner_failures_${RUN_STAMP}.tsv"
  local failure_tmp="${failure_file}.tmp.$$"
  local failures=0
  mkdir -p "$OUTPUT_ROOT"
  printf 'video_model\tmetric_id\treturncode\trun_stamp\n' >"$failure_tmp"

  local video_model
  local index
  for video_model in "${VIDEO_MODEL_LIST[@]}"; do
    for index in "${!EXPERT_METRICS[@]}"; do
      local metric="${EXPERT_METRICS[$index]}"
      local dimension="${EXPERT_DIMENSIONS[$index]}"
      local prompt_json="$PROMPT_ROOT_BASE/$video_model/$dimension/$metric.json"
      if [[ ! -f "$prompt_json" ]]; then
        echo "[Canary] expert metric not executable in current package: model=$video_model metric=$metric"
        continue
      fi
      if run_model "$video_model" "$metric"; then
        :
      else
        local returncode=$?
        failures=$((failures + 1))
        printf '%s\t%s\t%s\t%s\n' \
          "$video_model" "$metric" "$returncode" "$RUN_STAMP" >>"$failure_tmp"
        echo "[Canary] expert process failed: model=$video_model metric=$metric returncode=$returncode" >&2
      fi
    done
  done
  mv "$failure_tmp" "$failure_file"
  echo "[Canary] isolated expert failures=$failures manifest=$failure_file"
}

if [[ "$RUN_MODE" == "expert" ]]; then
  run_isolated_experts
else
  for video_model in "${VIDEO_MODEL_LIST[@]}"; do
    run_model "$video_model"
  done
fi

echo "[Canary] completed mode=$RUN_MODE output_root=$OUTPUT_ROOT"
