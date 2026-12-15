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
OUTPUT_ROOT="${OUTPUT_ROOT:-paper/aaai2027/artifacts/prompt_correction_regeneration_20260725/evaluation/expert_changed_final}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23,ovi,nava,magi}"
RUN_STAMP="${RUN_STAMP:-20260725}"

NISQA_REPO_DIR="${NISQA_REPO_DIR:-$ROOT/models/expert_model/nisqa/fe84f0f252abec382b24367d5b22498a7ce34dbb}"
NISQA_QUALITY_MODEL="${NISQA_QUALITY_MODEL:-$NISQA_REPO_DIR/weights/nisqa.tar}"
NISQA_TTS_MODEL="${NISQA_TTS_MODEL:-$NISQA_REPO_DIR/weights/nisqa_tts.tar}"
TESSERACT_BIN="${TESSERACT_BIN:-$(command -v tesseract || true)}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -f "$NISQA_REPO_DIR/run_predict.py" ]]; then
  echo "NISQA repository is incomplete: $NISQA_REPO_DIR" >&2
  exit 2
fi
if [[ -z "$TESSERACT_BIN" || ! -x "$TESSERACT_BIN" ]]; then
  echo "Tesseract executable not found." >&2
  exit 2
fi

mkdir -p "$OUTPUT_ROOT/logs"
IFS=',' read -r -a model_array <<<"$VIDEO_MODELS"

for video_model in "${model_array[@]}"; do
  echo "[Expert correction eval] model=$video_model metric=A1 id=42"
  "$PYTHON_BIN" src/evaluate.py \
    --prompt-root "$PROMPT_ROOT" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --video-model-name "$video_model" \
    --output-root "$OUTPUT_ROOT/results" \
    --run-name "prompt_correction_${video_model}_a1_42_${RUN_STAMP}" \
    --target A1_Speech_Naturalness \
    --ids 42 \
    --strict-missing-video \
    --run-expert \
    --no-run-mllm \
    --run-nisqa \
    --nisqa-python-bin "$PYTHON_BIN" \
    --nisqa-repo-dir "$NISQA_REPO_DIR" \
    --nisqa-quality-model "$NISQA_QUALITY_MODEL" \
    --nisqa-tts-model "$NISQA_TTS_MODEL" \
    --no-auto-download-experts \
    >"$OUTPUT_ROOT/logs/${video_model}_A1_42.log" 2>&1

  echo "[Expert correction eval] model=$video_model metric=AV3 id=59"
  "$PYTHON_BIN" src/evaluate.py \
    --prompt-root "$PROMPT_ROOT" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --video-model-name "$video_model" \
    --output-root "$OUTPUT_ROOT/results" \
    --run-name "prompt_correction_${video_model}_av3_59_${RUN_STAMP}" \
    --target AV3_Action_Sync \
    --ids 59 \
    --strict-missing-video \
    --run-expert \
    --no-run-mllm \
    --no-auto-download-experts \
    >"$OUTPUT_ROOT/logs/${video_model}_AV3_59.log" 2>&1

  echo "[Expert correction eval] model=$video_model metric=AVT1 id=2"
  "$PYTHON_BIN" src/evaluate.py \
    --prompt-root "$PROMPT_ROOT" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --video-model-name "$video_model" \
    --output-root "$OUTPUT_ROOT/results" \
    --run-name "prompt_correction_${video_model}_avt1_2_${RUN_STAMP}" \
    --target AVT1_In_Video_Text_Consistency \
    --ids 2 \
    --strict-missing-video \
    --run-expert \
    --no-run-mllm \
    --visible-text-ocr-engine tesseract \
    --visible-text-ocr-bin "$TESSERACT_BIN" \
    --visible-text-ocr-langs eng+chi_sim \
    --visible-text-ocr-sample-frames 16 \
    --visible-text-ocr-resize-width 960 \
    --no-auto-download-experts \
    >"$OUTPUT_ROOT/logs/${video_model}_AVT1_2.log" 2>&1
done

echo "[Expert correction eval] completed output_root=$OUTPUT_ROOT"
