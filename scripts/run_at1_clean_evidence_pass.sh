#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# shellcheck source=runtime_dirs.sh
source "$ROOT/scripts/runtime_dirs.sh"

PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

STAMP="${AT1_RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
VIDEO_MODELS="${VIDEO_MODELS:-ltx23 magi nava ovi}"
AT1_IDS="${AT1_IDS-1,4,7,10,13,16,19,22,25,28,31,36}"
APPLY_CLEAN_MEDIA="${APPLY_CLEAN_MEDIA:-0}"
RUN_ASR="${RUN_ASR:-1}"
ASR_DRY_RUN="${ASR_DRY_RUN:-0}"
ASR_OVERWRITE="${ASR_OVERWRITE:-0}"
WHISPER_BIN="${WHISPER_BIN:-whisper}"
WHISPER_MODEL="${WHISPER_MODEL:-tiny}"
WHISPER_MODEL_DIR="${WHISPER_MODEL_DIR:-models/expert_model/whisper}"
WHISPER_DEVICE="${WHISPER_DEVICE:-cpu}"
MEDIA_PREFIX="${MEDIA_PREFIX:-agents/local/at1_clean_official_media_${STAMP}}"
ASR_OUTPUT_DIR="${ASR_OUTPUT_DIR:-outputs/whisper_text_recall_calibration/at1_clean_official_${STAMP}}"
SUMMARY_PREFIX="${SUMMARY_PREFIX:-agents/local/at1_clean_evidence_pass_${STAMP}}"
QWEN_BASE_URLS="${QWEN_BASE_URLS:-${MLLM_BASE_URLS:-http://127.0.0.1:8901}}"
QWEN_MODEL="${QWEN_MODEL:-${MLLM_MODEL:-qwen3-omni-30b-a3b-thinking}}"

read -r -a VIDEO_MODEL_ARGS <<< "$VIDEO_MODELS"

media_args=(
  agents/code/prepare_at1_clean_official_media_20260614.py
  --models "${VIDEO_MODEL_ARGS[@]}"
  --archive-suffix "$STAMP"
  --output-prefix "$MEDIA_PREFIX"
)
if [[ "$APPLY_CLEAN_MEDIA" == "1" || "$APPLY_CLEAN_MEDIA" == "true" ]]; then
  media_args+=(--apply)
fi

echo "[AT1] preparing clean official media; apply=${APPLY_CLEAN_MEDIA} stamp=${STAMP}"
"$PYTHON_BIN" "${media_args[@]}"

if [[ "$RUN_ASR" == "1" || "$RUN_ASR" == "true" ]]; then
  asr_args=(
    agents/code/run_whisper_text_recall_calibration_20260611.py
    --target AT1_Text_Recall
    --prompt-json data/prompts/AT/AT1_Text_Recall.json
    --video-models "${VIDEO_MODEL_ARGS[@]}"
    --whisper-bin "$WHISPER_BIN"
    --whisper-model "$WHISPER_MODEL"
    --whisper-model-dir "$WHISPER_MODEL_DIR"
    --device "$WHISPER_DEVICE"
    --output-dir "$ASR_OUTPUT_DIR"
  )
  if [[ -n "$AT1_IDS" ]]; then
    asr_args+=(--ids "$AT1_IDS")
  fi
  if [[ "$ASR_DRY_RUN" == "1" || "$ASR_DRY_RUN" == "true" ]]; then
    asr_args+=(--dry-run)
  fi
  if [[ "$ASR_OVERWRITE" == "1" || "$ASR_OVERWRITE" == "true" ]]; then
    asr_args+=(--overwrite)
  fi
  echo "[AT1] running ASR evidence; dry_run=${ASR_DRY_RUN} ids=${AT1_IDS:-ALL} out=${ASR_OUTPUT_DIR}"
  "$PYTHON_BIN" "${asr_args[@]}"
else
  echo "[AT1] RUN_ASR=0; skipping ASR evidence"
fi

summary_args=(
  agents/code/build_at1_clean_evidence_summary_20260614.py
  --media-csv "${MEDIA_PREFIX}.csv"
  --output-prefix "$SUMMARY_PREFIX"
  --ids "$AT1_IDS"
  --qwen-base-urls "$QWEN_BASE_URLS"
  --qwen-model "$QWEN_MODEL"
)
if [[ -d "$ASR_OUTPUT_DIR" ]]; then
  summary_args+=(--asr-dir "$ASR_OUTPUT_DIR")
fi

echo "[AT1] building summary ${SUMMARY_PREFIX}.md"
"$PYTHON_BIN" "${summary_args[@]}"
