#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DEFAULT_BASE_URLS="http://127.0.0.1:8901"
DEFAULT_MODEL="qwen3-omni-30b-a3b-instruct"
DEFAULT_VIDEO_MODELS="ltx23,magi,nava,ovi"
DEFAULT_OUTPUT_ROOT="outputs/qwenomni_reportable_suite"
DEFAULT_RUN_NAME_PREFIX="qwenomni_reportable"

BROAD_REPORTABLE_TARGETS=(
  "A1_Speech_Naturalness"
  "AT3_Contextual_Speech_Appropriateness"
  "V1_Visual_Temporal_Consistency"
  "VT1_Subject_Scene_Grounding"
  "VT3_Prompt_Following"
  "VT4_Camera_Control"
)

print_usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_qwenomni_reportable_suite.sh [options]

Runs the current reportable QwenOmni HAVABench route against already-running
Qwen3-Omni vLLM endpoints. This suite matches the after-AVT reportable table:

  broad evaluate.py route:
    A1, AT3, V1, VT1, VT3, VT4

  specialized two-stage Qwen routes:
    AVT2 format fidelity, AVT3 rare-scene coherence, AVT4 dense-prompt compliance

  optional candidate-only Qwen routes:
    AVT1 visible text, AVT5 UI layout
    A2 timbre, AV3 action sync, V2 structural artifacts, V3 motion continuity, VT2 TI2V scene motion

No external API is called here. Human labels are the gold reference; local
specialist evidence is used for metric-specific calibration where applicable.

Options:
  --video-model-names CSV       Default: ltx23,magi,nava,ovi.
  --ids CSV                     Selected sample ids/ranges for all routes.
  --limit N                     Limit rows in each route.
  --output-root PATH            Default: outputs/qwenomni_reportable_suite/<stamp>.
  --run-name-prefix PREFIX      Default: qwenomni_reportable.
  --base-urls CSV               Qwen vLLM endpoints. Default: http://127.0.0.1:8901.
  --model NAME                  Served model name. Default: qwen3-omni-30b-a3b-instruct.
  --broad-workers N             evaluate.py workers. Default: 0 = one per endpoint.
  --specialized-workers N       AVT two-stage workers. Default: 8.
  --broad-frames N              Frames for broad route. Default: 128.
  --specialized-frames N        Frames for AVT two-stage routes. Default: 64.
  --max-tokens N                Max tokens for all route calls. Default: 4096.
  --timeout-sec N               Per-request timeout. Default: 900.
  --skip-broad                  Do not run broad route.
  --skip-avt                    Do not run AVT specialized routes.
  --include-candidates          Also run AVT1 visible text and AVT5 UI layout as candidate-only outputs.
  --include-extended-candidates Also run A2/AV3/V2/V3/VT2 specialized candidate-only outputs.
  --no-summary                  Do not run the suite summarizer at the end.
  --strict-missing-video        Forward strict missing-video behavior to broad route.
  --dry-run                     Print commands without running them.

The suite does not start or stop vLLM. Start Qwen separately, for example with:
  bash scripts/serve_qwen3_omni_vllm.sh
EOF
}

BASE_URLS="${QWEN_BASE_URLS:-${MLLM_BASE_URLS:-$DEFAULT_BASE_URLS}}"
MODEL="${QWEN_MODEL:-${MLLM_MODEL:-$DEFAULT_MODEL}}"
VIDEO_MODELS="$DEFAULT_VIDEO_MODELS"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="$DEFAULT_OUTPUT_ROOT/$RUN_STAMP"
RUN_NAME_PREFIX="$DEFAULT_RUN_NAME_PREFIX"
IDS=""
LIMIT=""
BROAD_WORKERS="0"
SPECIALIZED_WORKERS="8"
BROAD_FRAMES="128"
SPECIALIZED_FRAMES="64"
MAX_TOKENS="4096"
TIMEOUT_SEC="900"
SKIP_BROAD=0
SKIP_AVT=0
INCLUDE_CANDIDATES=0
INCLUDE_EXTENDED_CANDIDATES=0
RUN_SUMMARY=1
STRICT_MISSING_VIDEO=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      print_usage
      exit 0
      ;;
    --video-model-names|--video-models)
      VIDEO_MODELS="$2"
      shift 2
      ;;
    --ids)
      IDS="$2"
      shift 2
      ;;
    --limit)
      LIMIT="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --run-name-prefix)
      RUN_NAME_PREFIX="$2"
      shift 2
      ;;
    --base-urls)
      BASE_URLS="$2"
      shift 2
      ;;
    --model)
      MODEL="$2"
      shift 2
      ;;
    --broad-workers)
      BROAD_WORKERS="$2"
      shift 2
      ;;
    --specialized-workers)
      SPECIALIZED_WORKERS="$2"
      shift 2
      ;;
    --broad-frames)
      BROAD_FRAMES="$2"
      shift 2
      ;;
    --specialized-frames)
      SPECIALIZED_FRAMES="$2"
      shift 2
      ;;
    --max-tokens)
      MAX_TOKENS="$2"
      shift 2
      ;;
    --timeout-sec)
      TIMEOUT_SEC="$2"
      shift 2
      ;;
    --skip-broad)
      SKIP_BROAD=1
      shift
      ;;
    --skip-avt)
      SKIP_AVT=1
      shift
      ;;
    --include-candidates)
      INCLUDE_CANDIDATES=1
      shift
      ;;
    --include-extended-candidates)
      INCLUDE_EXTENDED_CANDIDATES=1
      shift
      ;;
    --no-summary)
      RUN_SUMMARY=0
      shift
      ;;
    --strict-missing-video)
      STRICT_MISSING_VIDEO=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      print_usage >&2
      exit 2
      ;;
  esac
done

run_cmd() {
  local -a cmd=("$@")
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'QWEN_BASE_URLS=%q QWEN_MODEL=%q MLLM_BASE_URLS=%q MLLM_MODEL=%q ' "$BASE_URLS" "$MODEL" "$BASE_URLS" "$MODEL"
    printf '%q ' "${cmd[@]}"
    echo
  else
    QWEN_BASE_URLS="$BASE_URLS" QWEN_MODEL="$MODEL" MLLM_BASE_URLS="$BASE_URLS" MLLM_MODEL="$MODEL" "${cmd[@]}"
  fi
}

add_common_filters() {
  local -n ref="$1"
  if [[ -n "$IDS" ]]; then
    ref+=(--ids "$IDS")
  fi
  if [[ -n "$LIMIT" ]]; then
    ref+=(--limit "$LIMIT")
  fi
}

echo "[Suite] output_root=$OUTPUT_ROOT"
echo "[Suite] video_models=$VIDEO_MODELS"
echo "[Suite] model=$MODEL endpoints=$BASE_URLS"

if [[ "$SKIP_BROAD" != "1" ]]; then
  broad_cmd=(
    bash scripts/run_qwenomni_stable_eval.sh
    --video-model-names "$VIDEO_MODELS"
    --run-name-prefix "${RUN_NAME_PREFIX}_broad"
    --output-root "$OUTPUT_ROOT"
    --mllm-workers "$BROAD_WORKERS"
    --mllm-video-num-frames "$BROAD_FRAMES"
    --mllm-max-tokens "$MAX_TOKENS"
    --mllm-timeout-sec "$TIMEOUT_SEC"
    --runtime-plan stable
  )
  for target in "${BROAD_REPORTABLE_TARGETS[@]}"; do
    broad_cmd+=(--target "$target")
  done
  if [[ "$STRICT_MISSING_VIDEO" == "1" ]]; then
    broad_cmd+=(--strict-missing-video)
  fi
  add_common_filters broad_cmd
  if [[ "$DRY_RUN" == "1" ]]; then
    broad_cmd+=(--dry-run)
  fi
  echo "[Suite] broad reportable route"
  run_cmd "${broad_cmd[@]}"
fi

if [[ "$SKIP_AVT" != "1" ]]; then
  format_cmd=(
    bash scripts/run_qwen_format_fidelity_judge.sh
    --video-models "$VIDEO_MODELS"
    --base-urls "$BASE_URLS"
    --model "$MODEL"
    --workers "$SPECIALIZED_WORKERS"
    --num-frames "$SPECIALIZED_FRAMES"
    --max-tokens "$MAX_TOKENS"
    --timeout-sec "$TIMEOUT_SEC"
    --retry-unparsed
    --output-dir "$OUTPUT_ROOT/qwen_format_probe"
  )
  add_common_filters format_cmd
  echo "[Suite] AVT2 format-fidelity two-stage route"
  run_cmd "${format_cmd[@]}"

  rare_cmd=(
    bash scripts/run_qwen_rare_scene_judge.sh
    --video-models "$VIDEO_MODELS"
    --base-urls "$BASE_URLS"
    --model "$MODEL"
    --workers "$SPECIALIZED_WORKERS"
    --num-frames "$SPECIALIZED_FRAMES"
    --max-tokens "$MAX_TOKENS"
    --timeout-sec "$TIMEOUT_SEC"
    --retry-unparsed
    --output-dir "$OUTPUT_ROOT/qwen_rare_scene_probe"
  )
  add_common_filters rare_cmd
  echo "[Suite] AVT3 rare-scene two-stage route"
  run_cmd "${rare_cmd[@]}"

  dense_cmd=(
    bash scripts/run_qwen_dense_prompt_judge.sh
    --video-models "$VIDEO_MODELS"
    --base-urls "$BASE_URLS"
    --model "$MODEL"
    --workers "$SPECIALIZED_WORKERS"
    --num-frames "$SPECIALIZED_FRAMES"
    --max-tokens "$MAX_TOKENS"
    --timeout-sec "$TIMEOUT_SEC"
    --retry-unparsed
    --output-dir "$OUTPUT_ROOT/qwen_dense_probe"
  )
  add_common_filters dense_cmd
  echo "[Suite] AVT4 dense-prompt two-stage route"
  run_cmd "${dense_cmd[@]}"

  if [[ "$INCLUDE_CANDIDATES" == "1" ]]; then
    text_cmd=(
      bash scripts/run_qwen_visible_text_judge.sh
      --video-models "$VIDEO_MODELS"
      --base-urls "$BASE_URLS"
      --model "$MODEL"
      --workers "$SPECIALIZED_WORKERS"
      --num-frames "$SPECIALIZED_FRAMES"
      --max-tokens "$MAX_TOKENS"
      --timeout-sec "$TIMEOUT_SEC"
      --retry-unparsed
      --output-dir "$OUTPUT_ROOT/qwen_visible_text_probe"
    )
    add_common_filters text_cmd
    echo "[Suite] AVT1 visible-text candidate route"
    run_cmd "${text_cmd[@]}"

    ui_cmd=(
      bash scripts/run_qwen_ui_layout_judge.sh
      --video-models "$VIDEO_MODELS"
      --base-urls "$BASE_URLS"
      --model "$MODEL"
      --workers "$SPECIALIZED_WORKERS"
      --num-frames "$SPECIALIZED_FRAMES"
      --max-tokens "$MAX_TOKENS"
      --timeout-sec "$TIMEOUT_SEC"
      --retry-unparsed
      --output-dir "$OUTPUT_ROOT/qwen_ui_probe"
    )
    add_common_filters ui_cmd
    echo "[Suite] AVT5 UI-layout candidate route"
    run_cmd "${ui_cmd[@]}"
  fi
fi

if [[ "$INCLUDE_EXTENDED_CANDIDATES" == "1" ]]; then
  specialized_candidate_cmd=(
    bash scripts/run_qwen_specialized_metric_judge.sh
    --metrics A2,AV3,V2,V3,VT2
    --video-models "$VIDEO_MODELS"
    --base-urls "$BASE_URLS"
    --model "$MODEL"
    --workers "$SPECIALIZED_WORKERS"
    --num-frames "$SPECIALIZED_FRAMES"
    --max-tokens "$MAX_TOKENS"
    --timeout-sec "$TIMEOUT_SEC"
    --disable-thinking
    --output-dir "$OUTPUT_ROOT/qwen_specialized_candidates"
  )
  add_common_filters specialized_candidate_cmd
  echo "[Suite] A2/AV3/V2/V3/VT2 specialized candidate routes"
  run_cmd "${specialized_candidate_cmd[@]}"
fi

if [[ "$RUN_SUMMARY" == "1" ]]; then
  summary_cmd=(
    bash scripts/summarize_qwenomni_reportable_suite.sh
    --suite-root "$OUTPUT_ROOT"
  )
  if [[ "$INCLUDE_CANDIDATES" == "1" ]]; then
    summary_cmd+=(--include-candidates)
  fi
  if [[ "$INCLUDE_EXTENDED_CANDIDATES" == "1" ]]; then
    summary_cmd+=(--include-extended-candidates)
  fi
  echo "[Suite] summarize reportable suite"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${summary_cmd[@]}"
    echo
  else
    "${summary_cmd[@]}"
  fi
fi

echo "[Suite] done"
