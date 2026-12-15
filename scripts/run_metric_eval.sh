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
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

BASE_URLS="${QWEN_BASE_URLS:-${MLLM_BASE_URLS:-http://127.0.0.1:8901}}"
JUDGE_MODEL="${QWEN_MODEL:-${MLLM_MODEL:-qwen3-omni-30b-a3b-instruct}}"
VIDEO_ROOT="data/videos"
IMAGE_ROOT="data/image"
OUTPUT_DIR="outputs/metric_eval"
WORKERS="${MLLM_WORKERS:-${QWEN_WORKERS:-4}}"
NUM_FRAMES=""
MAX_TOKENS=""
TIMEOUT_SEC=""
IDS=""
LIMIT=""
DISABLE_THINKING=0
WITH_EXPERTS=0
DRY_RUN=0
METRIC=""
VIDEO_MODEL=""
EXTRA_ARGS=()

print_usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_metric_eval.sh <metric|short-name> <video-model-name> [options]

Examples:
  bash scripts/run_metric_eval.sh A1_Speech_Naturalness my_model
  bash scripts/run_metric_eval.sh AVT4 my_model --limit 2
  bash scripts/run_metric_eval.sh V1 my_model --video-root /data/HAVABench/videos

The video model folder must follow the HAVABench media layout:
  <video-root>/<video-model-name>/<sample.video_path>
For example:
  data/videos/my_model/A/A1_Speech_Naturalness/A1_001.mp4

Metrics and evaluators:
  Specialized deterministic Qwen3-Omni judges:
    A2, AV1, AV2, AV3, V1, V2, V3, VT1, VT2, VT3, VT4
  Two-stage AVT Qwen3-Omni judges:
    AVT1, AVT2, AVT3, AVT4, AVT5
  Generic Qwen3-Omni Q1-Qn evaluator (src/evaluate.py):
    A1, AT1, AT2, AT3

Options:
  --video-root PATH       Root directory containing <video-model-name>. Default: data/videos
  --image-root PATH       Reference-image root for TI2V samples. Default: data/image
  --base-urls CSV         Qwen3-Omni vLLM endpoints (default: $QWEN_BASE_URLS,
                          $MLLM_BASE_URLS, or http://127.0.0.1:8901)
  --judge-model NAME      Served model name (default: $QWEN_MODEL, $MLLM_MODEL,
                          or qwen3-omni-30b-a3b-instruct)
  --output-dir PATH       Output directory. Default: outputs/metric_eval
  --workers N             Concurrent requests / endpoints. Default: 4
  --ids CSV               Sample numeric ids or ranges, e.g. 1,2,13-16
  --limit N               Evaluate at most N samples per metric
  --num-frames N          Frames requested from the judge video input
  --max-tokens N          Max tokens per judge response
  --timeout-sec N         Per-request timeout in seconds
  --disable-thinking      Send chat_template_kwargs {"enable_thinking": false}
  --with-experts          For A1/AT1/AT2/AT3 generic route, also run local experts
                          (DNSMOS / Whisper when installed)
  --dry-run               Print the selected command without running it
  -h, --help              Show this help

Environment:
  QWEN_BASE_URLS / MLLM_BASE_URLS   Comma-separated judge endpoints
  QWEN_MODEL / MLLM_MODEL           Served judge model name
  PYTHON_BIN                        Python interpreter
EOF
}

if [[ $# -gt 0 && "$1" != -* ]]; then
  METRIC="$1"
  shift
fi
if [[ $# -gt 0 && "$1" != -* ]]; then
  VIDEO_MODEL="$1"
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --metric)
      METRIC="$2"
      shift 2
      ;;
    --video-model|--video-model-name)
      VIDEO_MODEL="$2"
      shift 2
      ;;
    --video-root)
      VIDEO_ROOT="$2"
      shift 2
      ;;
    --image-root)
      IMAGE_ROOT="$2"
      shift 2
      ;;
    --base-urls)
      BASE_URLS="$2"
      shift 2
      ;;
    --judge-model|--model)
      JUDGE_MODEL="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --workers)
      WORKERS="$2"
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
    --num-frames)
      NUM_FRAMES="$2"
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
    --disable-thinking)
      DISABLE_THINKING=1
      shift
      ;;
    --with-experts)
      WITH_EXPERTS=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      print_usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$METRIC" || -z "$VIDEO_MODEL" ]]; then
  echo "Both <metric> and <video-model-name> are required." >&2
  print_usage >&2
  exit 2
fi

run_cmd() {
  echo "[metric-eval] $*"
  if [[ "$DRY_RUN" == "1" ]]; then
    return 0
  fi
  "$@"
}

# Normalize short names (e.g. A1, AVT4) and full metric ids.
normalize_metric() {
  local raw="${1^^}"
  case "$raw" in
    A1|A1_SPEECH_NATURALNESS) echo "A1_Speech_Naturalness" ;;
    A2|A2_TIMBRE_CORRECTNESS) echo "A2_Timbre_Correctness" ;;
    AT1|AT1_TEXT_RECALL) echo "AT1_Text_Recall" ;;
    AT2|AT2_LANGUAGE_INTELLIGIBILITY) echo "AT2_Language_Intelligibility" ;;
    AT3|AT3_CONTEXTUAL_SPEECH_APPROPRIATENESS) echo "AT3_Contextual_Speech_Appropriateness" ;;
    AV1|AV1_LIP_SYNC) echo "AV1_Lip_Sync" ;;
    AV2|AV2_SPEAKER_ATTRIBUTION_TURN_TAKING) echo "AV2_Speaker_Attribution_Turn_Taking" ;;
    AV3|AV3_ACTION_SYNC) echo "AV3_Action_Sync" ;;
    AVT1|AVT1_IN_VIDEO_TEXT_CONSISTENCY) echo "AVT1_In_Video_Text_Consistency" ;;
    AVT2|AVT2_FORMAT_FIDELITY) echo "AVT2_Format_Fidelity" ;;
    AVT3|AVT3_FICTIONAL_RARE_SCENE_COHERENCE) echo "AVT3_Fictional_Rare_Scene_Coherence" ;;
    AVT4|AVT4_DENSE_PROMPT_COMPLIANCE) echo "AVT4_Dense_Prompt_Compliance" ;;
    AVT5|AVT5_UI_SCREEN_LAYOUT_RECONSTRUCTION) echo "AVT5_UI_Screen_Layout_Reconstruction" ;;
    V1|V1_VISUAL_TEMPORAL_CONSISTENCY) echo "V1_Visual_Temporal_Consistency" ;;
    V2|V2_STRUCTURAL_INTEGRITY_ARTIFACTS) echo "V2_Structural_Integrity_Artifacts" ;;
    V3|V3_MOTION_CONTINUITY) echo "V3_Motion_Continuity" ;;
    VT1|VT1_SUBJECT_SCENE_GROUNDING) echo "VT1_Subject_Scene_Grounding" ;;
    VT2|VT2_SCENE_MOTION_ABILITY_TI2V) echo "VT2_Scene_Motion_Ability_TI2V" ;;
    VT3|VT3_PROMPT_FOLLOWING) echo "VT3_Prompt_Following" ;;
    VT4|VT4_CAMERA_CONTROL) echo "VT4_Camera_Control" ;;
    *)
      echo "Unknown metric: $1" >&2
      echo "Available short names: A1 A2 AT1 AT2 AT3 AV1 AV2 AV3 AVT1 AVT2 AVT3 AVT4 AVT5 V1 V2 V3 VT1 VT2 VT3 VT4" >&2
      return 2
      ;;
  esac
}

FULL_METRIC="$(normalize_metric "$METRIC")"
SHORT_METRIC="${FULL_METRIC%%_*}"

common_filter_args=()
if [[ -n "$IDS" ]]; then
  common_filter_args+=(--ids "$IDS")
fi
if [[ -n "$LIMIT" ]]; then
  common_filter_args+=(--limit "$LIMIT")
fi

case "$SHORT_METRIC" in
  AVT1|AVT2|AVT3|AVT4|AVT5)
    case "$SHORT_METRIC" in
      AVT1) runner="scripts/run_qwen_visible_text_judge.sh" ;;
      AVT2) runner="scripts/run_qwen_format_fidelity_judge.sh" ;;
      AVT3) runner="scripts/run_qwen_rare_scene_judge.sh" ;;
      AVT4) runner="scripts/run_qwen_dense_prompt_judge.sh" ;;
      AVT5) runner="scripts/run_qwen_ui_layout_judge.sh" ;;
    esac
    cmd=(
      bash "$runner"
      --video-models "$VIDEO_MODEL"
      --video-root "$VIDEO_ROOT"
      --image-root "$IMAGE_ROOT"
      --base-urls "$BASE_URLS"
      --model "$JUDGE_MODEL"
      --workers "$WORKERS"
      --output-dir "$OUTPUT_DIR/$FULL_METRIC"
    )
    [[ -n "$NUM_FRAMES" ]] && cmd+=(--num-frames "$NUM_FRAMES")
    [[ -n "$MAX_TOKENS" ]] && cmd+=(--max-tokens "$MAX_TOKENS")
    [[ -n "$TIMEOUT_SEC" ]] && cmd+=(--timeout-sec "$TIMEOUT_SEC")
    [[ "$DISABLE_THINKING" == "1" ]] && cmd+=(--disable-thinking)
    cmd+=("${common_filter_args[@]}" "${EXTRA_ARGS[@]}")
    echo "[metric-eval] metric=$FULL_METRIC evaluator=two_stage_qwen_judge"
    run_cmd "${cmd[@]}"
    ;;
  A2|AV1|AV2|AV3|V1|V2|V3|VT1|VT2|VT3|VT4)
    cmd=(
      bash scripts/run_qwen_specialized_metric_judge.sh
      --metrics "$SHORT_METRIC"
      --video-models "$VIDEO_MODEL"
      --video-root "$VIDEO_ROOT"
      --image-root "$IMAGE_ROOT"
      --base-urls "$BASE_URLS"
      --model "$JUDGE_MODEL"
      --workers "$WORKERS"
      --output-dir "$OUTPUT_DIR/$FULL_METRIC"
    )
    [[ -n "$NUM_FRAMES" ]] && cmd+=(--num-frames "$NUM_FRAMES")
    [[ -n "$MAX_TOKENS" ]] && cmd+=(--max-tokens "$MAX_TOKENS")
    [[ -n "$TIMEOUT_SEC" ]] && cmd+=(--timeout-sec "$TIMEOUT_SEC")
    [[ "$DISABLE_THINKING" == "1" ]] && cmd+=(--disable-thinking)
    cmd+=("${common_filter_args[@]}" "${EXTRA_ARGS[@]}")
    echo "[metric-eval] metric=$FULL_METRIC evaluator=specialized_qwen_judge"
    run_cmd "${cmd[@]}"
    ;;
  A1|AT1|AT2|AT3)
    cmd=(
      "$PYTHON_BIN" src/evaluate.py
      --target "$FULL_METRIC"
      --video-model-name "$VIDEO_MODEL"
      --video-root "$VIDEO_ROOT"
      --image-root "$IMAGE_ROOT"
      --output-root "$OUTPUT_DIR"
      --run-mllm
      --mllm-model "$JUDGE_MODEL"
      --mllm-api-format openai_chat
      --mllm-workers "$WORKERS"
      --mllm-base-urls "$BASE_URLS"
    )
    if [[ "$WITH_EXPERTS" == "1" ]]; then
      cmd+=(--run-expert --auto-download-experts)
    else
      cmd+=(--no-run-expert)
    fi
    [[ -n "$NUM_FRAMES" ]] && cmd+=(--mllm-video-num-frames "$NUM_FRAMES")
    [[ -n "$MAX_TOKENS" ]] && cmd+=(--mllm-max-tokens "$MAX_TOKENS")
    [[ -n "$TIMEOUT_SEC" ]] && cmd+=(--mllm-timeout-sec "$TIMEOUT_SEC")
    cmd+=("${common_filter_args[@]}" "${EXTRA_ARGS[@]}")
    echo "[metric-eval] metric=$FULL_METRIC evaluator=generic_qwen_q1_qn"
    echo "[metric-eval] note: A1/AT1/AT2/AT3 use evaluate.py; summary.json stores per-question scores in mllm_score_summary (legacy diagnostic) and any expert evidence separately."
    run_cmd "${cmd[@]}"
    ;;
  *)
    echo "No evaluator mapping for metric: $FULL_METRIC" >&2
    exit 2
    ;;
esac
