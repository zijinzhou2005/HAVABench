#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

DEFAULT_BASE_URLS=${QWEN_BASE_URLS:-${MLLM_BASE_URLS:-http://127.0.0.1:8901}}
DEFAULT_VIDEO_MODELS="ltx23,magi,nava,ovi"
DEFAULT_MODE="main"
DEFAULT_MLLM_MODEL="qwen3-omni-30b-a3b-instruct"
DEFAULT_MLLM_WORKERS="0"
DEFAULT_MLLM_VIDEO_NUM_FRAMES="128"
DEFAULT_MLLM_MAX_TOKENS="4096"
DEFAULT_MLLM_TIMEOUT_SEC="600"
DEFAULT_MLLM_TEMPERATURE="0"
DEFAULT_RUN_NAME_PREFIX="qwenomni_stable"
DEFAULT_OUTPUT_ROOT="outputs"
DEFAULT_RETRY_UNPARSED="1"
DEFAULT_RETRY_MAX_TOKENS="1024"
DEFAULT_RETRY_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'
DEFAULT_STRICT_MISSING_VIDEO="0"
DEFAULT_RUNTIME_PLAN="stable"
DEFAULT_AT3_MAX_TOKENS="512"
DEFAULT_AT3_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}'

MAIN_TARGETS=(
  "AT3_Contextual_Speech_Appropriateness"
  "VT1_Subject_Scene_Grounding"
  "VT3_Prompt_Following"
  "VT4_Camera_Control"
)
MAIN_AUX_TARGETS=("V1_Visual_Temporal_Consistency")
CAVEAT_TARGETS=("A1_Speech_Naturalness")
DIAGNOSTIC_TARGETS=(
  "AT2_Language_Intelligibility"
  "AV1_Lip_Sync"
  "AV2_Speaker_Attribution_Turn_Taking"
  "V2_Structural_Integrity_Artifacts"
  "VT2_Scene_Motion_Ability_TI2V"
)
CALIBRATION_GATED_TARGETS=(
  "AV3_Action_Sync"
  "AVT1_In_Video_Text_Consistency"
  "AVT5_UI_Screen_Layout_Reconstruction"
  "V3_Motion_Continuity"
)

print_usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_qwenomni_stable_eval.sh [options]

Runs HAVABench broad/direct MLLM evaluation against already-running Qwen3-Omni vLLM endpoints.
It does not start or stop vLLM. Use scripts/serve_qwen3_omni_vllm.sh separately.

Default mode is `main`, which includes only broad direct-Qwen metrics:
  AT3, VT1, VT3, VT4

For the current full reportable QwenOmni table, use:
  bash scripts/run_qwenomni_reportable_suite.sh

That suite adds A1/V1 caveat metrics and the AVT2/AVT3/AVT4 specialized two-stage routes.

Modes:
  --mode main            Main-table metrics only. Default.
  --mode main-aux        Main + V1, where V1 must be reported with aux caveat.
  --mode reportable      Main + V1 + A1 caveat metrics.
  --mode caveat          A1 only.
  --mode diagnostic      Diagnostic-only metrics; not for final table.
  --mode calibration-gated
                         Qwen candidate metrics that need human/expert calibration.
  --mode gemini-gated    Deprecated alias for calibration-gated.
  --mode all-nonblocked  Everything except AT1/blocked media and A2/no-local-expert.

Useful overrides:
  QWEN_BASE_URLS or MLLM_BASE_URLS  Comma-separated vLLM endpoints.
  QWEN_MODEL or MLLM_MODEL          Served model name.
  QWEN_CHAT_TEMPLATE_KWARGS         Optional JSON, e.g. '{"enable_thinking": false}'.

Options:
  --video-model-name NAME       Video model folder under data/videos. Repeatable.
  --video-model-names CSV       Comma-separated video model folders. Default: ltx23,magi,nava,ovi.
  --target METRIC               Override mode targets. Repeatable.
  --targets CSV                 Override mode targets with comma-separated metrics.
  --ids CSV                     Evaluate selected ids/ranges only.
  --limit N                     Evaluate at most N samples after filtering.
  --run-name-prefix PREFIX      Prefix for output run folders.
  --output-root PATH            Output root. Default: outputs.
  --mllm-video-num-frames N     Frames requested from vLLM. Default: 128.
  --mllm-max-tokens N           Max output tokens. Default: 4096.
  --mllm-timeout-sec N          Per-request timeout. Default: 600.
  --mllm-workers N              Concurrent requests. 0 = one per endpoint.
  --retry-unparsed              Retry only failed/unparsed samples with no-thinking fallback. Default on.
  --no-retry-unparsed           Disable failed/unparsed fallback retry.
  --mllm-retry-max-tokens N     Max tokens for retry fallback. Default: 1024.
  --runtime-plan stable|single  stable splits AT3 into no-thinking 512-token runtime. Default: stable.
  --strict-missing-video        Fail if selected videos are missing.
  --dry-run                     Print commands without running them.
  --                            Extra arguments passed to src/evaluate.py.

Results are written under:
  outputs/<video_model>/mllm_<qwen_model>/<targets>/<run_name>/
EOF
}

split_csv_into_array() {
  local csv="$1"
  local -n out_ref="$2"
  local item
  IFS=',' read -r -a parts <<< "$csv"
  for item in "${parts[@]}"; do
    item="${item#"${item%%[![:space:]]*}"}"
    item="${item%"${item##*[![:space:]]}"}"
    if [[ -n "$item" ]]; then
      out_ref+=("$item")
    fi
  done
}

targets_for_mode() {
  local mode="$1"
  case "$mode" in
    main)
      printf '%s\n' "${MAIN_TARGETS[@]}"
      ;;
    main-aux)
      printf '%s\n' "${MAIN_TARGETS[@]}" "${MAIN_AUX_TARGETS[@]}"
      ;;
    reportable)
      printf '%s\n' "${MAIN_TARGETS[@]}" "${MAIN_AUX_TARGETS[@]}" "${CAVEAT_TARGETS[@]}"
      ;;
    caveat)
      printf '%s\n' "${CAVEAT_TARGETS[@]}"
      ;;
    diagnostic)
      printf '%s\n' "${DIAGNOSTIC_TARGETS[@]}"
      ;;
    calibration-gated|gemini-gated)
      printf '%s\n' "${CALIBRATION_GATED_TARGETS[@]}"
      ;;
    all-nonblocked)
      printf '%s\n' "${MAIN_TARGETS[@]}" "${MAIN_AUX_TARGETS[@]}" "${CAVEAT_TARGETS[@]}" "${DIAGNOSTIC_TARGETS[@]}" "${CALIBRATION_GATED_TARGETS[@]}"
      ;;
    *)
      echo "Unknown mode: $mode" >&2
      return 2
      ;;
  esac
}

join_targets_label() {
  local IFS=_
  echo "$*"
}

MODE="${QWENOMNI_STABLE_MODE:-$DEFAULT_MODE}"
VIDEO_MODELS=()
TARGETS=()
IDS=""
LIMIT=""
RUN_NAME_PREFIX="${RUN_NAME_PREFIX:-$DEFAULT_RUN_NAME_PREFIX}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$DEFAULT_OUTPUT_ROOT}"
MLLM_VIDEO_NUM_FRAMES="${MLLM_VIDEO_NUM_FRAMES:-${QWEN_VIDEO_NUM_FRAMES:-$DEFAULT_MLLM_VIDEO_NUM_FRAMES}}"
MLLM_MAX_TOKENS="${MLLM_MAX_TOKENS:-${QWEN_MAX_TOKENS:-$DEFAULT_MLLM_MAX_TOKENS}}"
MLLM_TIMEOUT_SEC_VALUE="${MLLM_TIMEOUT_SEC:-${QWEN_TIMEOUT_SEC:-$DEFAULT_MLLM_TIMEOUT_SEC}}"
MLLM_TEMPERATURE="${MLLM_TEMPERATURE:-${QWEN_TEMPERATURE:-$DEFAULT_MLLM_TEMPERATURE}}"
MLLM_WORKERS="${MLLM_WORKERS:-${QWEN_WORKERS:-$DEFAULT_MLLM_WORKERS}}"
RETRY_UNPARSED="${MLLM_RETRY_UNPARSED:-${QWEN_RETRY_UNPARSED:-$DEFAULT_RETRY_UNPARSED}}"
MLLM_RETRY_MAX_TOKENS="${MLLM_RETRY_MAX_TOKENS:-${QWEN_RETRY_MAX_TOKENS:-$DEFAULT_RETRY_MAX_TOKENS}}"
MLLM_RETRY_CHAT_TEMPLATE_KWARGS="${MLLM_RETRY_CHAT_TEMPLATE_KWARGS:-${QWEN_RETRY_CHAT_TEMPLATE_KWARGS:-$DEFAULT_RETRY_CHAT_TEMPLATE_KWARGS}}"
RUNTIME_PLAN="${QWENOMNI_RUNTIME_PLAN:-$DEFAULT_RUNTIME_PLAN}"
AT3_MAX_TOKENS="${AT3_MAX_TOKENS:-$DEFAULT_AT3_MAX_TOKENS}"
AT3_CHAT_TEMPLATE_KWARGS="${AT3_CHAT_TEMPLATE_KWARGS:-$DEFAULT_AT3_CHAT_TEMPLATE_KWARGS}"
STRICT_MISSING_VIDEO="$DEFAULT_STRICT_MISSING_VIDEO"
DRY_RUN=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      print_usage
      exit 0
      ;;
    --mode)
      MODE="$2"
      shift 2
      ;;
    --video-model-name|--model-name)
      VIDEO_MODELS+=("$2")
      shift 2
      ;;
    --video-model-names|--model-names)
      split_csv_into_array "$2" VIDEO_MODELS
      shift 2
      ;;
    --target)
      TARGETS+=("$2")
      shift 2
      ;;
    --targets)
      split_csv_into_array "$2" TARGETS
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
    --run-name-prefix)
      RUN_NAME_PREFIX="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --mllm-video-num-frames|--qwen-video-num-frames)
      MLLM_VIDEO_NUM_FRAMES="$2"
      shift 2
      ;;
    --mllm-max-tokens|--qwen-max-tokens)
      MLLM_MAX_TOKENS="$2"
      shift 2
      ;;
    --mllm-timeout-sec|--qwen-timeout-sec)
      MLLM_TIMEOUT_SEC_VALUE="$2"
      shift 2
      ;;
    --mllm-workers|--qwen-workers)
      MLLM_WORKERS="$2"
      shift 2
      ;;
    --retry-unparsed)
      RETRY_UNPARSED=1
      shift
      ;;
    --no-retry-unparsed)
      RETRY_UNPARSED=0
      shift
      ;;
    --mllm-retry-max-tokens|--qwen-retry-max-tokens)
      MLLM_RETRY_MAX_TOKENS="$2"
      shift 2
      ;;
    --mllm-retry-chat-template-kwargs|--qwen-retry-chat-template-kwargs)
      MLLM_RETRY_CHAT_TEMPLATE_KWARGS="$2"
      shift 2
      ;;
    --runtime-plan)
      RUNTIME_PLAN="$2"
      shift 2
      ;;
    --at3-max-tokens)
      AT3_MAX_TOKENS="$2"
      shift 2
      ;;
    --strict-missing-video)
      STRICT_MISSING_VIDEO=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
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

if [[ "${#VIDEO_MODELS[@]}" -eq 0 ]]; then
  split_csv_into_array "$DEFAULT_VIDEO_MODELS" VIDEO_MODELS
fi

if [[ "${#TARGETS[@]}" -eq 0 ]]; then
  while IFS= read -r target; do
    TARGETS+=("$target")
  done < <(targets_for_mode "$MODE")
fi

if [[ "${#TARGETS[@]}" -eq 0 ]]; then
  echo "No targets selected." >&2
  exit 2
fi

MLLM_BASE_URLS_VALUE="${MLLM_BASE_URLS:-${QWEN_BASE_URLS:-$DEFAULT_BASE_URLS}}"
MLLM_MODEL_VALUE="${MLLM_MODEL:-${QWEN_MODEL:-$DEFAULT_MLLM_MODEL}}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
TARGET_LABEL="$(join_targets_label "${TARGETS[@]}")"
TARGET_LABEL="${TARGET_LABEL//[^A-Za-z0-9_.-]/_}"

BASE_ARGS=(
  --run-mllm
  --no-run-expert
  --mllm-model "$MLLM_MODEL_VALUE"
  --mllm-api-format openai_chat
  --mllm-video-num-frames "$MLLM_VIDEO_NUM_FRAMES"
  --mllm-timeout-sec "$MLLM_TIMEOUT_SEC_VALUE"
  --mllm-temperature "$MLLM_TEMPERATURE"
  --mllm-workers "$MLLM_WORKERS"
  --output-root "$OUTPUT_ROOT"
)

if [[ -n "$IDS" ]]; then
  BASE_ARGS+=(--ids "$IDS")
fi
if [[ -n "$LIMIT" ]]; then
  BASE_ARGS+=(--limit "$LIMIT")
fi
if [[ "$STRICT_MISSING_VIDEO" == "1" ]]; then
  BASE_ARGS+=(--strict-missing-video)
fi
if [[ "$RETRY_UNPARSED" == "1" ]]; then
  BASE_ARGS+=(
    --mllm-retry-unparsed
    --mllm-retry-max-tokens "$MLLM_RETRY_MAX_TOKENS"
    --mllm-retry-chat-template-kwargs "$MLLM_RETRY_CHAT_TEMPLATE_KWARGS"
  )
fi
BASE_ARGS+=("${EXTRA_ARGS[@]}")

target_is_selected() {
  local needle="$1"
  local target
  for target in "${TARGETS[@]}"; do
    if [[ "$target" == "$needle" ]]; then
      return 0
    fi
  done
  return 1
}

build_runtime_groups() {
  GROUP_LABELS=()
  GROUP_MAX_TOKENS=()
  GROUP_CHAT_KWARGS=()
  GROUP_TARGETS=()

  local stable_at3_target="AT3_Contextual_Speech_Appropriateness"
  local global_chat_kwargs="${QWEN_CHAT_TEMPLATE_KWARGS:-${MLLM_CHAT_TEMPLATE_KWARGS:-}}"
  local rest_targets=()
  local target

  if [[ "$RUNTIME_PLAN" == "stable" ]] && target_is_selected "$stable_at3_target"; then
    GROUP_LABELS+=("at3_no_thinking")
    GROUP_MAX_TOKENS+=("$AT3_MAX_TOKENS")
    GROUP_CHAT_KWARGS+=("$AT3_CHAT_TEMPLATE_KWARGS")
    GROUP_TARGETS+=("$stable_at3_target")

    for target in "${TARGETS[@]}"; do
      if [[ "$target" != "$stable_at3_target" ]]; then
        rest_targets+=("$target")
      fi
    done
    if [[ "${#rest_targets[@]}" -gt 0 ]]; then
      GROUP_LABELS+=("default")
      GROUP_MAX_TOKENS+=("$MLLM_MAX_TOKENS")
      GROUP_CHAT_KWARGS+=("$global_chat_kwargs")
      GROUP_TARGETS+=("$(IFS=,; echo "${rest_targets[*]}")")
    fi
  elif [[ "$RUNTIME_PLAN" == "stable" || "$RUNTIME_PLAN" == "single" ]]; then
    GROUP_LABELS+=("default")
    GROUP_MAX_TOKENS+=("$MLLM_MAX_TOKENS")
    GROUP_CHAT_KWARGS+=("$global_chat_kwargs")
    GROUP_TARGETS+=("$(IFS=,; echo "${TARGETS[*]}")")
  else
    echo "Unknown runtime plan: $RUNTIME_PLAN" >&2
    exit 2
  fi
}

run_eval_group() {
  local video_model="$1"
  local group_label="$2"
  local group_targets_csv="$3"
  local group_max_tokens="$4"
  local group_chat_kwargs="$5"
  local run_name="$6"
  local group_targets=()
  local group_target_args=()
  local target

  split_csv_into_array "$group_targets_csv" group_targets
  for target in "${group_targets[@]}"; do
    group_target_args+=(--target "$target")
  done

  local cmd=(
    "$PYTHON_BIN" src/evaluate.py
    --video-model-name "$video_model"
    --run-name "$run_name"
    "${group_target_args[@]}"
    "${BASE_ARGS[@]}"
    --mllm-max-tokens "$group_max_tokens"
  )
  if [[ -n "$group_chat_kwargs" ]]; then
    cmd+=(--mllm-chat-template-kwargs "$group_chat_kwargs")
  fi

  echo
  echo "[Evaluate] video_model=$video_model group=$group_label targets=${group_targets[*]} run_name=$run_name"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'MLLM_BASE_URLS=%q MLLM_MODEL=%q ' "$MLLM_BASE_URLS_VALUE" "$MLLM_MODEL_VALUE"
    printf '%q ' "${cmd[@]}"
    echo
  else
    MLLM_BASE_URLS="$MLLM_BASE_URLS_VALUE" MLLM_MODEL="$MLLM_MODEL_VALUE" "${cmd[@]}"
  fi
}

build_runtime_groups

echo "[Config] mode=$MODE"
echo "[Config] runtime_plan=$RUNTIME_PLAN"
echo "[Config] video_models=${VIDEO_MODELS[*]}"
echo "[Config] targets=${TARGETS[*]}"
echo "[Config] mllm_model=$MLLM_MODEL_VALUE endpoints=$MLLM_BASE_URLS_VALUE"
echo "[Config] frames=$MLLM_VIDEO_NUM_FRAMES max_tokens=$MLLM_MAX_TOKENS workers=$MLLM_WORKERS"
echo "[Config] retry_unparsed=$RETRY_UNPARSED retry_max_tokens=$MLLM_RETRY_MAX_TOKENS retry_chat_template_kwargs=$MLLM_RETRY_CHAT_TEMPLATE_KWARGS"
for group_index in "${!GROUP_LABELS[@]}"; do
  echo "[Config] group=${GROUP_LABELS[$group_index]} targets=${GROUP_TARGETS[$group_index]} max_tokens=${GROUP_MAX_TOKENS[$group_index]} chat_template_kwargs=${GROUP_CHAT_KWARGS[$group_index]}"
done

for video_model in "${VIDEO_MODELS[@]}"; do
  for group_index in "${!GROUP_LABELS[@]}"; do
    run_name="${RUN_NAME_PREFIX}_${MODE}_${GROUP_LABELS[$group_index]}_${video_model}_${RUN_STAMP}"
    run_eval_group \
      "$video_model" \
      "${GROUP_LABELS[$group_index]}" \
      "${GROUP_TARGETS[$group_index]}" \
      "${GROUP_MAX_TOKENS[$group_index]}" \
      "${GROUP_CHAT_KWARGS[$group_index]}" \
      "$run_name"
  done
done
