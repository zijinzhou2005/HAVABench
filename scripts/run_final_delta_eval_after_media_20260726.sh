#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MEDIA_RUN_ROOT="${MEDIA_RUN_ROOT:-outputs/remaining_stale_regeneration_20260726/20260726_0345}"
OLD_RUN_ROOT="${OLD_RUN_ROOT:-outputs/final_open_eval_current_media_20260725/20260725_195544_formal}"
RUN_STAMP="${RUN_STAMP:-20260726_final_delta}"
RUN_ROOT="${RUN_ROOT:-outputs/final_open_eval_delta_20260726/$RUN_STAMP}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
QWEN_SNAPSHOT="${QWEN_SNAPSHOT:-$ROOT/models/MLLM/modelscope/Qwen3-Omni-30B-A3B-Thinking}"
QWEN_MODEL="${QWEN_MODEL:-qwen3-omni-30b-a3b-thinking}"
FULL_PROMPT_ROOT="${FULL_PROMPT_ROOT:-paper/aaai2027/artifacts/prompt_freeze_20260724/data/prompts}"
READY_PROMPT_ROOT="${READY_PROMPT_ROOT:-paper/aaai2027/artifacts/media_execution_plan_20260724/ready_prompt_root}"
WHISPER_BIN="${WHISPER_BIN:-whisper}"
WHISPER_MODEL_DIR="${WHISPER_MODEL_DIR:-$ROOT/models/expert_model/whisper}"
NISQA_REPO_DIR="${NISQA_REPO_DIR:-$ROOT/models/expert_model/nisqa/fe84f0f252abec382b24367d5b22498a7ce34dbb}"
CLAP_MODEL_DIR="${CLAP_MODEL_DIR:-$ROOT/models/expert_model/a2_clap}"
TESSERACT_BIN="${TESSERACT_BIN:-tesseract}"
TESSDATA_PREFIX="${TESSDATA_PREFIX:-/usr/share/tesseract-ocr/5/tessdata}"
BASE_PORT="${BASE_PORT:-8941}"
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

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1
export PYTHONUNBUFFERED=1
export TESSDATA_PREFIX

mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/expert_delta"
echo "[delta] waiting for verified media marker"
while [[ ! -s "$MEDIA_RUN_ROOT/ALL_MEDIA_VERIFIED" ]]; do
  sequence_pid=""
  if [[ -s "$MEDIA_RUN_ROOT/sequence.pid" ]]; then
    sequence_pid="$(cat "$MEDIA_RUN_ROOT/sequence.pid")"
  fi
  if [[ -n "$sequence_pid" ]] && ! kill -0 "$sequence_pid" 2>/dev/null; then
    echo "Media sequence exited before ALL_MEDIA_VERIFIED" >&2
    exit 1
  fi
  sleep 60
done

if [[ "$(nvidia-smi -L | wc -l)" != "8" ]]; then
  echo "Expected eight visible GPUs" >&2
  exit 1
fi
for required in \
  "$PYTHON_BIN" "$VLLM_BIN" "$WHISPER_BIN" "$TESSERACT_BIN"; do
  [[ -x "$required" ]] || { echo "Missing executable: $required" >&2; exit 1; }
done
for required in \
  "$QWEN_SNAPSHOT/config.json" \
  "$WHISPER_MODEL_DIR/tiny.pt" \
  "$NISQA_REPO_DIR/run_predict.py" \
  "$NISQA_REPO_DIR/weights/nisqa.tar" \
  "$NISQA_REPO_DIR/weights/nisqa_tts.tar" \
  "$CLAP_MODEL_DIR/config.json"; do
  [[ -f "$required" ]] || { echo "Missing model asset: $required" >&2; exit 1; }
done

old_expert_complete() {
  local model="$1"
  local metric="$2"
  local metric_root="$OLD_RUN_ROOT/expert_pipeline/expert/$model/expert/$metric"
  [[ -d "$metric_root" ]] && find "$metric_root" -name summary.json -print -quit | grep -q .
}

run_expert_metric() {
  local model="$1"
  local metric="$2"
  local prompt_root="$READY_PROMPT_ROOT"
  if [[ "$metric" == "V3_Motion_Continuity" ]]; then
    prompt_root="$FULL_PROMPT_ROOT"
  elif old_expert_complete "$model" "$metric"; then
    echo "[expert] reuse model=$model metric=$metric"
    return 0
  fi

  echo "[expert] run model=$model metric=$metric prompt_root=$prompt_root"
  "$PYTHON_BIN" src/evaluate.py \
    --prompt-root "$prompt_root" \
    --video-root data/videos \
    --image-root data/image \
    --video-model-name "$model" \
    --output-root "$RUN_ROOT/expert_delta" \
    --run-name "final_delta_expert_${model}_${metric}_${RUN_STAMP}" \
    --target "$metric" \
    --strict-missing-video \
    --no-run-mllm \
    --run-expert \
    --no-auto-download-experts \
    --run-whisper-asr \
    --whisper-bin "$WHISPER_BIN" \
    --whisper-model tiny \
    --whisper-model-dir "$WHISPER_MODEL_DIR" \
    --whisper-device cuda \
    --no-run-av1-lipsync-external \
    --no-run-av2-active-speaker-external \
    --no-run-av2-diarization \
    --no-run-av2-voice-binding-external \
    --no-run-avt5-ui-semantic-external \
    --run-nisqa \
    --nisqa-python-bin "$PYTHON_BIN" \
    --nisqa-repo-dir "$NISQA_REPO_DIR" \
    --nisqa-quality-model "$NISQA_REPO_DIR/weights/nisqa.tar" \
    --nisqa-tts-model "$NISQA_REPO_DIR/weights/nisqa_tts.tar" \
    --a2-clap-model-dir "$CLAP_MODEL_DIR" \
    --a2-clap-device cuda \
    --av3-event-clap-model-dir "$CLAP_MODEL_DIR" \
    --av3-event-clap-device cuda \
    --visible-text-ocr-engine tesseract \
    --visible-text-ocr-bin "$TESSERACT_BIN" \
    --visible-text-ocr-langs eng+chi_sim
}

run_expert_lane() {
  local model="$1"
  local gpu="$2"
  local failure_file="$RUN_ROOT/expert_failures_${model}.tsv"
  local failures=0
  printf 'video_model\tmetric_id\treturncode\n' >"$failure_file"
  for metric in "${EXPERT_METRICS[@]}"; do
    if CUDA_VISIBLE_DEVICES="$gpu" run_expert_metric "$model" "$metric"; then
      :
    else
      returncode=$?
      failures=$((failures + 1))
      printf '%s\t%s\t%s\n' "$model" "$metric" "$returncode" >>"$failure_file"
    fi
  done
  if (( failures > 0 )); then
    echo "[expert] model=$model failures=$failures" >&2
    return 1
  fi
  echo "[expert] model=$model complete"
}

stop_server() {
  if [[ -z "$SERVER_PID" ]] || ! kill -0 "$SERVER_PID" 2>/dev/null; then
    return
  fi
  kill -TERM "$SERVER_PID" 2>/dev/null || true
  for _ in $(seq 1 45); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      SERVER_PID=""
      return
    fi
    sleep 2
  done
  kill -KILL "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}
trap stop_server EXIT INT TERM

BASE_URLS=""
for index in 0 1 2 3; do
  [[ -n "$BASE_URLS" ]] && BASE_URLS+=","
  BASE_URLS+="http://127.0.0.1:$((BASE_PORT + index))"
done

start_qwen_server() {
  mkdir -p "$RUN_ROOT/vllm_logs"
  QWEN_MODEL_VARIANT=thinking \
  VLLM_BIN="$VLLM_BIN" \
  MODEL="$QWEN_SNAPSHOT" \
  SERVED_MODEL_NAME="$QWEN_MODEL" \
  PARALLEL_WORKERS=4 \
  GPU_IDS=4,5,6,7 \
  BASE_PORT="$BASE_PORT" \
  LOG_ROOT="$RUN_ROOT/vllm_logs/workers" \
  PREWARM_PROCESSOR=0 \
  bash scripts/serve_qwen3_omni_vllm.sh \
    >"$RUN_ROOT/vllm_logs/launcher.log" 2>&1 &
  SERVER_PID="$!"
  printf '%s\n' "$SERVER_PID" >"$RUN_ROOT/vllm_logs/launcher.pid"

  local deadline=$((SECONDS + 1800))
  while (( SECONDS < deadline )); do
    local healthy=0
    local urls=()
    local url
    IFS=',' read -r -a urls <<< "$BASE_URLS"
    for url in "${urls[@]}"; do
      if curl --noproxy '*' --fail --silent --max-time 5 "$url/v1/models" >/dev/null; then
        healthy=$((healthy + 1))
      fi
    done
    echo "[vLLM] healthy=$healthy/4"
    if (( healthy == 4 )); then
      return 0
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "Qwen server launcher exited during startup" >&2
      return 1
    fi
    sleep 10
  done
  echo "Timed out waiting for Qwen endpoints" >&2
  return 1
}

run_qwen_delta() {
  QWEN_BASE_URLS="$BASE_URLS" QWEN_MODEL="$QWEN_MODEL" \
  bash scripts/run_qwenomni_stable_eval.sh \
    --video-model-names ltx23,magi,nava,ovi \
    --target AT3_Contextual_Speech_Appropriateness \
    --run-name-prefix final_delta_at3 \
    --output-root "$RUN_ROOT/qwen_at3" \
    --mllm-workers 4 \
    --mllm-video-num-frames 128 \
    --mllm-max-tokens 512 \
    --mllm-timeout-sec 900 \
    --runtime-plan stable \
    --strict-missing-video \
    -- \
    --prompt-root "$FULL_PROMPT_ROOT" \
    --video-root data/videos \
    --image-root data/image

  bash scripts/run_qwen_specialized_metric_judge.sh \
    --metrics V3 \
    --prompt-root "$FULL_PROMPT_ROOT" \
    --video-root data/videos \
    --image-root data/image \
    --video-models ltx23,magi,nava,ovi \
    --base-urls "$BASE_URLS" \
    --model "$QWEN_MODEL" \
    --workers 4 \
    --num-frames 64 \
    --max-tokens 4096 \
    --timeout-sec 900 \
    --disable-thinking \
    --output-dir "$RUN_ROOT/qwen_v3_specialized"
}

expert_pids=()
for lane in "ltx23:0" "magi:1" "nava:2" "ovi:3"; do
  model="${lane%%:*}"
  gpu="${lane##*:}"
  run_expert_lane "$model" "$gpu" \
    >"$RUN_ROOT/logs/expert_${model}.log" 2>&1 &
  expert_pids+=("$!")
done

qwen_status=0
if start_qwen_server; then
  run_qwen_delta >"$RUN_ROOT/logs/qwen_delta.log" 2>&1 || qwen_status=$?
else
  qwen_status=$?
fi
stop_server

expert_status=0
for pid in "${expert_pids[@]}"; do
  wait "$pid" || expert_status=1
done

if (( qwen_status != 0 || expert_status != 0 )); then
  echo "Delta evaluation failed: qwen=$qwen_status expert=$expert_status" >&2
  exit 1
fi
printf 'completed_at_utc=%s\nqwen_at3=192\nqwen_v3=256\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  >"$RUN_ROOT/COMPLETED"
echo "[delta] completed run_root=$RUN_ROOT"
