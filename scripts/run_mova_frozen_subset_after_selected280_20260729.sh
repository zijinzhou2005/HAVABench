#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-mova720_selected280}"
MODEL_LABEL="${MODEL_LABEL:-MOVA}"
PROMPT_ROOT="${PROMPT_ROOT:-outputs/mova_generation_20260727/selected280/eval_inputs/prompt_root}"
VIDEO_ROOT="${VIDEO_ROOT:-data/videos}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
GENERATION_ROOT="${GENERATION_ROOT:-outputs/mova_generation_20260727/selected280}"
GENERATION_EXIT="${GENERATION_EXIT:-$GENERATION_ROOT/selected280_client.exit}"
GENERATION_VIDEO_DIR="${GENERATION_VIDEO_DIR:-data/videos/mova720_selected280}"
GENERATION_EXPECTED_COUNT="${GENERATION_EXPECTED_COUNT:-280}"
SKIP_GENERATION_WAIT="${SKIP_GENERATION_WAIT:-0}"
SERVER_SESSION="${SERVER_SESSION:-havabench_mova_selected280_server}"
STOP_MOVA_SERVER="${STOP_MOVA_SERVER:-1}"
RUN_STAMP="${RUN_STAMP:-20260729_mova_frozen280}"
RUN_ROOT="${RUN_ROOT:-outputs/frozen_subset_routes_20260729/$RUN_STAMP}"
LEGACY_ROOT="${LEGACY_ROOT:-outputs/mova_selected280_evaluation_20260729/$RUN_STAMP/legacy}"
POLL_SEC="${POLL_SEC:-30}"
RUN_LEGACY_EVIDENCE="${RUN_LEGACY_EVIDENCE:-1}"

QWEN35_PYTHON="${QWEN35_PYTHON:-$ROOT/.venv-qwen35-20260728/bin/python}"
ASR_PYTHON="${ASR_PYTHON:-$ROOT/.venv-qwen3-asr-20260728/bin/python}"
EXPERT_PYTHON="${EXPERT_PYTHON:-python3}"
SYNCNET_ROOT="${SYNCNET_ROOT:-$ROOT/videogen/syncnet_python}"
LIGHT_ASD_ROOT="${LIGHT_ASD_ROOT:-$ROOT/videogen/Light-ASD}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

mkdir -p "$RUN_ROOT/logs"
printf '%s\n' "$$" >"$RUN_ROOT/driver.pid"

wait_for_generation() {
  if [[ "$SKIP_GENERATION_WAIT" != "1" ]]; then
    echo "[wait] generation exit: $GENERATION_EXIT"
    while [[ ! -f "$GENERATION_EXIT" ]]; do
      sleep "$POLL_SEC"
    done
    local status
    status="$(cat "$GENERATION_EXIT")"
    if [[ "$status" != "0" ]]; then
      echo "Generation failed with exit=$status" >&2
      exit 20
    fi
  fi
  local count
  count="$(find -L "$GENERATION_VIDEO_DIR" -type f -name '*.mp4' -size +1024c | wc -l)"
  if [[ "$count" != "$GENERATION_EXPECTED_COUNT" ]]; then
    echo "Expected $GENERATION_EXPECTED_COUNT videos under "
    echo "$GENERATION_VIDEO_DIR, found $count" >&2
    exit 21
  fi
  touch "$RUN_ROOT/GENERATION_MEDIA_GATE_PASSED"
}

stop_mova_server() {
  if [[ "$STOP_MOVA_SERVER" != "1" ]]; then
    return
  fi
  if tmux has-session -t "$SERVER_SESSION" 2>/dev/null; then
    tmux send-keys -t "$SERVER_SESSION" C-c || true
    for _ in $(seq 1 60); do
      tmux has-session -t "$SERVER_SESSION" 2>/dev/null || break
      sleep 2
    done
    tmux kill-session -t "$SERVER_SESSION" 2>/dev/null || true
  fi
  pkill -TERM -f "sglang serve .*MOVA-720p" 2>/dev/null || true
  for _ in $(seq 1 120); do
    if [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; then
      touch "$RUN_ROOT/MOVA_SERVER_STOPPED"
      return
    fi
    sleep 5
  done
  echo "Timed out waiting for MOVA GPU processes to exit." >&2
  exit 22
}

run_legacy_evidence() {
  if [[ "$RUN_LEGACY_EVIDENCE" != "1" ]]; then
    return
  fi
  SKIP_GENERATION_WAIT=1 \
  STOP_GENERATION_SERVER=0 \
  SKIP_RESULT_EXPORT=1 \
  MEDIA_EXPECTED_COUNT="$GENERATION_EXPECTED_COUNT" \
  EXPERT_METRICS_CSV="A1_Speech_Naturalness,A2_Timbre_Correctness,AT1_Text_Recall,AT2_Language_Intelligibility" \
  PROMPT_ROOT="$PROMPT_ROOT" \
  VIDEO_MODEL="$MODEL" \
  VIDEO_ROOT="$VIDEO_ROOT" \
  IMAGE_ROOT="$IMAGE_ROOT" \
  RUN_STAMP="$RUN_STAMP" \
  RUN_ROOT="$LEGACY_ROOT" \
  bash scripts/run_mova_selected80_eval_after_generation.sh \
    >"$RUN_ROOT/logs/legacy_pipeline.log" 2>&1
  touch "$RUN_ROOT/LEGACY_EVIDENCE_COMPLETED"
}

run_qwen35() {
  local output="$RUN_ROOT/qwen35_formal"
  local expected
  expected="$(expected_records 12)"
  NUM_SHARDS=8 \
  NUM_FRAMES=24 \
  MAX_NEW_TOKENS=768 \
  OUTPUT_DIR="$output" \
  bash scripts/run_qwen35_formal_route_evidence_20260728.sh \
    --prompt-root "$PROMPT_ROOT" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --video-models "$MODEL" \
    --allow-legacy-no-receipt
  "$QWEN35_PYTHON" - "$output/summary.json" "$expected" <<'PY'
import json
import sys
from pathlib import Path
summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = int(sys.argv[2])
assert summary["records"] == expected, summary
assert summary["ok"] == expected and summary["error"] == 0, summary
assert summary["route_results"] > 0, summary
PY
  touch "$RUN_ROOT/QWEN35_COMPLETED"
}

run_asr() {
  local output="$RUN_ROOT/qwen3_asr_formal"
  local expected
  expected="$(expected_records 11)"
  NUM_SHARDS=8 \
  BATCH_SIZE=4 \
  OUTPUT_DIR="$output" \
  PYTHON="$ASR_PYTHON" \
  bash scripts/run_qwen3_asr_formal_evidence_20260728.sh \
    --prompt-root "$PROMPT_ROOT" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --video-models "$MODEL" \
    --allow-legacy-no-receipt
  "$QWEN35_PYTHON" - "$output/summary.json" "$expected" <<'PY'
import json
import sys
from pathlib import Path
summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = int(sys.argv[2])
assert summary["records"] == expected, summary
assert summary["ok"] == expected and summary["error"] == 0, summary
PY
  touch "$RUN_ROOT/QWEN3_ASR_COMPLETED"
}

run_at3() {
  local output="$RUN_ROOT/qwen35_at3_semantic"
  local expected
  expected="$(expected_records 1)"
  NUM_SHARDS=1 \
  MAX_NEW_TOKENS=384 \
  ASR_RESULTS="$RUN_ROOT/qwen3_asr_formal/all_results.json" \
  OUTPUT_DIR="$output" \
  bash scripts/run_qwen35_at3_semantic_20260728.sh \
    --prompt-package "$PROMPT_ROOT/AT/AT3_Contextual_Speech_Appropriateness.json"
  "$QWEN35_PYTHON" - "$output/summary.json" "$expected" <<'PY'
import json
import sys
from pathlib import Path
summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = int(sys.argv[2])
assert summary["records"] == expected, summary
assert summary["ok"] == expected and summary["error"] == 0, summary
assert summary["route_results"] == expected, summary
PY
  touch "$RUN_ROOT/QWEN35_AT3_COMPLETED"
}

run_av_specialists() {
  local output="$RUN_ROOT/av1_av2_specialists"
  local syncnet_template
  local light_asd_template
  local syncnet_command=(
    "$EXPERT_PYTHON"
    "$ROOT/scripts/run_syncnet_lipsync_expert.py"
    --video "{video}"
    --audio "{audio}"
    --model-dir "{model_dir}"
    --sample-id "{sample_id}"
  )
  printf -v syncnet_template '%q ' "${syncnet_command[@]}"
  syncnet_template="${syncnet_template% }"
  local light_asd_command=(
    "$EXPERT_PYTHON"
    "$ROOT/scripts/run_light_asd_active_speaker_expert.py"
    --video "{video}"
    --audio "{audio}"
    --sample-json "{sample_json}"
    --model-dir "{model_dir}"
    --sample-id "{sample_id}"
  )
  printf -v light_asd_template '%q ' "${light_asd_command[@]}"
  light_asd_template="${light_asd_template% }"

  mkdir -p "$output/logs"
  CUDA_VISIBLE_DEVICES=0 "$EXPERT_PYTHON" src/evaluate.py \
    --prompt-root "$PROMPT_ROOT" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --video-model-name "$MODEL" \
    --output-root "$output/av1" \
    --run-name "frozen_syncnet_${MODEL}_${RUN_STAMP}" \
    --target AV1_Lip_Sync \
    --strict-missing-video \
    --run-expert \
    --no-run-mllm \
    --no-auto-download-experts \
    --av1-lipsync-external-command "$syncnet_template" \
    --av1-lipsync-external-model-dir "$SYNCNET_ROOT" \
    --av1-lipsync-external-score-field av1_lipsync_external_100 \
    --av1-lipsync-external-timeout-sec 900 \
    --av1-lipsync-external-cwd "$ROOT" \
    >"$output/logs/av1.log" 2>&1 &
  local av1_pid=$!

  CUDA_VISIBLE_DEVICES=1 "$EXPERT_PYTHON" src/evaluate.py \
    --prompt-root "$PROMPT_ROOT" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --video-model-name "$MODEL" \
    --output-root "$output/av2" \
    --run-name "frozen_light_asd_${MODEL}_${RUN_STAMP}" \
    --target AV2_Speaker_Attribution_Turn_Taking \
    --strict-missing-video \
    --run-expert \
    --no-run-mllm \
    --no-auto-download-experts \
    --no-run-whisper-asr \
    --no-run-av2-voice-binding-external \
    --av2-active-speaker-external-command "$light_asd_template" \
    --av2-active-speaker-external-model-dir "$LIGHT_ASD_ROOT" \
    --av2-active-speaker-external-score-field av2_active_speaker_external_100 \
    --av2-active-speaker-external-timeout-sec 1800 \
    --av2-active-speaker-external-cwd "$ROOT" \
    >"$output/logs/av2.log" 2>&1 &
  local av2_pid=$!

  local failures=0
  wait "$av1_pid" || failures=$((failures + 1))
  wait "$av2_pid" || failures=$((failures + 1))
  if (( failures > 0 )); then
    echo "AV1/AV2 specialist stage failed." >&2
    exit 30
  fi
  touch "$RUN_ROOT/AV1_AV2_SPECIALISTS_COMPLETED"
}

run_av3_specialists() {
  local output="$RUN_ROOT/av3_specialists"
  mkdir -p "$output/logs"
  "$EXPERT_PYTHON" src/evaluate.py \
    --prompt-root "$PROMPT_ROOT" \
    --video-root "$VIDEO_ROOT" \
    --image-root "$IMAGE_ROOT" \
    --video-model-name "$MODEL" \
    --output-root "$output" \
    --run-name "frozen_av3_${MODEL}_${RUN_STAMP}" \
    --target AV3_Action_Sync \
    --strict-missing-video \
    --run-expert \
    --no-run-mllm \
    --no-auto-download-experts \
    --av3-event-clap-device cpu \
    >"$output/logs/av3.log" 2>&1
  touch "$RUN_ROOT/AV3_SPECIALISTS_COMPLETED"
}

compile_routes() {
  local expected
  expected="$(expected_records 20)"
  "$QWEN35_PYTHON" src/eval_tools/compile_frozen_subset_routes_20260729.py \
    --run-root "$RUN_ROOT" \
    --legacy-root "$LEGACY_ROOT" \
    --prompt-root "$PROMPT_ROOT" \
    --model "$MODEL" \
    --model-label "$MODEL_LABEL" \
    --output-dir "$RUN_ROOT/compiled" \
    >"$RUN_ROOT/logs/compile.log" 2>&1
  "$QWEN35_PYTHON" - "$RUN_ROOT/compiled/manifest.json" "$expected" <<'PY'
import json
import sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = int(sys.argv[2])
assert manifest["metrics"] == 20, manifest
assert manifest["evaluated_videos"] == expected, manifest
assert manifest["usable_route_results"] == expected, manifest
assert manifest["unusable_route_results"] == 0, manifest
PY
  touch "$RUN_ROOT/FROZEN_ROUTES_COMPILED"
}

expected_records() {
  local metric_count="$1"
  "$QWEN35_PYTHON" - "$PROMPT_ROOT/manifest.json" "$metric_count" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(int(manifest["rows_per_metric"]) * int(sys.argv[2]))
PY
}

wait_for_generation
stop_mova_server
run_legacy_evidence
run_qwen35
run_asr
run_at3
run_av_specialists
run_av3_specialists
compile_routes
touch "$RUN_ROOT/COMPLETED"
echo "[done] $RUN_ROOT"
