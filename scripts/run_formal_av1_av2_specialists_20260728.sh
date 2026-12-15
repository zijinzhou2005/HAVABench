#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
SYNCNET_ROOT="${SYNCNET_ROOT:-$ROOT/videogen/syncnet_python}"
LIGHT_ASD_ROOT="${LIGHT_ASD_ROOT:-$ROOT/videogen/Light-ASD}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/formal_av_specialists_20260728/$(date -u +%Y%m%d_%H%M%S)}"
RUN_STAMP="${RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
VIDEO_MODELS=(ltx23 magi nava ovi)

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

for required in \
  "$PYTHON_BIN" \
  "$ROOT/scripts/run_syncnet_lipsync_expert.py" \
  "$SYNCNET_ROOT/data/syncnet_v2.model" \
  "$SYNCNET_ROOT/detectors/s3fd/weights/sfd_face.pth" \
  "$ROOT/scripts/run_light_asd_active_speaker_expert.py" \
  "$LIGHT_ASD_ROOT/Columbia_test.py" \
  "$LIGHT_ASD_ROOT/weight/finetuning_TalkSet.model" \
  "$LIGHT_ASD_ROOT/model/faceDetector/s3fd/sfd_face.pth"; do
  [[ -e "$required" ]] || {
    echo "Required AV specialist asset is unavailable: $required" >&2
    exit 1
  }
done

syncnet_command=(
  "$PYTHON_BIN"
  "$ROOT/scripts/run_syncnet_lipsync_expert.py"
  --video "{video}"
  --audio "{audio}"
  --model-dir "{model_dir}"
  --sample-id "{sample_id}"
)
printf -v syncnet_template '%q ' "${syncnet_command[@]}"
syncnet_template="${syncnet_template% }"

light_asd_command=(
  "$PYTHON_BIN"
  "$ROOT/scripts/run_light_asd_active_speaker_expert.py"
  --video "{video}"
  --audio "{audio}"
  --sample-json "{sample_json}"
  --model-dir "{model_dir}"
  --sample-id "{sample_id}"
)
printf -v light_asd_template '%q ' "${light_asd_command[@]}"
light_asd_template="${light_asd_template% }"

mkdir -p "$OUTPUT_ROOT/logs"
pids=()
for index in "${!VIDEO_MODELS[@]}"; do
  video_model="${VIDEO_MODELS[$index]}"
  CUDA_VISIBLE_DEVICES="$index" "$PYTHON_BIN" src/evaluate.py \
    --prompt-root data/prompts \
    --video-root data/videos \
    --image-root data/image \
    --video-model-name "$video_model" \
    --output-root "$OUTPUT_ROOT/av1" \
    --run-name "formal_syncnet_${video_model}_${RUN_STAMP}" \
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
    >"$OUTPUT_ROOT/logs/av1_${video_model}.log" 2>&1 &
  pids+=("$!")

  CUDA_VISIBLE_DEVICES="$((index + 4))" "$PYTHON_BIN" src/evaluate.py \
    --prompt-root data/prompts \
    --video-root data/videos \
    --image-root data/image \
    --video-model-name "$video_model" \
    --output-root "$OUTPUT_ROOT/av2" \
    --run-name "formal_light_asd_${video_model}_${RUN_STAMP}" \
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
    >"$OUTPUT_ROOT/logs/av2_${video_model}.log" 2>&1 &
  pids+=("$!")
done

failures=0
for pid in "${pids[@]}"; do
  wait "$pid" || failures=$((failures + 1))
done
if (( failures > 0 )); then
  echo "Formal AV specialist evaluation failed in $failures process(es)." >&2
  exit 1
fi

touch "$OUTPUT_ROOT/COMPLETED"
echo "[done] $OUTPUT_ROOT"
