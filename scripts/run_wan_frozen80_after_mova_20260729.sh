#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MOVA_RUN="${MOVA_RUN:-outputs/frozen_subset_routes_20260729/20260729_mova_frozen80}"
MODEL="${MODEL:-wan27}"
MODEL_LABEL="${MODEL_LABEL:-Wan 2.7}"
INPUT_ROOT="${INPUT_ROOT:-outputs/closed_api_evaluation_20260728/model_specific80_inputs/$MODEL}"
PROMPT_ROOT="${PROMPT_ROOT:-$INPUT_ROOT/prompt_root}"
VIDEO_ROOT="${VIDEO_ROOT:-$INPUT_ROOT/video_root}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
RUN_STAMP="${RUN_STAMP:-20260729_wan27_frozen80}"
RUN_ROOT="${RUN_ROOT:-outputs/frozen_subset_routes_20260729/$RUN_STAMP}"
LEGACY_ROOT="${LEGACY_ROOT:-$RUN_ROOT/legacy}"
POLL_SEC="${POLL_SEC:-60}"
CONTINUE_MOVA_FULL="${CONTINUE_MOVA_FULL:-0}"
MEDIA_EXPECTED_COUNT="${MEDIA_EXPECTED_COUNT:-80}"
PAPER_REQUIRE="${PAPER_REQUIRE:-mova wan27}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

mkdir -p "$RUN_ROOT/logs"
printf '%s\n' "$$" >"$RUN_ROOT/driver.pid"

echo "[wait] MOVA frozen subset evaluation"
while [[ ! -f "$MOVA_RUN/COMPLETED" ]]; do
  if [[ -f "$MOVA_RUN/driver.exit" ]] && [[ "$(cat "$MOVA_RUN/driver.exit")" != "0" ]]; then
    echo "MOVA frozen subset evaluation failed." >&2
    exit 20
  fi
  sleep "$POLL_SEC"
done

count="$(find -L "$VIDEO_ROOT/$MODEL" -type f -name '*.mp4' -size +1024c | wc -l)"
if [[ "$count" != "$MEDIA_EXPECTED_COUNT" ]]; then
  echo "$MODEL_LABEL media gate failed: expected $MEDIA_EXPECTED_COUNT, found $count." >&2
  exit 21
fi
touch "$RUN_ROOT/MEDIA_GATE_PASSED"

SKIP_GENERATION_WAIT=1 \
STOP_GENERATION_SERVER=0 \
SKIP_RESULT_EXPORT=1 \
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

MODEL="$MODEL" \
MODEL_LABEL="$MODEL_LABEL" \
PROMPT_ROOT="$PROMPT_ROOT" \
VIDEO_ROOT="$VIDEO_ROOT" \
IMAGE_ROOT="$IMAGE_ROOT" \
LEGACY_ROOT="$LEGACY_ROOT" \
RUN_STAMP="$RUN_STAMP" \
RUN_ROOT="$RUN_ROOT" \
SKIP_GENERATION_WAIT=1 \
GENERATION_VIDEO_DIR="$VIDEO_ROOT/$MODEL" \
GENERATION_EXPECTED_COUNT=80 \
STOP_MOVA_SERVER=0 \
bash scripts/run_mova_frozen_subset_after_selected280_20260729.sh \
  >"$RUN_ROOT/logs/frozen_pipeline.log" 2>&1

QWEN35_PYTHON="${QWEN35_PYTHON:-$ROOT/.venv-qwen35-20260728/bin/python}"
read -r -a paper_require_models <<<"$PAPER_REQUIRE"
"$QWEN35_PYTHON" \
  paper/aaai2027/scripts/export_extension_subset_results_20260729.py \
  --require "${paper_require_models[@]}" \
  >"$RUN_ROOT/logs/export_extension_results.log" 2>&1
touch "$RUN_ROOT/PAPER_RESULTS_EXPORTED"

bash paper/aaai2027/build.sh >"$RUN_ROOT/logs/build_paper.log" 2>&1
cp paper/aaai2027/build/main.pdf HAVABench_AAAI2027.pdf
cp paper/aaai2027/build/supplement.pdf HAVABench_AAAI2027_supplement.pdf
touch "$RUN_ROOT/PAPER_ARTIFACTS_BUILT"

if [[ "$CONTINUE_MOVA_FULL" == "1" ]]; then
  bash scripts/start_mova_full1328_continuation_remote.sh \
    >"$RUN_ROOT/logs/start_mova_full1328.log" 2>&1
  touch "$RUN_ROOT/MOVA_FULL1328_CONTINUATION_STARTED"
fi

touch "$RUN_ROOT/COMPLETED"
echo "[done] $RUN_ROOT"
