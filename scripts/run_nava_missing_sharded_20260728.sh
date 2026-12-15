#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SHARD_ROOT="${SHARD_ROOT:-agents/local/nava_missing26_shards_20260728}"
RUN_ROOT="${RUN_ROOT:-outputs/nava_missing26_sharded_20260728}"
CONTROLLER_PYTHON="${CONTROLLER_PYTHON:-python3}"
NAVA_PYTHON="${NAVA_PYTHON:-python3}"
SESSION_PREFIX="${SESSION_PREFIX:-havabench_nava_missing}"
GPU_COUNT="${GPU_COUNT:-8}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/exits"
rm -f "$RUN_ROOT/exit_code" "$RUN_ROOT"/exits/gpu_*.exit
"$CONTROLLER_PYTHON" agents/code/build_nava_missing_shards_20260728.py \
  --output-root "$SHARD_ROOT" \
  --shards "$GPU_COUNT" \
  >"$RUN_ROOT/shard_build.log"

missing_count="$("$CONTROLLER_PYTHON" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["missing_media"])' \
  "$SHARD_ROOT/summary.json")"
if [[ "$missing_count" == "0" ]]; then
  printf '0\n' >"$RUN_ROOT/exit_code"
  echo "[NAVA] no formal media are missing"
  exit 0
fi

for gpu in $(seq 0 $((GPU_COUNT - 1))); do
  shard="$SHARD_ROOT/shard_$(printf '%02d' "$gpu").json"
  shard_size="$("$CONTROLLER_PYTHON" -c \
    'import json,sys; print(len(json.load(open(sys.argv[1]))["samples"]))' \
    "$shard")"
  if [[ "$shard_size" == "0" ]]; then
    printf '0\n' >"$RUN_ROOT/exits/gpu_${gpu}.exit"
    continue
  fi
  session="${SESSION_PREFIX}_${gpu}"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "tmux session already exists: $session" >&2
    exit 2
  fi
  command=$(
    printf '%q ' \
      env \
      "CUDA_VISIBLE_DEVICES=$gpu" \
      "PYTHON=$CONTROLLER_PYTHON" \
      "NAVA_PYTHON_BIN=$NAVA_PYTHON" \
      "PROMPT_JSON=$shard" \
      "OUTPUT_ROOT=data/videos/nava" \
      "OVERWRITE=1" \
      "PARALLEL_MODE=ddp" \
      "NPROC_PER_NODE=1" \
      "MASTER_PORT=$((29620 + gpu))" \
      bash scripts/generate_videos_nava.sh
  )
  worker=$(
    printf 'set -o pipefail; cd %q; %s >%q 2>&1; status=$?; printf "%%s\\n" "$status" >%q; exit "$status"' \
      "$ROOT" \
      "$command" \
      "$RUN_ROOT/logs/gpu_${gpu}.log" \
      "$RUN_ROOT/exits/gpu_${gpu}.exit"
  )
  tmux new-session -d -s "$session" "bash -lc $(printf '%q' "$worker")"
  echo "[NAVA] gpu=$gpu samples=$shard_size session=$session"
done

status=0
while true; do
  active=0
  for gpu in $(seq 0 $((GPU_COUNT - 1))); do
    if tmux has-session -t "${SESSION_PREFIX}_${gpu}" 2>/dev/null; then
      active=$((active + 1))
    fi
  done
  if [[ "$active" == "0" ]]; then
    break
  fi
  sleep 20
done

for gpu in $(seq 0 $((GPU_COUNT - 1))); do
  exit_file="$RUN_ROOT/exits/gpu_${gpu}.exit"
  if [[ ! -s "$exit_file" || "$(<"$exit_file")" != "0" ]]; then
    status=1
    echo "[NAVA] gpu=$gpu failed; inspect $RUN_ROOT/logs/gpu_${gpu}.log" >&2
  fi
done

"$CONTROLLER_PYTHON" agents/code/build_nava_missing_shards_20260728.py \
  --output-root "$SHARD_ROOT" \
  --shards "$GPU_COUNT" \
  >"$RUN_ROOT/final_audit.log"
remaining="$("$CONTROLLER_PYTHON" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["missing_media"])' \
  "$SHARD_ROOT/summary.json")"
if [[ "$remaining" != "0" ]]; then
  status=1
  echo "[NAVA] formal media still missing: $remaining" >&2
fi
printf '%s\n' "$status" >"$RUN_ROOT/exit_code"
exit "$status"
