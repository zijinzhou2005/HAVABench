#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON:-python3}"

if [[ -f "$ROOT/.env.local" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env.local"
  set +a
fi

PARALLEL_WORKERS="${PARALLEL_WORKERS:-1}"

if (( PARALLEL_WORKERS > 1 )); then
  pids=()
  for worker_index in $(seq 0 $((PARALLEL_WORKERS - 1))); do
    echo "[image worker $worker_index/$PARALLEL_WORKERS] start"
    (
      exec "$PYTHON_BIN" -m image_generation.gemini_images \
        "$@" \
        --num-shards "$PARALLEL_WORKERS" \
        --shard-index "$worker_index"
    ) &
    pids+=("$!")
  done

  status=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      status=1
    fi
  done
  exit "$status"
fi

exec "$PYTHON_BIN" -m image_generation.gemini_images "$@"
