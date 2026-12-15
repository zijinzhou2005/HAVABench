#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PROMPT_GLOB="${PROMPT_GLOB:-data/prompts/*/*.json}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-4}"
export PARALLEL_WORKERS

mapfile -t prompt_jsons < <(find data/prompts -mindepth 2 -maxdepth 2 -type f -name "*.json" | sort)

if (( ${#prompt_jsons[@]} == 0 )); then
  echo "No prompt JSON files found." >&2
  exit 2
fi

for prompt_json in "${prompt_jsons[@]}"; do
  echo "[Images] $prompt_json"
  bash scripts/generate_images_gemini.sh --prompt-json "$prompt_json" "$@"
done
