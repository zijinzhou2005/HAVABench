#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

MODEL="${1:-}"
if [[ -z "$MODEL" ]]; then
  echo "Usage: $0 <ltx23|magi|nava|ovi>" >&2
  exit 2
fi

python agents/code/build_refined_regeneration_bundle_20260728.py
PROMPT_JSON="paper/aaai2027/artifacts/prompt_refinement_20260728/formal_refined_prompt_bundle_80.json"
export PROMPT_JSON
export IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
export OVERWRITE="${OVERWRITE:-1}"

case "$MODEL" in
  ltx23)
    export OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/ltx23}"
    bash scripts/generate_videos_ltx.sh
    ;;
  magi)
    export OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/magi}"
    bash scripts/generate_videos_davinci.sh
    ;;
  nava)
    export OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/nava}"
    bash scripts/generate_videos_nava.sh
    ;;
  ovi)
    export OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/ovi}"
    bash scripts/generate_videos_ovi.sh
    ;;
  *)
    echo "Unsupported model: $MODEL" >&2
    exit 2
    ;;
esac

python agents/code/build_prompt_media_regeneration_manifest_20260728.py
