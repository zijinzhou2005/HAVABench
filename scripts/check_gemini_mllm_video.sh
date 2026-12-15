#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# shellcheck source=gemini_env.sh
source "$ROOT/scripts/gemini_env.sh"

VIDEO_PATH="${1:-data/videos/ltx23/A/A1_Speech_Naturalness/A1_001.mp4}"
GEMINI_BASE_URL="${GEMINI_BASE_URL:-https://api.boyuerichdata.opensphereai.com/v1}"
GEMINI_MLLM_MODEL="${GEMINI_MLLM_MODEL:-gemini-3.1-pro-preview}"
GEMINI_ENDPOINT_PATH="${GEMINI_ENDPOINT_PATH:-/v1/chat/completions}"
GEMINI_VIDEO_NUM_FRAMES="${GEMINI_VIDEO_NUM_FRAMES:-8}"
GEMINI_TIMEOUT_SEC="${GEMINI_TIMEOUT_SEC:-180}"
GEMINI_MAX_TOKENS="${GEMINI_MAX_TOKENS:-4096}"

if [[ -z "${GEMINI_API_KEY:-}" && -z "${MLLM_API_KEY:-}" ]]; then
  echo "Missing API key. Set GEMINI_API_KEY in .env.local or export MLLM_API_KEY." >&2
  exit 2
fi
if [[ ! -f "$VIDEO_PATH" ]]; then
  echo "Video not found: $VIDEO_PATH" >&2
  exit 2
fi

export MLLM_API_KEY="${MLLM_API_KEY:-$GEMINI_API_KEY}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

python3 - "$VIDEO_PATH" <<'PY'
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from eval_lib.mllm_qwen import QwenOmniClient, QwenOmniConfig
from eval_lib.video_io import PreparedMedia


video_path = Path(sys.argv[1])
sample = {
    "id": 1,
    "dimension": "V",
    "metric": "GeminiVideoUploadSmoke",
    "prompt": "A generated benchmark video clip.",
    "video_path": str(video_path),
    "video_name": video_path.name,
    "image_path": None,
    "judge_input_modality": "video",
    "questions": [
        {
            "id": "Q1",
            "text": (
                "Video only: can you inspect the uploaded video and determine whether the visual "
                "content is decodable? Choose A. Fully visible and decodable / B. Partially visible "
                "or uncertain / C. Not decodable, then briefly explain."
            ),
        }
    ],
}

client = QwenOmniClient(
    QwenOmniConfig(
        base_url=os.environ.get(
            "GEMINI_BASE_URL",
            "https://api.boyuerichdata.opensphereai.com/v1",
        ),
        model=os.environ.get("GEMINI_MLLM_MODEL", "gemini-3.1-pro-preview"),
        endpoint_path=os.environ.get("GEMINI_ENDPOINT_PATH", "/v1/chat/completions"),
        timeout_sec=int(os.environ.get("GEMINI_TIMEOUT_SEC", "180")),
        api_key=os.environ.get("MLLM_API_KEY"),
        max_tokens=int(os.environ.get("GEMINI_MAX_TOKENS", "4096")),
        temperature=0.0,
        video_num_frames=int(os.environ.get("GEMINI_VIDEO_NUM_FRAMES", "8")),
    )
)
result = client.evaluate_sample(sample, PreparedMedia(modality="video", video_path=video_path))
print(json.dumps(result, ensure_ascii=False, indent=2))
PY
