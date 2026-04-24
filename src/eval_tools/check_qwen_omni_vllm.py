from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test a Qwen-Omni vLLM OpenAI-compatible endpoint.")
    parser.add_argument("--base-url", default=os.getenv("QWEN_BASE_URL", "http://127.0.0.1:8901"))
    parser.add_argument("--model", default=os.getenv("QWEN_MODEL", "Qwen/Qwen3-Omni-30B-A3B-Thinking"))
    parser.add_argument("--prompt", default="Who are you? Answer in one sentence.")
    parser.add_argument("--audio-path", type=Path)
    parser.add_argument("--video-path", type=Path)
    parser.add_argument("--timeout-sec", type=int, default=300)
    return parser.parse_args()


def guess_mime_type(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    return mime_type or "application/octet-stream"


def data_url(path: Path) -> str:
    return f"data:{guess_mime_type(path)};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def build_payload(args: argparse.Namespace) -> dict:
    content: list[dict] = []
    if args.video_path is not None:
        content.append({"type": "video_url", "video_url": {"url": data_url(args.video_path), "num_frames": 32}})
    if args.audio_path is not None:
        content.append({"type": "audio_url", "audio_url": {"url": data_url(args.audio_path)}})
    content.append({"type": "text", "text": args.prompt})
    return {
        "model": args.model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 512,
    }


def post_json(url: str, payload: dict, timeout_sec: int) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    return json.loads(body)


def main() -> None:
    args = parse_args()
    endpoint = f"{args.base_url.rstrip('/')}/v1/chat/completions"
    response = post_json(endpoint, build_payload(args), args.timeout_sec)
    print(json.dumps(response, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
