from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import socket
import ssl
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_BASE_URL = "https://api.boyuerichdata.opensphereai.com/v1"
DEFAULT_MODEL = "gemini-3.1-pro-preview"
DEFAULT_ENDPOINT_PATH = "/v1/chat/completions"
DEFAULT_PROMPT = """Inspect the uploaded video itself, not the filename or any prior prompt.
Return valid JSON only with this schema:
{
  "visible_summary": "one concise sentence describing the visible scene",
  "main_person": "who is visible",
  "main_action": "what the visible person is doing",
  "setting": "where the scene appears to be",
  "camera_view": "shot type or framing",
  "visible_text": "any readable on-screen text or subtitles, or null",
  "confidence": "high|medium|low",
  "evidence": ["short visual evidence item 1", "short visual evidence item 2"],
  "possible_failure": "state if the video could not be inspected reliably, otherwise null"
}
Be conservative. If you cannot inspect the video, say so instead of guessing."""


CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke-test Gemini/OpenAI-compatible video understanding on one local mp4."
    )
    parser.add_argument("video_path", type=Path, help="Local video path to upload as a data URL.")
    parser.add_argument("--base-url", default=os.getenv("GEMINI_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=os.getenv("GEMINI_MLLM_MODEL", DEFAULT_MODEL))
    parser.add_argument("--endpoint-path", default=os.getenv("GEMINI_ENDPOINT_PATH", DEFAULT_ENDPOINT_PATH))
    parser.add_argument("--api-key-env", default="GEMINI_API_KEY")
    parser.add_argument(
        "--input-mode",
        choices=["sampled-frames", "video-url"],
        default=os.getenv("GEMINI_VIDEO_INPUT_MODE", "sampled-frames"),
        help="Use sampled frame images by default because many OpenAI-compatible Gemini proxies ignore video_url.",
    )
    parser.add_argument("--prompt", default=os.getenv("GEMINI_VIDEO_TEST_PROMPT", DEFAULT_PROMPT))
    parser.add_argument("--num-frames", type=int, default=int(os.getenv("GEMINI_VIDEO_NUM_FRAMES", "16")))
    parser.add_argument("--sampled-frames", type=int, default=int(os.getenv("GEMINI_SAMPLED_FRAMES", "6")))
    parser.add_argument("--timeout-sec", type=int, default=int(os.getenv("GEMINI_TIMEOUT_SEC", "180")))
    parser.add_argument("--max-tokens", type=int, default=int(os.getenv("GEMINI_MAX_TOKENS", "4096")))
    parser.add_argument("--temperature", type=float, default=float(os.getenv("GEMINI_TEMPERATURE", "0")))
    parser.add_argument("--output-json", type=Path, help="Optional path for the full response and parsed text.")
    parser.add_argument("--no-fail", action="store_true", help="Print structured error JSON and exit 0 on smoke-test failure.")
    return parser.parse_args()


def guess_mime_type(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    return mime_type or "application/octet-stream"


def data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{guess_mime_type(path)};base64,{encoded}"


def endpoint_url(base_url: str, endpoint_path: str) -> str:
    base = base_url.rstrip("/")
    path = endpoint_path if endpoint_path.startswith("/") else f"/{endpoint_path}"
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[len("/v1") :]
    return f"{base}{path}"


def run_command(command: list[str]) -> str:
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Required command not found: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip() or exc.stdout.strip()
        raise RuntimeError(f"Command failed: {' '.join(command)}\n{stderr}") from exc
    return completed.stdout


def probe_duration_sec(path: Path) -> float:
    output = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    data = json.loads(output)
    return float(data["format"]["duration"])


def sample_video_frames(video_path: Path, frame_count: int, output_dir: Path) -> list[Path]:
    duration = max(probe_duration_sec(video_path), 0.001)
    frame_count = max(frame_count, 1)
    frame_paths: list[Path] = []
    for index in range(frame_count):
        timestamp = min(duration - 0.001, duration * (index + 0.5) / frame_count)
        frame_path = output_dir / f"frame_{index + 1:03d}.jpg"
        run_command(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{timestamp:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(frame_path),
            ]
        )
        frame_paths.append(frame_path)
    return frame_paths


def build_content(args: argparse.Namespace, frame_paths: list[Path] | None) -> list[dict]:
    content: list[dict] = []
    if args.input_mode == "video-url":
        video_url = {"url": data_url(args.video_path)}
        if args.num_frames > 0:
            video_url["num_frames"] = args.num_frames
        content.append({"type": "video_url", "video_url": video_url})
    else:
        if not frame_paths:
            raise RuntimeError("sampled-frames mode requires extracted frame paths.")
        for frame_path in frame_paths:
            content.append({"type": "image_url", "image_url": {"url": data_url(frame_path)}})
    content.append({"type": "text", "text": args.prompt})
    return content


def build_payload(args: argparse.Namespace, frame_paths: list[Path] | None = None) -> dict:
    return {
        "model": args.model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a video understanding smoke-test model. "
                    "Inspect the provided video and answer from visible evidence only."
                ),
            },
            {
                "role": "user",
                "content": build_content(args, frame_paths),
            },
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }


def post_json(url: str, payload: dict, api_key: str, timeout_sec: int) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach Gemini endpoint: {exc}") from exc
    except (TimeoutError, socket.timeout, ssl.SSLError) as exc:
        raise RuntimeError(f"Failed to reach Gemini endpoint: {exc}") from exc
    return json.loads(body)


def classify_error(message: str) -> str:
    lowered = message.lower()
    if "no available channel" in lowered or "无可用渠道" in message or "distributor" in lowered:
        return "provider_channel_unavailable"
    if "http 403" in lowered and "no access to model" in lowered:
        return "model_access_denied"
    if "http 401" in lowered or "http 403" in lowered:
        return "auth_or_access_error"
    if "http 429" in lowered:
        return "quota_or_rate_limited"
    if "timed out" in lowered or "timeout" in lowered:
        return "network_or_provider_timeout"
    if "failed to reach" in lowered:
        return "network_error"
    return "error"


def write_and_print_result(result: dict, output_json: Path | None) -> None:
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def extract_text(response: dict) -> str:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def extract_finish_reason(response: dict) -> str | None:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    reason = choice.get("finish_reason")
    return reason if isinstance(reason, str) else None


def parse_json_text(text: str) -> dict | None:
    stripped = CODE_FENCE_RE.sub("", text.strip())
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def main() -> int:
    args = parse_args()
    if not args.video_path.is_file():
        raise SystemExit(f"Video not found: {args.video_path}")

    api_key = os.getenv("MLLM_API_KEY") or os.getenv(args.api_key_env)
    if not api_key:
        raise SystemExit(f"Missing API key. Set {args.api_key_env} or MLLM_API_KEY.")

    url = endpoint_url(args.base_url, args.endpoint_path)
    try:
        with tempfile.TemporaryDirectory(prefix="gemini_video_frames_") as tmp:
            frame_paths = None
            if args.input_mode == "sampled-frames":
                frame_paths = sample_video_frames(args.video_path, args.sampled_frames, Path(tmp))
            payload = build_payload(args, frame_paths)
            response = post_json(url, payload, api_key, args.timeout_sec)
    except Exception as exc:  # noqa: BLE001 - smoke test should preserve provider/network detail.
        message = str(exc)
        result = {
            "status": classify_error(message),
            "ok": False,
            "endpoint": url,
            "model": args.model,
            "video_path": str(args.video_path),
            "video_size_bytes": args.video_path.stat().st_size,
            "input_mode": args.input_mode,
            "num_frames_requested": args.num_frames,
            "sampled_frames": args.sampled_frames if args.input_mode == "sampled-frames" else None,
            "error": message,
        }
        write_and_print_result(result, args.output_json)
        return 0 if args.no_fail else 1

    raw_text = extract_text(response)
    parsed = parse_json_text(raw_text)
    finish_reason = extract_finish_reason(response)
    ok = bool(raw_text)
    result = {
        "status": "ok" if ok else "empty_text_response",
        "ok": ok,
        "endpoint": url,
        "model": response.get("model") or args.model,
        "video_path": str(args.video_path),
        "video_size_bytes": args.video_path.stat().st_size,
        "input_mode": args.input_mode,
        "num_frames_requested": args.num_frames,
        "sampled_frames": args.sampled_frames if args.input_mode == "sampled-frames" else None,
        "finish_reason": finish_reason,
        "raw_text": raw_text,
        "parsed": parsed,
        "advice": (
            None
            if ok
            else "The provider returned no text. If finish_reason is length, retry with a larger --max-tokens value before batch judging."
        ),
    }
    write_and_print_result(result, args.output_json)
    return 0 if ok or args.no_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
