from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import mimetypes
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests


DEFAULT_BASE_URL = "https://api.boyuerichdata.opensphereai.com/v1"
DEFAULT_MODEL = "gemini-3.1-flash-image-preview"
DATA_URI_RE = re.compile(
    r"data:(image/[A-Za-z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)",
    re.IGNORECASE,
)
BASE64_BODY_RE = re.compile(r"^[A-Za-z0-9+/=\s]+$")


@dataclass
class AttemptRecord:
    attempt: int
    ok: bool
    retryable: bool
    reason: str
    status_code: int | None = None
    error_type: str | None = None
    error_code: str | int | None = None
    response_excerpt: str | None = None
    delay_sec: float | None = None


@dataclass
class JobResult:
    sample_id: str
    numeric_id: int | None
    output_path: str
    response_path: str | None
    status: str
    attempts: list[AttemptRecord]
    final_reason: str | None = None


class ImageAPIError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_json: dict[str, Any] | None = None,
        response_text: str | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.response_json = response_json
        self.response_text = response_text
        self.retryable = retryable


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_from_repo(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (repo_root() / path).resolve()


def parse_id_selector(value: str | None) -> set[int] | None:
    if not value:
        return None
    selected: set[int] = set()
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            start_raw, end_raw = part.split("-", 1)
            start = int(start_raw)
            end = int(end_raw)
            if end < start:
                raise ValueError(f"Invalid id range: {part}")
            selected.update(range(start, end + 1))
        else:
            selected.add(int(part))
    return selected


def load_samples(path: Path) -> tuple[str, list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    metric_id = path.stem
    if isinstance(data, dict):
        metric_id = str(data.get("metric_id") or metric_id)
        samples = data.get("samples")
    else:
        samples = data
    if not isinstance(samples, list):
        raise ValueError(f"{path} must be a JSON list or an object with a `samples` list.")
    normalized: list[dict[str, Any]] = []
    for index, sample in enumerate(samples, start=1):
        if not isinstance(sample, dict):
            raise ValueError(f"Sample {index} must be a JSON object.")
        normalized.append(sample)
    return metric_id, normalized


def sample_numeric_id(sample: dict[str, Any]) -> int | None:
    value = sample.get("id")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def sample_display_id(sample: dict[str, Any], fallback_index: int) -> str:
    return str(sample.get("sample_id") or sample.get("id") or fallback_index)


def selected_jobs(samples: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    ids = parse_id_selector(args.ids)
    jobs: list[dict[str, Any]] = []
    for index, sample in enumerate(samples, start=1):
        numeric_id = sample_numeric_id(sample)
        if ids is not None and numeric_id not in ids:
            continue
        if args.start_id is not None and (numeric_id is None or numeric_id < args.start_id):
            continue
        if args.end_id is not None and (numeric_id is None or numeric_id > args.end_id):
            continue
        prompt = sample.get(args.prompt_field)
        image_path = sample.get(args.image_path_field)
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        if not isinstance(image_path, str) or not image_path.strip():
            continue
        if args.only_ti2v and str(sample.get("generation_mode", "")).lower() != "ti2v":
            continue
        jobs.append(sample)
    if args.limit is not None:
        jobs = jobs[: args.limit]
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard_index < num_shards")
    if args.num_shards > 1:
        jobs = [
            sample
            for position, sample in enumerate(jobs)
            if position % args.num_shards == args.shard_index
        ]
    return jobs


def parse_retry_statuses(text: str) -> set[int]:
    statuses: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if part:
            statuses.add(int(part))
    return statuses


def make_payload(args: argparse.Namespace, prompt: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if args.temperature is not None:
        payload["temperature"] = args.temperature
    if args.max_tokens is not None:
        payload["max_tokens"] = args.max_tokens
    return payload


def post_chat_completion(
    *,
    endpoint: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_sec: int,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=timeout_sec)
    except requests.RequestException as exc:
        raise ImageAPIError(
            f"request_exception: {exc}",
            retryable=True,
        ) from exc

    text = response.text.strip()
    parsed: dict[str, Any] | None = None
    try:
        raw = response.json()
        if isinstance(raw, dict):
            parsed = raw
    except ValueError:
        parsed = None

    if response.status_code >= 400:
        raise ImageAPIError(
            f"HTTP {response.status_code}: {text[:500]}",
            status_code=response.status_code,
            response_json=parsed,
            response_text=text,
        )

    if parsed is None:
        raise ImageAPIError(
            f"invalid_json_response: {text[:500]}",
            response_text=text,
            retryable=True,
        )
    return parsed


def response_error_fields(response_json: dict[str, Any] | None) -> tuple[str | None, str | int | None, str | None]:
    if not isinstance(response_json, dict):
        return None, None, None
    error = response_json.get("error")
    if not isinstance(error, dict):
        return None, None, None
    error_type = error.get("type")
    error_code = error.get("code")
    message = error.get("message")
    return (
        str(error_type) if error_type is not None else None,
        error_code,
        str(message) if message is not None else None,
    )


def is_transient_400(exc: ImageAPIError) -> bool:
    error_type, error_code, message = response_error_fields(exc.response_json)
    text = " ".join(str(part) for part in (error_type, error_code, message, exc.response_text) if part)
    transient_markers = (
        "bad_response_status_code",
        "openai_error",
        "upstream",
        "timeout",
        "temporarily",
    )
    return exc.status_code == 400 and any(marker in text.lower() for marker in transient_markers)


def is_retryable_error(exc: ImageAPIError, retry_statuses: set[int], retry_transient_400: bool) -> bool:
    if exc.retryable:
        return True
    if exc.status_code in retry_statuses:
        return True
    return retry_transient_400 and is_transient_400(exc)


def compute_delay(attempt: int, initial_delay_sec: float, max_delay_sec: float) -> float:
    base = initial_delay_sec * (2 ** max(0, attempt - 1))
    jitter = random.uniform(0.0, max(0.25, initial_delay_sec * 0.5))
    return min(max_delay_sec, base + jitter)


def strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return stripped


def normalize_base64_text(text: str) -> str:
    cleaned = "".join(text.split())
    missing_padding = (-len(cleaned)) % 4
    if missing_padding:
        cleaned += "=" * missing_padding
    return cleaned


def try_base64_decode(text: str) -> bytes | None:
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return None


def detect_image_mime_type(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    return None


def collect_string_values(node: Any) -> list[str]:
    if isinstance(node, str):
        return [node]
    values: list[str] = []
    if isinstance(node, list):
        for item in node:
            values.extend(collect_string_values(item))
    elif isinstance(node, dict):
        for value in node.values():
            values.extend(collect_string_values(value))
    return values


def decode_image_candidate(candidate: str) -> tuple[bytes, str | None] | None:
    candidate = strip_code_fence(candidate).strip()
    if not candidate:
        return None
    match = DATA_URI_RE.search(candidate)
    if match is not None:
        encoded = normalize_base64_text(match.group(2))
        data = try_base64_decode(encoded)
        if data is not None and detect_image_mime_type(data) is not None:
            return data, match.group(1).lower()
    if "base64," in candidate:
        candidate = candidate.split("base64,", maxsplit=1)[1]
    encoded = normalize_base64_text(candidate)
    if not encoded or not BASE64_BODY_RE.fullmatch(encoded):
        return None
    data = try_base64_decode(encoded)
    if data is None:
        return None
    mime_type = detect_image_mime_type(data)
    if mime_type is None:
        return None
    return data, mime_type


def extract_image(response: dict[str, Any]) -> tuple[bytes, str | None]:
    for candidate in collect_string_values(response):
        decoded = decode_image_candidate(candidate)
        if decoded is not None:
            return decoded
    raise ImageAPIError("no_image_base64_found", retryable=True)


def suffix_for_mime(mime_type: str | None) -> str:
    return {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/gif": ".gif",
        "image/webp": ".webp",
        "image/bmp": ".bmp",
    }.get(mime_type or "", ".bin")


def save_image_bytes(image_bytes: bytes, target_path: Path, *, convert_to_png: bool) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if convert_to_png and target_path.suffix.lower() == ".png":
        try:
            from PIL import Image

            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            image.save(target_path, format="PNG")
            return
        except Exception as exc:
            raise ImageAPIError(f"png_conversion_failed: {exc}", retryable=False) from exc
    target_path.write_bytes(image_bytes)


def target_path_for_sample(sample: dict[str, Any], args: argparse.Namespace) -> Path:
    raw = sample[args.image_path_field]
    path = Path(str(raw))
    if path.is_absolute():
        return path
    return resolve_from_repo(args.image_root) / path


def response_path_for_target(target_path: Path, response_root: Path) -> Path:
    return response_root / f"{target_path.stem}.response.json"


def attempt_record_from_error(
    *,
    attempt: int,
    exc: ImageAPIError,
    retryable: bool,
    delay_sec: float | None = None,
) -> AttemptRecord:
    error_type, error_code, message = response_error_fields(exc.response_json)
    excerpt = exc.response_text
    if excerpt is None and message is not None:
        excerpt = message
    if excerpt is not None:
        excerpt = excerpt[:1000]
    return AttemptRecord(
        attempt=attempt,
        ok=False,
        retryable=retryable,
        reason=str(exc),
        status_code=exc.status_code,
        error_type=error_type,
        error_code=error_code,
        response_excerpt=excerpt,
        delay_sec=delay_sec,
    )


def generate_one(
    *,
    sample: dict[str, Any],
    sample_index: int,
    args: argparse.Namespace,
    endpoint: str,
    api_key: str,
    response_root: Path,
    retry_statuses: set[int],
) -> JobResult:
    display_id = sample_display_id(sample, sample_index)
    numeric_id = sample_numeric_id(sample)
    target_path = target_path_for_sample(sample, args)
    response_path = response_path_for_target(target_path, response_root)

    if target_path.exists() and target_path.stat().st_size > 0 and not args.overwrite:
        return JobResult(
            sample_id=display_id,
            numeric_id=numeric_id,
            output_path=str(target_path),
            response_path=str(response_path) if response_path.exists() else None,
            status="skipped_exists",
            attempts=[],
        )

    prompt = str(sample[args.prompt_field]).strip()
    if args.prompt_suffix:
        prompt = f"{prompt.rstrip()} {args.prompt_suffix.strip()}"

    attempts: list[AttemptRecord] = []
    payload = make_payload(args, prompt)
    last_reason: str | None = None

    for attempt in range(1, args.max_attempts + 1):
        try:
            response = post_chat_completion(
                endpoint=endpoint,
                api_key=api_key,
                payload=payload,
                timeout_sec=args.timeout_sec,
            )
            image_bytes, mime_type = extract_image(response)
            if not target_path.suffix:
                target_path = target_path.with_suffix(suffix_for_mime(mime_type))
                response_path = response_path_for_target(target_path, response_root)
            save_image_bytes(image_bytes, target_path, convert_to_png=not args.no_convert_png)
            if args.save_responses:
                response_path.parent.mkdir(parents=True, exist_ok=True)
                response_path.write_text(
                    json.dumps(response, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            attempts.append(
                AttemptRecord(
                    attempt=attempt,
                    ok=True,
                    retryable=False,
                    reason=f"saved image, source_mime={mime_type}, bytes={len(image_bytes)}",
                )
            )
            return JobResult(
                sample_id=display_id,
                numeric_id=numeric_id,
                output_path=str(target_path),
                response_path=str(response_path) if args.save_responses else None,
                status="created",
                attempts=attempts,
            )
        except ImageAPIError as exc:
            retryable = is_retryable_error(exc, retry_statuses, args.retry_transient_400)
            last_reason = str(exc)
            if retryable and attempt < args.max_attempts:
                delay = compute_delay(
                    attempt=attempt,
                    initial_delay_sec=args.retry_initial_delay_sec,
                    max_delay_sec=args.retry_max_delay_sec,
                )
                attempts.append(
                    attempt_record_from_error(
                        attempt=attempt,
                        exc=exc,
                        retryable=True,
                        delay_sec=delay,
                    )
                )
                if not args.quiet:
                    print(
                        f"  retry {attempt + 1}/{args.max_attempts} in {delay:.1f}s: {exc}",
                        flush=True,
                    )
                time.sleep(delay)
                continue
            attempts.append(attempt_record_from_error(attempt=attempt, exc=exc, retryable=retryable))
            break

    return JobResult(
        sample_id=display_id,
        numeric_id=numeric_id,
        output_path=str(target_path),
        response_path=None,
        status="failed",
        attempts=attempts,
        final_reason=last_reason,
    )


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate TI2V reference images from HAVABench prompt JSON through a Gemini/OpenAI-compatible API.",
    )
    parser.add_argument("--prompt-json", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=Path("data/image"))
    parser.add_argument("--response-root", type=Path, default=Path("outputs/generated/image_api_responses"))
    parser.add_argument("--base-url", default=os.getenv("GEMINI_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=os.getenv("GEMINI_IMAGE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--api-key-env", default="GEMINI_API_KEY")
    parser.add_argument("--timeout-sec", type=int, default=int(os.getenv("GEMINI_TIMEOUT_SEC", "300")))
    parser.add_argument("--max-attempts", type=int, default=int(os.getenv("GEMINI_IMAGE_MAX_ATTEMPTS", "7")))
    parser.add_argument("--retry-initial-delay-sec", type=float, default=1.5)
    parser.add_argument("--retry-max-delay-sec", type=float, default=30.0)
    parser.add_argument(
        "--retry-statuses",
        default="408,409,429,500,502,503,504",
        help="Comma-separated HTTP statuses retried automatically.",
    )
    parser.add_argument(
        "--no-retry-transient-400",
        dest="retry_transient_400",
        action="store_false",
        help="Do not retry transient-looking 400 responses such as upstream bad_response_status_code.",
    )
    parser.set_defaults(retry_transient_400=True)
    parser.add_argument("--prompt-field", default="image_prompt")
    parser.add_argument("--image-path-field", default="image_path")
    parser.add_argument("--prompt-suffix", default="")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--ids", help="Comma-separated ids or ranges, e.g. 13,14,37-48.")
    parser.add_argument("--start-id", type=int)
    parser.add_argument("--end-id", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only-ti2v", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-responses", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-convert-png", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--num-shards", type=int, default=int(os.getenv("NUM_SHARDS", "1")))
    parser.add_argument("--shard-index", type=int, default=int(os.getenv("SHARD_INDEX", "0")))
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    prompt_json = resolve_from_repo(args.prompt_json)
    metric_id, samples = load_samples(prompt_json)
    jobs = selected_jobs(samples, args)
    response_root = resolve_from_repo(args.response_root) / metric_id
    summary_path = response_root / "summary.json"
    failures_path = response_root / "failures.jsonl"
    endpoint = f"{args.base_url.rstrip('/')}/chat/completions"
    retry_statuses = parse_retry_statuses(args.retry_statuses)

    print(f"Prompt JSON: {prompt_json}")
    print(f"Metric: {metric_id}")
    print(f"Selected image jobs: {len(jobs)}")
    print(f"Image root: {resolve_from_repo(args.image_root)}")
    print(f"Response root: {response_root}")
    print(f"Endpoint: {endpoint}")

    if args.dry_run:
        for index, sample in enumerate(jobs, start=1):
            target = target_path_for_sample(sample, args)
            print(f"  - {sample_display_id(sample, index)} -> {target}")
        return 0

    api_key = os.getenv(args.api_key_env, "").strip()
    if not api_key:
        print(
            f"Missing API key. Export {args.api_key_env}=... before running.",
            file=sys.stderr,
        )
        return 2

    results: list[JobResult] = []
    for index, sample in enumerate(jobs, start=1):
        display_id = sample_display_id(sample, index)
        target = target_path_for_sample(sample, args)
        if not args.quiet:
            print(f"[{index:03d}/{len(jobs):03d}] {display_id} -> {target}", flush=True)
        result = generate_one(
            sample=sample,
            sample_index=index,
            args=args,
            endpoint=endpoint,
            api_key=api_key,
            response_root=response_root,
            retry_statuses=retry_statuses,
        )
        results.append(result)
        if result.status == "failed":
            print(f"  FAILED {display_id}: {result.final_reason}", flush=True)
        elif not args.quiet:
            print(f"  {result.status}: {result.output_path}", flush=True)

    created = sum(1 for result in results if result.status == "created")
    skipped = sum(1 for result in results if result.status.startswith("skipped"))
    failed = sum(1 for result in results if result.status == "failed")
    summary = {
        "metric_id": metric_id,
        "prompt_json": str(prompt_json),
        "image_root": str(resolve_from_repo(args.image_root)),
        "endpoint": endpoint,
        "model": args.model,
        "selected": len(jobs),
        "created": created,
        "skipped": skipped,
        "failed": failed,
        "results": [
            {
                **{
                    key: value
                    for key, value in asdict(result).items()
                    if key != "attempts"
                },
                "attempts": [asdict(attempt) for attempt in result.attempts],
            }
            for result in results
        ],
    }
    write_json(summary_path, summary)

    failed_results = [result for result in results if result.status == "failed"]
    if failed_results:
        failures_path.parent.mkdir(parents=True, exist_ok=True)
        with failures_path.open("w", encoding="utf-8") as handle:
            for result in failed_results:
                handle.write(
                    json.dumps(
                        {
                            **{
                                key: value
                                for key, value in asdict(result).items()
                                if key != "attempts"
                            },
                            "attempts": [asdict(attempt) for attempt in result.attempts],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    print(
        json.dumps(
            {
                "selected": len(jobs),
                "created": created,
                "skipped": skipped,
                "failed": failed,
                "summary": str(summary_path),
                "failures": str(failures_path) if failed_results else None,
            },
            ensure_ascii=False,
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
