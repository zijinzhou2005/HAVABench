from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = "https://api.boyuerichdata.opensphereai.com/v1"
DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_ENDPOINT_PATH = "/v1/chat/completions"
PROXY_ENV_NAMES = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
)


@dataclass(frozen=True)
class AttemptResult:
    status: str
    ok: bool
    proxy_mode: str
    endpoint: str
    model: str
    elapsed_sec: float
    http_status: int | None = None
    message: str | None = None
    finish_reason: str | None = None
    response_text: str | None = None
    raw_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ok": self.ok,
            "proxy_mode": self.proxy_mode,
            "endpoint": self.endpoint,
            "model": self.model,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "http_status": self.http_status,
            "message": self.message,
            "finish_reason": self.finish_reason,
            "response_text": self.response_text,
            "raw_error": self.raw_error,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Low-cost Gemini/OpenAI-compatible API health check. It sends one tiny text "
            "chat request and classifies auth, quota/rate, provider channel, and network errors."
        )
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--endpoint-path", default=None)
    parser.add_argument("--api-key-env", default="GEMINI_API_KEY")
    parser.add_argument(
        "--config-file",
        type=Path,
        help=(
            "Optional local config file with api_key=..., base_url=..., and model=... lines. "
            "When provided, config values override environment defaults but not explicit CLI options."
        ),
    )
    parser.add_argument("--timeout-sec", type=int, default=int(os.getenv("GEMINI_HEALTH_TIMEOUT_SEC", "30")))
    parser.add_argument("--max-tokens", type=int, default=int(os.getenv("GEMINI_HEALTH_MAX_TOKENS", "256")))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--prompt",
        default="Reply with exactly OK if this text-only API request is working.",
    )
    parser.add_argument(
        "--proxy-mode",
        choices=("auto", "inherit", "direct"),
        default=os.getenv("GEMINI_HEALTH_PROXY_MODE", "auto"),
        help=(
            "inherit uses current proxy env; direct unsets proxy env for the request; "
            "auto first inherits and retries direct only after a network/timeout failure."
        ),
    )
    parser.add_argument("--output-json", type=Path, help="Optional path to write the health result JSON.")
    parser.add_argument("--no-fail", action="store_true", help="Always exit 0 after printing JSON status.")
    return parser.parse_args()


def endpoint_url(base_url: str, endpoint_path: str) -> str:
    base = base_url.rstrip("/")
    path = endpoint_path if endpoint_path.startswith("/") else f"/{endpoint_path}"
    if base.endswith("/v1") and path.startswith("/v1/"):
        path = path[len("/v1") :]
    return f"{base}{path}"


def proxy_env_snapshot() -> dict[str, str]:
    return {name: os.environ[name] for name in PROXY_ENV_NAMES if os.environ.get(name)}


def load_config_file(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    if not path.is_file():
        raise SystemExit(f"Config file not found: {path}")
    config: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, value = line.split("=", 1)
            key = key.strip().lower()
            value = value.strip()
            if key in {"api_key", "base_url", "model", "endpoint_path"} and value:
                config[key] = value
        elif line.startswith("sk-"):
            config["api_key"] = line
    return config


def fill_defaults(args: argparse.Namespace, config: dict[str, str]) -> None:
    args.base_url = args.base_url or config.get("base_url") or os.getenv("GEMINI_BASE_URL") or DEFAULT_BASE_URL
    args.model = args.model or config.get("model") or os.getenv("GEMINI_MLLM_MODEL") or DEFAULT_MODEL
    args.endpoint_path = (
        args.endpoint_path
        or config.get("endpoint_path")
        or os.getenv("GEMINI_ENDPOINT_PATH")
        or DEFAULT_ENDPOINT_PATH
    )


@contextlib.contextmanager
def proxy_mode_env(mode: str):
    old = {name: os.environ.get(name) for name in PROXY_ENV_NAMES}
    try:
        if mode == "direct":
            for name in PROXY_ENV_NAMES:
                os.environ.pop(name, None)
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": args.prompt,
            }
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }


def extract_error_message(body: str) -> str:
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return body[:1000]
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
        message = data.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
    return body[:1000]


def classify_http_error(status_code: int, body: str) -> str:
    lowered = body.lower()
    if status_code in {401, 403}:
        if "no access to model" in lowered or "model_not_found" in lowered:
            return "model_access_denied"
        return "auth_or_access_error"
    if status_code == 429:
        if any(token in lowered for token in ("quota", "billing", "balance", "resource exhausted", "insufficient")):
            return "quota_or_balance_exhausted"
        return "rate_limited"
    if status_code == 503:
        if (
            "no available channel" in lowered
            or "无可用渠道" in body
            or "distributor" in lowered
            or "channel" in lowered
        ):
            return "provider_channel_unavailable"
        return "provider_unavailable"
    if status_code >= 500:
        return "provider_server_error"
    if status_code >= 400:
        return "bad_request_or_access_error"
    return "http_error"


def classify_network_error(exc: BaseException) -> str:
    text = str(exc).lower()
    if isinstance(exc, (TimeoutError, socket.timeout)) or "timed out" in text or "timeout" in text:
        return "network_timeout"
    if isinstance(exc, ssl.SSLError):
        return "network_ssl_error"
    if "connection refused" in text or "name or service not known" in text or "temporary failure" in text:
        return "network_connection_error"
    return "network_error"


def extract_choice_text(data: dict[str, Any]) -> tuple[str, str | None]:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", None
    first = choices[0]
    if not isinstance(first, dict):
        return "", None
    finish_reason = first.get("finish_reason")
    message = first.get("message")
    if not isinstance(message, dict):
        return "", finish_reason if isinstance(finish_reason, str) else None
    content = message.get("content")
    if isinstance(content, str):
        return content.strip(), finish_reason if isinstance(finish_reason, str) else None
    if isinstance(content, list):
        parts = [item.get("text", "") for item in content if isinstance(item, dict)]
        return "\n".join(part for part in parts if isinstance(part, str)).strip(), finish_reason if isinstance(finish_reason, str) else None
    return "", finish_reason if isinstance(finish_reason, str) else None


def run_attempt(args: argparse.Namespace, *, proxy_mode: str, api_key: str) -> AttemptResult:
    url = endpoint_url(args.base_url, args.endpoint_path)
    payload = build_payload(args)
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
    start = time.monotonic()
    try:
        with proxy_mode_env(proxy_mode):
            with urllib.request.urlopen(request, timeout=args.timeout_sec) as response:
                body = response.read().decode("utf-8", errors="replace")
        elapsed = time.monotonic() - start
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        elapsed = time.monotonic() - start
        return AttemptResult(
            status=classify_http_error(exc.code, body),
            ok=False,
            proxy_mode=proxy_mode,
            endpoint=url,
            model=args.model,
            elapsed_sec=elapsed,
            http_status=exc.code,
            message=extract_error_message(body),
            raw_error=body[:2000],
        )
    except (urllib.error.URLError, TimeoutError, socket.timeout, ssl.SSLError, OSError) as exc:
        elapsed = time.monotonic() - start
        reason = getattr(exc, "reason", exc)
        return AttemptResult(
            status=classify_network_error(reason if isinstance(reason, BaseException) else exc),
            ok=False,
            proxy_mode=proxy_mode,
            endpoint=url,
            model=args.model,
            elapsed_sec=elapsed,
            message=str(reason),
            raw_error=repr(exc),
        )

    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return AttemptResult(
            status="invalid_json_response",
            ok=False,
            proxy_mode=proxy_mode,
            endpoint=url,
            model=args.model,
            elapsed_sec=elapsed,
            message="API returned non-JSON response.",
            raw_error=body[:2000],
        )
    if not isinstance(data, dict):
        return AttemptResult(
            status="invalid_response_shape",
            ok=False,
            proxy_mode=proxy_mode,
            endpoint=url,
            model=args.model,
            elapsed_sec=elapsed,
            message=f"Expected JSON object, got {type(data).__name__}.",
            raw_error=body[:2000],
        )
    text, finish_reason = extract_choice_text(data)
    if not text:
        return AttemptResult(
            status="empty_text_response",
            ok=False,
            proxy_mode=proxy_mode,
            endpoint=url,
            model=data.get("model") or args.model,
            elapsed_sec=elapsed,
            finish_reason=finish_reason,
            message="API returned JSON but no assistant text content.",
            raw_error=body[:2000],
        )
    return AttemptResult(
        status="ok",
        ok=True,
        proxy_mode=proxy_mode,
        endpoint=url,
        model=data.get("model") or args.model,
        elapsed_sec=elapsed,
        finish_reason=finish_reason,
        response_text=text,
    )


def exit_code_for_status(status: str) -> int:
    if status == "ok":
        return 0
    if status == "provider_channel_unavailable":
        return 3
    if status in {"quota_or_balance_exhausted", "rate_limited"}:
        return 4
    if status in {"model_access_denied", "auth_or_access_error", "bad_request_or_access_error"}:
        return 5
    if status.startswith("network_"):
        return 6
    if status.startswith("invalid_") or status == "empty_text_response":
        return 7
    return 8


def main() -> int:
    args = parse_args()
    config = load_config_file(args.config_file)
    fill_defaults(args, config)
    api_key = config.get("api_key") or os.getenv("MLLM_API_KEY") or os.getenv(args.api_key_env)
    if not api_key:
        result = {
            "status": "missing_api_key",
            "ok": False,
            "api_key_env": args.api_key_env,
            "message": f"Set {args.api_key_env} or MLLM_API_KEY.",
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if args.no_fail else 5

    attempts: list[AttemptResult] = []
    inherited_proxy = proxy_env_snapshot()
    if args.proxy_mode == "direct":
        attempts.append(run_attempt(args, proxy_mode="direct", api_key=api_key))
    elif args.proxy_mode == "inherit":
        attempts.append(run_attempt(args, proxy_mode="inherit", api_key=api_key))
    else:
        first = run_attempt(args, proxy_mode="inherit", api_key=api_key)
        attempts.append(first)
        if inherited_proxy and first.status.startswith("network_"):
            attempts.append(run_attempt(args, proxy_mode="direct", api_key=api_key))

    final = attempts[-1]
    result = {
        "status": final.status,
        "ok": final.ok,
        "selected_attempt": len(attempts),
        "attempts": [attempt.as_dict() for attempt in attempts],
        "proxy_env_present": bool(inherited_proxy),
        "proxy_env_keys": sorted(inherited_proxy),
        "advice": advice_for_status(final.status),
    }
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if args.no_fail else exit_code_for_status(final.status)


def advice_for_status(status: str) -> str:
    if status == "ok":
        return "Text API is healthy. It is reasonable to run a one-video smoke test before batch judging."
    if status == "provider_channel_unavailable":
        return "Provider endpoint is reachable and the token reached the service, but the upstream model channel is unavailable. Pause Gemini batch jobs and retry later."
    if status == "quota_or_balance_exhausted":
        return "Quota/balance appears exhausted. Check billing or quota before retrying batch jobs."
    if status == "rate_limited":
        return "The API is rate limited. Retry later with lower concurrency."
    if status == "model_access_denied":
        return "The token cannot use this model. Try a model listed by the provider or update the token's model permissions."
    if status == "auth_or_access_error":
        return "Authentication or access failed. Check the API key and endpoint."
    if status.startswith("network_"):
        return "The request did not reliably reach the provider. Check proxy variables, DNS, firewall, or use --proxy-mode direct/inherit explicitly."
    if status == "empty_text_response":
        return "The provider returned JSON but no text, often because hidden reasoning consumed the output budget. Retry with a larger --max-tokens value before batch jobs."
    return "Unexpected API health status. Inspect attempts[].raw_error before launching batch jobs."


if __name__ == "__main__":
    raise SystemExit(main())
