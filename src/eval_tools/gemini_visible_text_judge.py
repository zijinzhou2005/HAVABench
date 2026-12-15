from __future__ import annotations

import argparse
import base64
import csv
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from eval_lib.visible_text_judge import (
    build_visible_text_extraction_prompt,
    extract_required_text,
    score_visible_text_extraction,
)


DEFAULT_BASE_URL = "https://api.boyuerichdata.opensphereai.com/v1/"
DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_CONFIG_PATH = Path("agents/local/gemini_flash_config.txt")
DEFAULT_ENV_PATH = Path(".env.local")
CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE | re.MULTILINE)


def load_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key:
            env[key] = value
    return env


def load_config(config_path: Path, env_path: Path) -> dict[str, str]:
    env_file = load_env_file(env_path)
    cfg = {
        "api_key": os.getenv("GEMINI_API_KEY") or env_file.get("GEMINI_API_KEY", ""),
        "base_url": os.getenv("GEMINI_BASE_URL") or env_file.get("GEMINI_BASE_URL", DEFAULT_BASE_URL),
    }
    if config_path.exists():
        for raw in config_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
                key = key.strip().lower()
                value = value.strip()
                if key == "api_key":
                    cfg["api_key"] = value
                elif key == "base_url":
                    cfg["base_url"] = value
            elif line.startswith("sk-"):
                cfg["api_key"] = line
    if not cfg["api_key"]:
        raise RuntimeError("Missing Gemini API key. Set GEMINI_API_KEY or agents/local/gemini_flash_config.txt.")
    return cfg


def native_root(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base[:-3] + "/v1beta"
    if base.endswith("/v1beta"):
        return base
    return base + "/v1beta"


def post_json(url: str, api_key: str, payload: dict[str, Any], timeout_sec: int) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-goog-api-key": api_key,
            "Authorization": f"Bearer {api_key}",
        },
    )
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"HTTP {exc.code}: {detail[:2000]}")
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise last_error from exc
        except (TimeoutError, ConnectionError, urllib.error.URLError, http.client.RemoteDisconnected) as exc:
            last_error = exc
            if attempt == 2:
                raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Gemini request failed: {last_error}")


def response_text(resp: dict[str, Any]) -> str:
    chunks: list[str] = []
    for cand in resp.get("candidates", []) or []:
        content = cand.get("content", {}) or {}
        for part in content.get("parts", []) or []:
            text = part.get("text")
            if isinstance(text, str):
                chunks.append(text)
    return "\n".join(chunks)


def parse_jsonish(text: str) -> Any:
    cleaned = CODE_FENCE_RE.sub("", text.strip())
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[index:])
            return obj
        except json.JSONDecodeError:
            continue
    return None


def load_prompt_package(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("samples"), list):
        raise ValueError(f"Invalid prompt package: {path}")
    return data


def parse_ids(value: str | None) -> set[int] | None:
    if not value:
        return None
    ids: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            ids.update(range(int(start), int(end) + 1))
        else:
            ids.add(int(part))
    return ids


def selection_rows_from_prompt(
    package: dict[str, Any],
    *,
    video_models: list[str],
    ids: set[int] | None,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    metric = str(package.get("metric_id") or "unknown")
    for sample in package["samples"]:
        sample_id = int(sample.get("id"))
        if ids is not None and sample_id not in ids:
            continue
        for video_model in video_models:
            rows.append(
                {
                    "metric": metric,
                    "sample_id": str(sample.get("sample_id") or f"{metric}_{sample_id}"),
                    "id": str(sample_id),
                    "video_model": video_model,
                    "selection_reason": "generated_from_prompt_json",
                }
            )
    return rows


def build_lookup(package: dict[str, Any]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for sample in package["samples"]:
        lookup[str(sample.get("sample_id"))] = sample
        lookup[str(sample.get("id"))] = sample
    return lookup


def run_task(
    row: dict[str, str],
    *,
    package: dict[str, Any],
    lookup: dict[str, dict[str, Any]],
    video_root: Path,
    api_root: str,
    api_key: str,
    model: str,
    fps: float,
    timeout_sec: int,
    max_output_tokens: int,
    include_response: bool,
) -> dict[str, Any]:
    sample_key = row.get("sample_id") or row.get("id") or ""
    sample = lookup.get(sample_key) or lookup.get(str(row.get("id") or ""))
    if sample is None:
        return {"status": "missing_sample", **row}

    required_text = extract_required_text(str(sample.get("prompt") or ""))
    if not required_text:
        return {"status": "missing_required_text", **row}

    video_model = row["video_model"]
    rel_video = str(sample.get("video_path") or "")
    video_path = video_root / video_model / rel_video
    if not video_path.exists():
        return {"status": "missing_video", **row, "video_path": str(video_path), "required_text": required_text}

    metric_id = str(package.get("metric_id") or row.get("metric") or "unknown")
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "video/mp4",
                            "data": base64.b64encode(video_path.read_bytes()).decode("ascii"),
                        },
                        "video_metadata": {"fps": fps},
                    },
                    {"text": build_visible_text_extraction_prompt(sample, required_text, metric_id=metric_id)},
                ],
            }
        ],
        "generationConfig": {"temperature": 0, "maxOutputTokens": max_output_tokens},
    }
    start = time.time()
    resp = post_json(f"{api_root}/models/{model}:generateContent", api_key, payload, timeout_sec)
    elapsed = time.time() - start
    raw = response_text(resp)
    parsed = parse_jsonish(raw)
    score = score_visible_text_extraction(parsed, required_text)
    result = {
        "status": "ok",
        "metric": metric_id,
        "dimension": package.get("dimension"),
        "sample_id": sample.get("sample_id"),
        "id": sample.get("id"),
        "prompt_family": sample.get("prompt_family"),
        "language": sample.get("language"),
        "generation_mode": sample.get("generation_mode"),
        "video_model": video_model,
        "video_path": str(video_path),
        "required_text": required_text,
        "elapsed_seconds": elapsed,
        "raw_text": raw,
        "parsed": parsed,
        "deterministic_score": score.score,
        "deterministic_max_score": score.max_score,
        "deterministic_percentage": score.percentage,
        "deterministic_status": score.status,
        "exact_candidate": score.exact_candidate,
    }
    if include_response:
        result["response"] = resp
    return result


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["status"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(key) or "unknown") for key in keys)].append(row)
    output = []
    for values, group in sorted(grouped.items()):
        percentages = [float(row["deterministic_percentage"]) for row in group if isinstance(row.get("deterministic_percentage"), (int, float))]
        statuses: dict[str, int] = defaultdict(int)
        for row in group:
            statuses[str(row.get("deterministic_status") or row.get("status") or "missing")] += 1
        item = {key: value for key, value in zip(keys, values)}
        item.update(
            {
                "calls": len(group),
                "parsed_calls": len(percentages),
                "mean_percentage": round(mean(percentages), 4) if percentages else None,
                "min_percentage": min(percentages) if percentages else None,
                "max_percentage": max(percentages) if percentages else None,
                "status_distribution": ";".join(f"{key}:{value}" for key, value in sorted(statuses.items())),
            }
        )
        output.append(item)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Two-stage Gemini visible-text extraction and deterministic scoring.")
    parser.add_argument("--selection-csv", type=Path)
    parser.add_argument("--prompt-json", type=Path, default=Path("data/prompts/AVT/AVT1_In_Video_Text_Consistency.json"))
    parser.add_argument("--video-root", type=Path, default=Path("data/videos"))
    parser.add_argument("--video-models", nargs="+", default=["magi", "ovi", "ltx23"])
    parser.add_argument("--ids", help="Comma-separated sample ids/ranges, e.g. 1,9,15-16. Used when --selection-csv is absent.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-sec", type=int, default=600)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--env-path", type=Path, default=DEFAULT_ENV_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gemini_text_probe/visible_text_two_stage"))
    parser.add_argument("--include-response", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    package = load_prompt_package(args.prompt_json)
    lookup = build_lookup(package)
    if args.selection_csv:
        with args.selection_csv.open(newline="", encoding="utf-8") as f:
            selected_rows = list(csv.DictReader(f))
    else:
        selected_rows = selection_rows_from_prompt(package, video_models=args.video_models, ids=parse_ids(args.ids))
    if args.limit is not None:
        selected_rows = selected_rows[: args.limit]

    cfg = load_config(args.config_path, args.env_path)
    api_root = native_root(cfg["base_url"])
    run_dir = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(
                run_task,
                row,
                package=package,
                lookup=lookup,
                video_root=args.video_root,
                api_root=api_root,
                api_key=cfg["api_key"],
                model=args.model,
                fps=args.fps,
                timeout_sec=args.timeout_sec,
                max_output_tokens=args.max_output_tokens,
                include_response=args.include_response,
            ): row
            for row in selected_rows
        }
        for future in as_completed(futures):
            source_row = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "status": "error",
                    "metric": source_row.get("metric") or package.get("metric_id"),
                    "sample_id": source_row.get("sample_id"),
                    "id": source_row.get("id"),
                    "video_model": source_row.get("video_model"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            results.append(result)
            sample_id = result.get("id") or result.get("sample_id") or "unknown"
            try:
                sample_part = f"{int(sample_id):03d}"
            except Exception:
                sample_part = str(sample_id)
            out_name = f"{result.get('metric', 'unknown')}_{result.get('video_model', 'unknown')}_{sample_part}.json"
            (run_dir / out_name).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[{len(results)}/{len(selected_rows)}] wrote {out_name}", flush=True)

    sample_rows = [
        {
            "metric": row.get("metric"),
            "video_model": row.get("video_model"),
            "sample_id": row.get("sample_id"),
            "id": row.get("id"),
            "prompt_family": row.get("prompt_family"),
            "language": row.get("language"),
            "generation_mode": row.get("generation_mode"),
            "required_text": row.get("required_text"),
            "deterministic_score": row.get("deterministic_score"),
            "deterministic_max_score": row.get("deterministic_max_score"),
            "deterministic_percentage": row.get("deterministic_percentage"),
            "deterministic_status": row.get("deterministic_status"),
            "exact_candidate": row.get("exact_candidate"),
            "parsed": isinstance(row.get("parsed"), dict),
            "status": row.get("status"),
            "elapsed_seconds": row.get("elapsed_seconds"),
            "video_path": row.get("video_path"),
        }
        for row in sorted(results, key=lambda item: (str(item.get("video_model")), int(item.get("id") or 0)))
    ]
    write_csv(run_dir / "samples.csv", sample_rows)
    for keys in (["metric"], ["metric", "video_model"], ["metric", "prompt_family"], ["metric", "video_model", "prompt_family"]):
        write_csv(run_dir / ("aggregate_" + "_".join(keys) + ".csv"), aggregate(sample_rows, keys))

    summary = {
        "run_dir": str(run_dir),
        "selection_csv": str(args.selection_csv) if args.selection_csv else None,
        "prompt_json": str(args.prompt_json),
        "model": args.model,
        "fps": args.fps,
        "rows": len(results),
        "parsed_rows": sum(1 for row in sample_rows if row.get("parsed")),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
