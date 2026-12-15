#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from eval_lib.dense_prompt_judge import build_dense_prompt_extraction_prompt, score_dense_prompt_extraction  # noqa: E402
from eval_lib.video_io import guess_mime_type, prepare_sample_media, read_file_base64  # noqa: E402
from eval_lib.visible_text_judge import extract_required_text  # noqa: E402


DEFAULT_MODEL = os.getenv(
    "QWEN_MODEL",
    os.getenv("MLLM_MODEL", "qwen3-omni-30b-a3b-instruct"),
)
DEFAULT_BASE_URLS = os.getenv(
    "QWEN_BASE_URLS",
    os.getenv("MLLM_BASE_URLS", "http://127.0.0.1:8901"),
)
DEFAULT_PROMPT_JSON = Path("data/prompts/AVT/AVT4_Dense_Prompt_Compliance.json")
DEFAULT_OUTPUT_DIR = Path("outputs/qwen_dense_probe/dense_prompt_two_stage")
CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE | re.MULTILINE)


def parse_csv_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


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


def parse_chat_template_kwargs(raw_value: str | None) -> dict[str, Any] | None:
    if raw_value is None or not raw_value.strip():
        return None
    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--chat-template-kwargs must be a JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--chat-template-kwargs must parse to a JSON object.")
    return parsed


def load_prompt_package(path: Path) -> dict[str, Any]:
    package = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(package, dict) or not isinstance(package.get("samples"), list):
        raise ValueError(f"Invalid prompt package: {path}")
    return package


def build_lookup(package: dict[str, Any]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for sample in package["samples"]:
        sample_id = str(sample.get("sample_id") or "")
        numeric_id = str(sample.get("id") or "")
        if sample_id:
            lookup[sample_id] = sample
        if numeric_id:
            lookup[numeric_id] = sample
    return lookup


def rows_from_prompt(
    package: dict[str, Any],
    *,
    ids: set[int] | None,
    video_models: list[str],
) -> list[dict[str, str]]:
    metric = str(package.get("metric_id") or "unknown")
    rows: list[dict[str, str]] = []
    for sample in package["samples"]:
        sample_id = int(sample["id"])
        if ids is not None and sample_id not in ids:
            continue
        for video_model in video_models:
            rows.append(
                {
                    "metric": metric,
                    "sample_id": str(sample.get("sample_id") or f"{metric}_{sample_id:03d}"),
                    "id": str(sample_id),
                    "video_model": video_model,
                    "selection_reason": "generated_from_prompt_json",
                }
            )
    return rows


def read_selection_rows(args: argparse.Namespace, package: dict[str, Any]) -> list[dict[str, str]]:
    if args.selection_csv:
        with args.selection_csv.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = rows_from_prompt(package, ids=parse_ids(args.ids), video_models=parse_csv_list(args.video_models))
    if args.limit is not None:
        rows = rows[: args.limit]
    return rows


def data_url(path: Path) -> str:
    return f"data:{guess_mime_type(path)};base64,{read_file_base64(path)}"


def endpoint_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def build_content(*, sample: dict[str, Any], media: Any, num_frames: int) -> list[dict[str, Any]]:
    prompt = "/no_think\n" + build_dense_prompt_extraction_prompt(sample)
    prompt += (
        "\n\nQwen-specific instruction: return only the final JSON object; do not output "
        "<think> blocks, Markdown, or extra notes. Score the generated video and its audio, "
        "not the prompt. Dense prompts usually contain multiple simultaneous constraints; mark "
        "a subcategory complete only when its important constraints are actually visible or "
        "audible. Do not copy required visible text from the prompt unless it is readable in "
        "the sampled frames. If the clip is a generic talking head or generic scene that misses "
        "dense details, mark core_visual, temporal_action, or cross_modal_coherence as partial "
        "or failed. If speech, offscreen cues, or room tone cannot be heard, mark speech_audio "
        "as failed, inaudible, or uncertain."
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if media.image_path is not None:
        content.append({"type": "image_url", "image_url": {"url": data_url(media.image_path)}})
    if media.video_path is not None:
        content.append(
            {
                "type": "video_url",
                "video_url": {"url": data_url(media.video_path), "num_frames": num_frames},
            }
        )
    if media.audio_path is not None:
        content.append({"type": "audio_url", "audio_url": {"url": data_url(media.audio_path)}})
    return content


def post_openai_chat(
    *,
    base_url: str,
    model: str,
    content: list[dict[str, Any]],
    timeout_sec: int,
    max_tokens: int,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], float, int, int]:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a strict HAVABench dense prompt compliance auditor. "
                    "Return valid JSON only and avoid prompt-based assumptions."
                ),
            },
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        endpoint_url(base_url),
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            response_body = response.read()
            parsed = json.loads(response_body.decode("utf-8"))
            return parsed, time.perf_counter() - started, len(body), len(response_body)
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {error_body}") from exc


def extract_message_text(payload: dict[str, Any]) -> str:
    texts: list[str] = []
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
    return "\n\n".join(texts).strip()


def parse_jsonish(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    cleaned = CODE_FENCE_RE.sub("", text.strip()).strip()
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            candidates.append(parsed)
    required = ("core_visual", "visible_text", "speech_audio", "temporal_action", "cross_modal_coherence")
    for candidate in candidates:
        if all(key in candidate for key in required):
            return candidate
    return candidates[0] if candidates else None


def enrich_sample(package: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    enriched = dict(sample)
    enriched.setdefault("metric", package.get("metric_id"))
    enriched.setdefault("dimension", package.get("dimension"))
    return enriched


def run_row(
    *,
    index: int,
    row: dict[str, str],
    package: dict[str, Any],
    lookup: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    base_urls: list[str],
) -> dict[str, Any]:
    sample_key = row.get("sample_id") or row.get("id") or ""
    raw_sample = lookup.get(sample_key) or lookup.get(str(row.get("id") or ""))
    if raw_sample is None:
        return {"status": "missing_sample", **row}
    sample = enrich_sample(package, raw_sample)
    video_model = row["video_model"]
    video_path = args.video_root / video_model / str(sample.get("video_path") or "")
    result: dict[str, Any] = {
        "status": "ok",
        "metric": package.get("metric_id"),
        "dimension": package.get("dimension"),
        "sample_id": sample.get("sample_id"),
        "id": sample.get("id"),
        "prompt_family": sample.get("prompt_family"),
        "language": sample.get("language"),
        "generation_mode": sample.get("generation_mode"),
        "video_model": video_model,
        "video_path": str(video_path),
        "required_text": extract_required_text(str(sample.get("prompt") or "")),
        "selection_reason": row.get("selection_reason"),
    }
    if not video_path.exists():
        result["status"] = "missing_video"
        return result

    base_url = base_urls[index % len(base_urls)]
    try:
        media = prepare_sample_media(
            sample,
            video_path,
            tmp_audio_dir=args.tmp_audio_dir,
            image_root=args.image_root,
        )
        content = build_content(sample=sample, media=media, num_frames=args.num_frames)
        response, elapsed, request_bytes, response_bytes = post_openai_chat(
            base_url=base_url,
            model=args.model,
            content=content,
            timeout_sec=args.timeout_sec,
            max_tokens=args.max_tokens,
            chat_template_kwargs=args.chat_template_kwargs,
        )
        raw_text = extract_message_text(response)
        parsed = parse_jsonish(raw_text)
        score = score_dense_prompt_extraction(parsed, sample)
        result.update(
            {
                "endpoint": base_url,
                "raw_text": raw_text,
                "parsed_payload": parsed,
                "timing": {
                    "elapsed_seconds": elapsed,
                    "request_bytes": request_bytes,
                    "response_bytes": response_bytes,
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                **score,
            }
        )
        if score.get("score") is None:
            result["status"] = "unparsed"
    except Exception as exc:  # noqa: BLE001
        result.update({"status": "error", "error_type": type(exc).__name__, "error": str(exc)})
    return result


def stringify(value: Any) -> Any:
    if isinstance(value, list):
        return ";".join(json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else str(item) for item in value)
    return value


def compact_sample_row(row: dict[str, Any]) -> dict[str, Any]:
    timing = row.get("timing") if isinstance(row.get("timing"), dict) else {}
    return {
        "metric": row.get("metric"),
        "video_model": row.get("video_model"),
        "sample_id": row.get("sample_id"),
        "id": row.get("id"),
        "prompt_family": row.get("prompt_family"),
        "language": row.get("language"),
        "generation_mode": row.get("generation_mode"),
        "required_text": row.get("required_text"),
        "percentage": row.get("percentage"),
        "score": row.get("score"),
        "max_score": row.get("max_score"),
        "core_visual_score": row.get("core_visual_score"),
        "text_score": row.get("text_score"),
        "speech_audio_score": row.get("speech_audio_score"),
        "temporal_action_score": row.get("temporal_action_score"),
        "coherence_score": row.get("coherence_score"),
        "core_status": row.get("core_status"),
        "text_status": row.get("text_status"),
        "text_candidate": row.get("text_candidate"),
        "speech_audio_status": row.get("speech_audio_status"),
        "temporal_action_status": row.get("temporal_action_status"),
        "coherence_status": row.get("coherence_status"),
        "missing_core": stringify(row.get("missing_core")),
        "missing_speech_audio": stringify(row.get("missing_speech_audio")),
        "missing_temporal_action": stringify(row.get("missing_temporal_action")),
        "coherence_issues": stringify(row.get("coherence_issues")),
        "status": row.get("status"),
        "elapsed_seconds": timing.get("elapsed_seconds"),
        "endpoint": row.get("endpoint"),
        "video_path": row.get("video_path"),
        "error": row.get("error"),
    }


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
    output: list[dict[str, Any]] = []
    score_keys = ["core_visual_score", "text_score", "speech_audio_score", "temporal_action_score", "coherence_score"]
    for values, group in sorted(grouped.items()):
        percentages = [float(row["percentage"]) for row in group if row.get("percentage") not in (None, "")]
        statuses = Counter(str(row.get("status") or "unknown") for row in group)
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
        for name in score_keys:
            nums = [float(row[name]) for row in group if row.get(name) not in (None, "")]
            item[f"mean_{name}"] = round(mean(nums), 4) if nums else None
        output.append(item)
    return output


def result_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("video_model") or ""), str(row.get("id") or row.get("sample_id") or "")


def should_retry_result(row: dict[str, Any]) -> bool:
    if row.get("status") != "ok":
        return True
    return row.get("percentage") in (None, "")


def run_rows(
    *,
    rows: list[dict[str, str]],
    package: dict[str, Any],
    lookup: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    base_urls: list[str],
    run_dir: Path,
    pass_label: str,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(
                run_row,
                index=index,
                row=row,
                package=package,
                lookup=lookup,
                args=args,
                base_urls=base_urls,
            ): (index, row)
            for index, row in enumerate(rows)
        }
        for future in as_completed(futures):
            index, source = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                result = {
                    "status": "error",
                    "metric": source.get("metric") or package.get("metric_id"),
                    "sample_id": source.get("sample_id"),
                    "id": source.get("id"),
                    "video_model": source.get("video_model"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            result["source_run"] = pass_label
            results.append(result)
            sample_id = result.get("id") or result.get("sample_id") or f"row{index}"
            try:
                sample_part = f"{int(sample_id):03d}"
            except Exception:
                sample_part = str(sample_id)
            suffix = "" if pass_label == "base" else f"_{pass_label}"
            out_name = f"{result.get('metric', 'unknown')}_{result.get('video_model', 'unknown')}_{sample_part}{suffix}.json"
            (run_dir / out_name).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[{pass_label} {len(results)}/{len(rows)}] {result.get('status')} wrote {out_name}", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen two-stage dense-prompt extraction and deterministic AVT4 scoring.")
    parser.add_argument("--selection-csv", type=Path)
    parser.add_argument("--prompt-json", type=Path, default=DEFAULT_PROMPT_JSON)
    parser.add_argument("--video-root", type=Path, default=Path("data/videos"))
    parser.add_argument("--image-root", type=Path, default=Path("data/image"))
    parser.add_argument("--tmp-audio-dir", type=Path, default=Path("outputs/_tmp_qwen_dense_prompt_audio"))
    parser.add_argument("--video-models", default="magi,ovi,ltx23,nava")
    parser.add_argument("--ids", help="Comma-separated sample ids/ranges when --selection-csv is absent.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--base-urls", default=DEFAULT_BASE_URLS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--num-frames", type=int, default=64)
    parser.add_argument("--timeout-sec", type=int, default=900)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--chat-template-kwargs",
        default=os.getenv("QWEN_CHAT_TEMPLATE_KWARGS", os.getenv("MLLM_CHAT_TEMPLATE_KWARGS")),
        help=(
            "Optional JSON object passed as chat_template_kwargs to vLLM. "
            "For Qwen3 thinking models, use '{\"enable_thinking\": false}'. "
            "Default: $QWEN_CHAT_TEMPLATE_KWARGS or $MLLM_CHAT_TEMPLATE_KWARGS."
        ),
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Shortcut for --chat-template-kwargs '{\"enable_thinking\": false}'.",
    )
    parser.add_argument(
        "--retry-unparsed",
        action="store_true",
        help="Retry only failed/unparsed rows and merge successful retry rows into samples.csv.",
    )
    parser.add_argument("--retry-max-tokens", type=int, default=1024)
    parser.add_argument(
        "--retry-chat-template-kwargs",
        default='{"enable_thinking": false}',
        help="JSON chat_template_kwargs for --retry-unparsed. Default disables Qwen thinking.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    args.chat_template_kwargs = parse_chat_template_kwargs(args.chat_template_kwargs)
    if args.disable_thinking:
        args.chat_template_kwargs = dict(args.chat_template_kwargs or {})
        args.chat_template_kwargs["enable_thinking"] = False

    package = load_prompt_package(args.prompt_json)
    lookup = build_lookup(package)
    rows = read_selection_rows(args, package)
    base_urls = parse_csv_list(args.base_urls)
    if not base_urls:
        raise ValueError("At least one --base-urls endpoint is required.")

    run_dir = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    results = run_rows(
        rows=rows,
        package=package,
        lookup=lookup,
        args=args,
        base_urls=base_urls,
        run_dir=run_dir,
        pass_label="base",
    )

    base_results = list(results)
    retry_results: list[dict[str, Any]] = []
    if args.retry_unparsed:
        retry_keys = {result_key(result) for result in results if should_retry_result(result)}
        retry_rows = [row for row in rows if result_key(row) in retry_keys]
        if retry_rows:
            retry_args = argparse.Namespace(**vars(args))
            retry_args.max_tokens = args.retry_max_tokens
            retry_args.chat_template_kwargs = parse_chat_template_kwargs(args.retry_chat_template_kwargs)
            retry_results = run_rows(
                rows=retry_rows,
                package=package,
                lookup=lookup,
                args=retry_args,
                base_urls=base_urls,
                run_dir=run_dir,
                pass_label="retry",
            )
            merged: dict[tuple[str, str], dict[str, Any]] = {result_key(row): row for row in results}
            for row in retry_results:
                if row.get("status") == "ok" and row.get("percentage") not in (None, ""):
                    merged[result_key(row)] = row
            results = [merged[result_key(row)] for row in results]

    sample_rows = sorted(
        [compact_sample_row(row) for row in results],
        key=lambda row: (str(row.get("video_model")), int(row.get("id") or 0)),
    )
    write_csv(run_dir / "samples.csv", sample_rows)
    for keys in (["metric"], ["metric", "video_model"], ["metric", "prompt_family"], ["metric", "video_model", "prompt_family"]):
        write_csv(run_dir / ("aggregate_" + "_".join(keys) + ".csv"), aggregate(sample_rows, keys))

    summary = {
        "run_dir": str(run_dir),
        "prompt_json": str(args.prompt_json),
        "image_root": str(args.image_root),
        "selection_csv": str(args.selection_csv) if args.selection_csv else None,
        "model": args.model,
        "num_frames": args.num_frames,
        "max_tokens": args.max_tokens,
        "chat_template_kwargs": args.chat_template_kwargs,
        "retry_unparsed": args.retry_unparsed,
        "retry_max_tokens": args.retry_max_tokens,
        "retry_chat_template_kwargs": parse_chat_template_kwargs(args.retry_chat_template_kwargs) if args.retry_unparsed else None,
        "rows": len(results),
        "ok_rows": sum(1 for row in results if row.get("status") == "ok"),
        "unparsed_rows": sum(1 for row in results if row.get("status") == "unparsed"),
        "error_rows": sum(1 for row in results if row.get("status") == "error"),
        "missing_video_rows": sum(1 for row in results if row.get("status") == "missing_video"),
        "base_non_ok_rows": sum(1 for row in base_results if should_retry_result(row)),
        "retry_rows": len(retry_results),
        "retry_ok_rows": sum(1 for row in retry_results if row.get("status") == "ok"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
