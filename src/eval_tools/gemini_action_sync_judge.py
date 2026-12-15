from __future__ import annotations

import argparse
import base64
import csv
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from eval_lib.action_sync_judge import build_action_sync_extraction_prompt, score_action_sync_extraction
from eval_tools.gemini_visible_text_judge import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_ENV_PATH,
    DEFAULT_MODEL,
    build_lookup,
    load_config,
    load_prompt_package,
    native_root,
    parse_ids,
    parse_jsonish,
    post_json,
    response_text,
    selection_rows_from_prompt,
)


DEFAULT_PROMPT_JSON = Path("data/prompts/AV/AV3_Action_Sync.json")
DEFAULT_OUTPUT_DIR = Path("outputs/gemini_action_sync_probe/action_sync_two_stage")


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

    video_model = row["video_model"]
    rel_video = str(sample.get("video_path") or "")
    video_path = video_root / video_model / rel_video
    if not video_path.exists():
        return {"status": "missing_video", **row, "video_path": str(video_path)}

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
                    {"text": build_action_sync_extraction_prompt(sample)},
                ],
            }
        ],
        "generationConfig": {"temperature": 0, "maxOutputTokens": max_output_tokens},
    }
    start = time.time()
    resp = post_json(f"{api_root}/models/{model}:generateContent", api_key, payload, timeout_sec)
    elapsed = time.time() - start
    raw_text = response_text(resp)
    parsed = parse_jsonish(raw_text)
    score = score_action_sync_extraction(parsed)
    result = {
        "status": score.get("status") or "ok",
        "metric": package.get("metric_id"),
        "dimension": package.get("dimension"),
        "sample_id": sample.get("sample_id"),
        "id": sample.get("id"),
        "prompt_family": sample.get("prompt_family"),
        "language": sample.get("language"),
        "generation_mode": sample.get("generation_mode"),
        "video_model": video_model,
        "video_path": str(video_path),
        "elapsed_seconds": elapsed,
        "raw_text": raw_text,
        "parsed": parsed,
        **score,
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
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["status"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def stringify(value: Any) -> Any:
    if isinstance(value, list):
        return ";".join(json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else str(v) for v in value)
    return value


def aggregate(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(key) or "unknown") for key in keys)].append(row)
    output = []
    score_keys = ["visible_event_score", "audio_event_score", "onset_alignment_score", "rhythm_duration_score", "source_binding_score", "order_reaction_score"]
    for values, group in sorted(grouped.items()):
        percentages = [float(row["percentage"]) for row in group if isinstance(row.get("percentage"), (int, float))]
        statuses = Counter(str(row.get("status") or "missing") for row in group)
        item = {key: value for key, value in zip(keys, values)}
        item.update(
            {
                "calls": len(group),
                "parsed_calls": len(percentages),
                "mean_percentage": round(mean(percentages), 4) if percentages else None,
                "min_percentage": min(percentages) if percentages else None,
                "max_percentage": max(percentages) if percentages else None,
                "semantic_mismatch_count": sum(1 for row in group if str(row.get("semantic_mismatch_flag")).lower() == "true"),
                "status_distribution": ";".join(f"{key}:{value}" for key, value in sorted(statuses.items())),
            }
        )
        for name in score_keys:
            nums = [float(row[name]) for row in group if row.get(name) not in (None, "")]
            item[f"mean_{name}"] = round(mean(nums), 4) if nums else None
        output.append(item)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Two-stage Gemini action-sound event extraction and deterministic AV3 scoring.")
    parser.add_argument("--selection-csv", type=Path)
    parser.add_argument("--prompt-json", type=Path, default=DEFAULT_PROMPT_JSON)
    parser.add_argument("--video-root", type=Path, default=Path("data/videos"))
    parser.add_argument("--video-models", nargs="+", default=["magi", "ovi", "ltx23"])
    parser.add_argument("--ids", help="Comma-separated sample ids/ranges, e.g. 1,7,25. Used when --selection-csv is absent.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-sec", type=int, default=600)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--env-path", type=Path, default=DEFAULT_ENV_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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
            except Exception as exc:  # noqa: BLE001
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

    sample_rows = []
    for row in sorted(results, key=lambda item: (str(item.get("video_model")), int(item.get("id") or 0))):
        sample_rows.append(
            {
                "metric": row.get("metric"),
                "video_model": row.get("video_model"),
                "sample_id": row.get("sample_id"),
                "id": row.get("id"),
                "prompt_family": row.get("prompt_family"),
                "language": row.get("language"),
                "generation_mode": row.get("generation_mode"),
                "percentage": row.get("percentage"),
                "score": row.get("score"),
                "max_score": row.get("max_score"),
                "visible_event_score": row.get("visible_event_score"),
                "audio_event_score": row.get("audio_event_score"),
                "onset_alignment_score": row.get("onset_alignment_score"),
                "rhythm_duration_score": row.get("rhythm_duration_score"),
                "source_binding_score": row.get("source_binding_score"),
                "order_reaction_score": row.get("order_reaction_score"),
                "visible_status": row.get("visible_status"),
                "audio_status": row.get("audio_status"),
                "onset_status": row.get("onset_status"),
                "rhythm_status": row.get("rhythm_status"),
                "source_status": row.get("source_status"),
                "order_reaction_status": row.get("order_reaction_status"),
                "visible_events": stringify(row.get("visible_events")),
                "audio_events": stringify(row.get("audio_events")),
                "estimated_offsets": stringify(row.get("estimated_offsets")),
                "onset_issues": stringify(row.get("onset_issues")),
                "rhythm_issues": stringify(row.get("rhythm_issues")),
                "source_issues": stringify(row.get("source_issues")),
                "order_reaction_issues": stringify(row.get("order_reaction_issues")),
                "semantic_mismatch_flag": row.get("semantic_mismatch_flag"),
                "semantic_mismatch_evidence": row.get("semantic_mismatch_evidence"),
                "parsed": isinstance(row.get("parsed"), dict),
                "status": row.get("status"),
                "elapsed_seconds": row.get("elapsed_seconds"),
                "video_path": row.get("video_path"),
                "error": row.get("error"),
            }
        )
    write_csv(run_dir / "samples.csv", sample_rows)
    for keys in (["metric"], ["metric", "video_model"], ["metric", "prompt_family"], ["metric", "generation_mode"], ["metric", "video_model", "prompt_family"]):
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
