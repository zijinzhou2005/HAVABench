from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from eval_lib.visual_temporal_consistency_judge import (
    build_visual_temporal_extraction_prompt,
    score_visual_temporal_extraction,
)
from eval_tools.gemini_media import inline_video_part, prepare_compressed_video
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


DEFAULT_PROMPT_JSON = Path("data/prompts/V/V1_Visual_Temporal_Consistency.json")
DEFAULT_OUTPUT_DIR = Path("outputs/gemini_visual_temporal_probe/v1_visual_temporal_two_stage")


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
    media_mode: str,
    media_cache_dir: Path,
    ffmpeg_bin: str,
    video_width: int,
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
    upload_path = video_path
    if media_mode == "compressed_silent":
        upload_path = prepare_compressed_video(
            video_path,
            cache_dir=media_cache_dir,
            ffmpeg_bin=ffmpeg_bin,
            width=video_width,
            fps=fps,
            include_audio=False,
        )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    inline_video_part(upload_path, fps=fps),
                    {"text": build_visual_temporal_extraction_prompt(sample)},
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
    score = score_visual_temporal_extraction(parsed)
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
        "uploaded_media_path": str(upload_path),
        "uploaded_media_size_bytes": upload_path.stat().st_size,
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
        return ";".join(json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else str(item) for item in value)
    return value


def aggregate(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(key) or "unknown") for key in keys)].append(row)
    output = []
    score_keys = [
        "subject_identity_score",
        "clothing_body_score",
        "scene_anchor_score",
        "prop_object_score",
        "reappearance_long_range_score",
    ]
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
                "status_distribution": ";".join(f"{key}:{value}" for key, value in sorted(statuses.items())),
            }
        )
        for name in score_keys:
            nums = [float(row[name]) for row in group if row.get(name) not in (None, "")]
            item[f"mean_{name}"] = round(mean(nums), 4) if nums else None
        output.append(item)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Two-stage Gemini V1 visual-temporal extraction and deterministic scoring.")
    parser.add_argument("--selection-csv", type=Path)
    parser.add_argument("--prompt-json", type=Path, default=DEFAULT_PROMPT_JSON)
    parser.add_argument("--video-root", type=Path, default=Path("data/videos"))
    parser.add_argument("--video-models", nargs="+", default=["magi", "ovi", "ltx23"])
    parser.add_argument("--ids", help="Comma-separated sample ids/ranges, e.g. 1,7,25. Used when --selection-csv is absent.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-sec", type=int, default=600)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--env-path", type=Path, default=DEFAULT_ENV_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--include-response", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--media-mode", choices=["compressed_silent", "full"], default="compressed_silent")
    parser.add_argument("--media-cache-dir", type=Path)
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    parser.add_argument("--video-width", type=int, default=640)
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
    media_cache_dir = args.media_cache_dir or (run_dir / "_media_cache")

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
                media_mode=args.media_mode,
                media_cache_dir=media_cache_dir,
                ffmpeg_bin=args.ffmpeg_bin,
                video_width=args.video_width,
            ): row
            for row in selected_rows
        }
        for future in as_completed(futures):
            source_row = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                error_text = str(exc)
                result = {
                    **source_row,
                    "status": "error",
                    "metric": source_row.get("metric") or package.get("metric_id"),
                    "sample_id": source_row.get("sample_id"),
                    "id": source_row.get("id"),
                    "video_model": source_row.get("video_model"),
                    "error_type": type(exc).__name__,
                    "error_category": "api_channel_unavailable"
                    if "无可用渠道" in error_text or "no available channel" in error_text.lower()
                    else "api_or_runtime_error",
                    "error": error_text,
                }
            results.append(result)
            sample_id = result.get("id") or result.get("sample_id") or "unknown"
            try:
                sample_part = f"{int(sample_id):03d}"
            except Exception:  # noqa: BLE001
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
                "subject_identity_score": row.get("subject_identity_score"),
                "clothing_body_score": row.get("clothing_body_score"),
                "scene_anchor_score": row.get("scene_anchor_score"),
                "prop_object_score": row.get("prop_object_score"),
                "reappearance_long_range_score": row.get("reappearance_long_range_score"),
                "subject_identity_status": row.get("subject_identity_status"),
                "clothing_body_status": row.get("clothing_body_status"),
                "scene_anchor_status": row.get("scene_anchor_status"),
                "prop_object_status": row.get("prop_object_status"),
                "reappearance_long_range_status": row.get("reappearance_long_range_status"),
                "face_visibility": row.get("face_visibility"),
                "expert_auxiliary_gate": row.get("expert_auxiliary_gate"),
                "start_state": row.get("start_state"),
                "middle_state": row.get("middle_state"),
                "end_state": row.get("end_state"),
                "occlusion_or_view_changes": stringify(row.get("occlusion_or_view_changes")),
                "subject_evidence": row.get("subject_evidence"),
                "subject_issues": stringify(row.get("subject_issues")),
                "clothing_body_evidence": row.get("clothing_body_evidence"),
                "clothing_body_issues": stringify(row.get("clothing_body_issues")),
                "scene_anchor_evidence": row.get("scene_anchor_evidence"),
                "scene_anchor_issues": stringify(row.get("scene_anchor_issues")),
                "prop_object_evidence": row.get("prop_object_evidence"),
                "prop_object_issues": stringify(row.get("prop_object_issues")),
                "reappearance_evidence": row.get("reappearance_evidence"),
                "reappearance_issues": stringify(row.get("reappearance_issues")),
                "reason": row.get("reason"),
                "parsed": isinstance(row.get("parsed"), dict),
                "status": row.get("status"),
                "elapsed_seconds": row.get("elapsed_seconds"),
                "video_path": row.get("video_path"),
                "error": row.get("error"),
            }
        )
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
