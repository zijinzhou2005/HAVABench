#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any


MODELS = ["ltx23", "magi", "nava", "ovi"]
REPORTABLE = {
    "A1_Speech_Naturalness": {
        "dimension": "A",
        "include": "yes_with_caveat",
        "route": "broad_qwen",
        "source": "broad",
        "note": "Report with speech-naturalness caveat; pronunciation still needs ASR/forced-alignment support.",
    },
    "AT3_Contextual_Speech_Appropriateness": {
        "dimension": "AT",
        "include": "yes",
        "route": "broad_qwen",
        "source": "broad",
        "note": "Current broad Qwen route.",
    },
    "V1_Visual_Temporal_Consistency": {
        "dimension": "V",
        "include": "yes_with_caveat",
        "route": "broad_qwen",
        "source": "broad",
        "note": "Report with visual-temporal auxiliary caveat.",
    },
    "VT1_Subject_Scene_Grounding": {
        "dimension": "VT",
        "include": "yes",
        "route": "broad_qwen",
        "source": "broad",
        "note": "Current broad Qwen route.",
    },
    "VT3_Prompt_Following": {
        "dimension": "VT",
        "include": "yes",
        "route": "broad_qwen",
        "source": "broad",
        "note": "Current broad Qwen route.",
    },
    "VT4_Camera_Control": {
        "dimension": "VT",
        "include": "yes",
        "route": "broad_qwen",
        "source": "broad",
        "note": "Current broad Qwen route.",
    },
    "AVT2_Format_Fidelity": {
        "dimension": "AVT",
        "include": "yes",
        "route": "qwen_format_fidelity_extraction_4096",
        "source": "two_stage",
        "note": "Specialized two-stage Qwen route.",
    },
    "AVT3_Fictional_Rare_Scene_Coherence": {
        "dimension": "AVT",
        "include": "yes",
        "route": "qwen_rare_scene_extraction_4096",
        "source": "two_stage",
        "note": "Specialized two-stage Qwen route.",
    },
    "AVT4_Dense_Prompt_Compliance": {
        "dimension": "AVT",
        "include": "yes",
        "route": "qwen_dense_prompt_extraction_4096",
        "source": "two_stage",
        "note": "Specialized two-stage Qwen route.",
    },
}
CANDIDATES = {
    "A2_Timbre_Correctness": {
        "dimension": "A",
        "include": "candidate_only",
        "route": "qwen_audio_timbre_extraction_4096",
        "source": "two_stage_specialized",
        "note": "Candidate only; Qwen audio-timbre evidence requires human labels and audio-expert calibration before promotion.",
    },
    "AVT1_In_Video_Text_Consistency": {
        "dimension": "AVT",
        "include": "candidate_only",
        "route": "qwen_visible_text_extraction_4096",
        "source": "two_stage",
        "note": "Candidate only; needs OCR and human exact-text calibration before promotion.",
    },
    "AVT5_UI_Screen_Layout_Reconstruction": {
        "dimension": "AVT",
        "include": "candidate_only",
        "route": "qwen_ui_layout_extraction_4096",
        "source": "two_stage",
        "note": "Candidate only; needs OCR, a UI parser where available, and human calibration before promotion.",
    },
    "AV3_Action_Sync": {
        "dimension": "AV",
        "include": "candidate_only",
        "route": "qwen_action_sync_extraction_4096",
        "source": "two_stage_specialized",
        "note": "Candidate only; usable Qwen action-sync route, but timing/source semantics need human labels or stronger expert calibration before promotion.",
    },
    "V2_Structural_Integrity_Artifacts": {
        "dimension": "V",
        "include": "candidate_only",
        "route": "qwen_structural_artifact_extraction_4096",
        "source": "two_stage_specialized",
        "note": "Candidate only with low-spread caveat; use Qwen for obvious artifacts and human labels or visual experts for subtle structure failures.",
    },
    "V3_Motion_Continuity": {
        "dimension": "V",
        "include": "candidate_only",
        "route": "qwen_motion_continuity_extraction_4096",
        "source": "two_stage_specialized",
        "note": "Candidate only with low-spread caveat; do not over-optimize prompts only to increase separation.",
    },
    "VT2_Scene_Motion_Ability_TI2V": {
        "dimension": "VT",
        "include": "candidate_only",
        "route": "qwen_scene_motion_extraction_4096",
        "source": "two_stage_specialized",
        "note": "Candidate only; semantic scene-motion route needs human calibration before promotion.",
    },
}
PROBE_DIRS = {
    "qwen_format_probe": "AVT2_Format_Fidelity",
    "qwen_rare_scene_probe": "AVT3_Fictional_Rare_Scene_Coherence",
    "qwen_dense_probe": "AVT4_Dense_Prompt_Compliance",
    "qwen_visible_text_probe": "AVT1_In_Video_Text_Consistency",
    "qwen_ui_probe": "AVT5_UI_Screen_Layout_Reconstruction",
    "qwen_specialized_candidates": "",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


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


def to_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt(value: Any) -> str:
    if value in (None, ""):
        return ""
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def md_table(headers: list[str], rows: list[dict[str, Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines)


def infer_video_model(summary_path: Path, suite_root: Path) -> str:
    rel = summary_path.relative_to(suite_root)
    return rel.parts[0] if rel.parts else "unknown"


def broad_rows(suite_root: Path) -> list[dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(suite_root.glob("*/mllm_*/**/summary.json")):
        try:
            summary = read_json(path)
        except json.JSONDecodeError:
            continue
        video_model = infer_video_model(path, suite_root)
        per_metric = summary.get("per_metric")
        if not isinstance(per_metric, dict):
            continue
        for metric, metric_summary in per_metric.items():
            if metric not in REPORTABLE:
                continue
            headline = {}
            if isinstance(metric_summary, dict):
                headline = metric_summary.get("score_headline") or metric_summary.get("mllm_score_summary") or {}
            percentage = to_float(headline.get("percentage_of_full_score"))
            num_samples = metric_summary.get("num_samples") if isinstance(metric_summary, dict) else None
            max_score = to_float(headline.get("max_score"))
            if percentage is None and not max_score:
                continue
            key = (metric, video_model)
            rows[key] = {
                "metric": metric,
                "video_model": video_model,
                "percentage": percentage,
                "num_samples": num_samples,
                "num_scored_questions": headline.get("num_scored_questions"),
                "num_unparsed_questions": headline.get("num_unparsed_questions"),
                "total_score": headline.get("total_score"),
                "max_score": headline.get("max_score"),
                "source_run": str(path.parent),
                "route_source": "broad",
            }
    return list(rows.values())


def samples_csv_paths(probe_root: Path) -> list[Path]:
    return sorted(path for path in probe_root.glob("*/samples.csv") if path.is_file())


def sample_row_quality(row: dict[str, str]) -> int:
    if to_float(row.get("percentage")) is not None:
        return 2
    if row.get("status") == "unparsed":
        return 1
    return 0


def two_stage_rows(suite_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for probe_dir, expected_metric in PROBE_DIRS.items():
        samples_paths = samples_csv_paths(suite_root / probe_dir)
        if not samples_paths:
            continue
        latest_by_sample: dict[tuple[str, str, str], dict[str, str]] = {}
        for samples_path in samples_paths:
            for row in read_csv(samples_path):
                metric = row.get("metric") or expected_metric
                video_model = row.get("video_model") or "unknown"
                sample_key = row.get("id") or row.get("sample_id") or ""
                item = dict(row)
                item["metric"] = metric
                item["video_model"] = video_model
                item["_source_run"] = str(samples_path.parent)
                key = (metric, video_model, sample_key)
                previous = latest_by_sample.get(key)
                if previous is None or sample_row_quality(item) >= sample_row_quality(previous):
                    latest_by_sample[key] = item
        grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for (metric, video_model, _sample_key), row in latest_by_sample.items():
            grouped[(metric, video_model)].append(row)
        for (metric, video_model), group in sorted(grouped.items()):
            percentages = [to_float(row.get("percentage")) for row in group]
            percentages = [value for value in percentages if value is not None]
            statuses: dict[str, int] = defaultdict(int)
            for row in group:
                statuses[row.get("status") or "unknown"] += 1
            source_runs = sorted({row.get("_source_run") or "" for row in group if row.get("_source_run")})
            rows.append(
                {
                    "metric": metric,
                    "video_model": video_model,
                    "percentage": round(mean(percentages), 4) if percentages else None,
                    "num_samples": len(group),
                    "num_scored_questions": "",
                    "num_unparsed_questions": sum(1 for row in group if row.get("status") == "unparsed"),
                    "total_score": "",
                    "max_score": "",
                    "source_run": ";".join(source_runs),
                    "route_source": "two_stage",
                    "status_distribution": ";".join(f"{key}:{statuses[key]}" for key in sorted(statuses)),
                }
            )
    return rows


def route_meta(metric: str) -> dict[str, str]:
    return REPORTABLE.get(metric) or CANDIDATES.get(metric) or {
        "dimension": "",
        "include": "review",
        "route": "",
        "source": "",
        "note": "Review before reporting.",
    }


def wide_rows(long_rows: list[dict[str, Any]], *, include_candidates: bool) -> list[dict[str, Any]]:
    by_metric: dict[str, dict[str, Any]] = {}
    for row in long_rows:
        metric = str(row["metric"])
        meta = route_meta(metric)
        if meta["include"] == "candidate_only" and not include_candidates:
            continue
        item = by_metric.setdefault(
            metric,
            {
                "dimension": meta["dimension"],
                "metric": metric,
                "include_in_qwen_main_table": meta["include"],
                "primary_qwen_route": meta["route"],
                "route_source": meta["source"],
                "note": meta["note"],
            },
        )
        model = str(row["video_model"])
        item[model] = row.get("percentage")
        item[f"{model}_num_samples"] = row.get("num_samples")
        item[f"{model}_unparsed"] = row.get("num_unparsed_questions")
        item[f"{model}_source_run"] = row.get("source_run")

    order = {metric: idx for idx, metric in enumerate([*REPORTABLE, *CANDIDATES])}
    rows = list(by_metric.values())
    for row in rows:
        values = [to_float(row.get(model)) for model in MODELS]
        values = [value for value in values if value is not None]
        row["mean"] = round(mean(values), 4) if values else None
        row["spread"] = round(max(values) - min(values), 4) if values else None
    return sorted(rows, key=lambda row: order.get(str(row["metric"]), 999))


def model_mean_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = [
        ("reportable_all", lambda row: row.get("include_in_qwen_main_table") in {"yes", "yes_with_caveat"}),
        ("reportable_yes_only", lambda row: row.get("include_in_qwen_main_table") == "yes"),
        ("candidate_only", lambda row: row.get("include_in_qwen_main_table") == "candidate_only"),
    ]
    output: list[dict[str, Any]] = []
    for label, predicate in groups:
        group = [row for row in rows if predicate(row)]
        if not group:
            continue
        item: dict[str, Any] = {"group": label, "metric_count": len(group)}
        for model in MODELS:
            values = [to_float(row.get(model)) for row in group]
            values = [value for value in values if value is not None]
            item[model] = round(mean(values), 4) if values else None
        output.append(item)
    return output


def write_report(out_dir: Path, rows: list[dict[str, Any]], long_rows: list[dict[str, Any]], suite_roots: list[Path]) -> None:
    reportable_rows = [row for row in rows if row.get("include_in_qwen_main_table") in {"yes", "yes_with_caveat"}]
    candidate_rows = [row for row in rows if row.get("include_in_qwen_main_table") == "candidate_only"]
    mean_rows = model_mean_rows(rows)
    write_csv(out_dir / "qwenomni_reportable_suite_long.csv", long_rows)
    write_csv(out_dir / "qwenomni_reportable_suite_reportable.csv", reportable_rows)
    write_csv(out_dir / "qwenomni_reportable_suite_candidate.csv", candidate_rows)
    write_csv(out_dir / "qwenomni_reportable_suite_model_means.csv", mean_rows)

    headers = ["dimension", "metric", "include_in_qwen_main_table", "primary_qwen_route", *MODELS, "mean", "spread", "note"]
    lines = [
        "# QwenOmni Reportable Suite Summary",
        "",
        f"Generated at UTC: `{datetime.now(timezone.utc).isoformat()}`.",
        "",
        "Suite roots:",
        "",
        *[f"- `{suite_root}`" for suite_root in suite_roots],
        "",
        "No external API is used in this summary. Values are QwenOmni broad or QwenOmni two-stage route scores.",
        "",
        "## Model Means",
        "",
        md_table(["group", "metric_count", *MODELS], mean_rows),
        "",
        "## Reportable Rows",
        "",
        md_table(headers, reportable_rows),
    ]
    if candidate_rows:
        lines.extend(["", "## Candidate Rows", "", md_table(headers, candidate_rows)])
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `qwenomni_reportable_suite_long.csv`",
            "- `qwenomni_reportable_suite_reportable.csv`",
            "- `qwenomni_reportable_suite_candidate.csv`",
            "- `qwenomni_reportable_suite_model_means.csv`",
        ]
    )
    (out_dir / "qwenomni_reportable_suite_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize a QwenOmni reportable suite output directory.")
    parser.add_argument("--suite-root", type=Path, required=True, action="append")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--include-candidates", action="store_true")
    parser.add_argument(
        "--include-extended-candidates",
        action="store_true",
        help="Include candidate-only specialized A2/AV3/V2/V3/VT2 rows when present.",
    )
    args = parser.parse_args()

    suite_roots = args.suite_root
    out_dir = args.output_dir or suite_roots[0] / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    long_rows: list[dict[str, Any]] = []
    for suite_root in suite_roots:
        long_rows.extend(broad_rows(suite_root))
        long_rows.extend(two_stage_rows(suite_root))
    rows = wide_rows(long_rows, include_candidates=args.include_candidates or args.include_extended_candidates)
    write_report(out_dir, rows, long_rows, suite_roots)
    print(out_dir / "qwenomni_reportable_suite_summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
