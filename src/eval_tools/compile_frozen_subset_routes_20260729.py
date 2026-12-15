#!/usr/bin/env python3
"""Compile one model-specific subset with the frozen 2026-07-28 routes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eval_tools.compile_formal_metric_routes_20260728 import (  # noqa: E402
    DEFERRED_VISUAL_METRICS,
    DIRECT_VISUAL_METRICS,
    LABEL_SCORE,
    build_anomalies,
    index_unique,
    load_sharded_results,
    old_baseline_label,
    route_a1,
    route_a2,
    route_at1_at2,
    route_av1,
    route_av2,
    route_av3,
    route_avt,
    route_direct_visual,
    route_vt3,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--prompt-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-label")
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_prompt_packages(
    prompt_root: Path,
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    packages: dict[str, dict[str, Any]] = {}
    samples: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(prompt_root.rglob("*.json")):
        payload = read_json(path)
        if not isinstance(payload, dict) or not isinstance(
            payload.get("samples"), list
        ):
            continue
        metric = str(payload.get("metric_id") or path.stem)
        if metric in packages:
            raise ValueError(f"Duplicate prompt package for {metric}: {path}")
        packages[metric] = payload
        for sample in payload["samples"]:
            row_key = (metric, str(sample["sample_id"]))
            if row_key in samples:
                raise ValueError(f"Duplicate prompt sample: {row_key}")
            samples[row_key] = sample
    if len(packages) != 20:
        raise ValueError(
            f"Expected 20 prompt packages under {prompt_root}, "
            f"found {len(packages)}."
        )
    return packages, samples


def force_model(
    rows: Iterable[dict[str, Any]],
    model: str,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    indexed: dict[tuple[str, str, str], dict[str, Any]] = {}
    for source in rows:
        if not isinstance(source, dict):
            continue
        if not source.get("metric") or not source.get("sample_id"):
            continue
        row = dict(source)
        row["video_model"] = model
        row_key = (model, str(row["metric"]), str(row["sample_id"]))
        if row_key in indexed:
            raise ValueError(f"Duplicate evidence row: {row_key}")
        indexed[row_key] = row
    return indexed


def collect_per_sample(
    root: Path,
    patterns: Iterable[str],
    model: str,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            payload = read_json(path)
            if isinstance(payload, dict):
                rows.append(payload)
    return force_model(rows, model)


def collect_all_results(
    roots: Iterable[Path],
    model: str,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for root in roots:
        for path in sorted(root.rglob("all_results.json")):
            payload = read_json(path)
            if not isinstance(payload, list):
                continue
            rows.extend(row for row in payload if isinstance(row, dict))
    return force_model(rows, model)


def require_keys(
    source: dict[tuple[str, str, str], dict[str, Any]],
    expected: Iterable[tuple[str, str, str]],
    name: str,
) -> None:
    missing = sorted(set(expected) - set(source))
    if missing:
        preview = ", ".join(":".join(item) for item in missing[:8])
        raise ValueError(f"{name} is missing {len(missing)} rows: {preview}")


def main() -> None:
    args = parse_args()
    run_root = args.run_root.resolve()
    legacy_root = args.legacy_root.resolve()
    prompt_root = args.prompt_root.resolve()
    output_dir = (args.output_dir or (run_root / "compiled")).resolve()
    model = str(args.model)
    model_label = str(args.model_label or model)
    packages, samples = load_prompt_packages(prompt_root)

    qwen35 = index_unique(
        load_sharded_results(run_root / "qwen35_formal"),
        name="Qwen3.5",
    )
    qwen_asr = index_unique(
        load_sharded_results(run_root / "qwen3_asr_formal"),
        name="Qwen3-ASR",
    )
    at3 = index_unique(
        load_sharded_results(run_root / "qwen35_at3_semantic"),
        name="AT3 semantic",
    )
    specialists = collect_all_results(
        (
            run_root / "av1_av2_specialists",
            run_root / "av3_specialists",
        ),
        model,
    )
    broad = collect_per_sample(
        legacy_root,
        ("qwen_direct/**/per_sample/*.json",),
        model,
    )
    specialized = collect_per_sample(
        legacy_root,
        ("qwen_specialized/**/per_sample/*.json",),
        model,
    )
    probes = collect_per_sample(
        legacy_root,
        tuple(f"qwen_avt{index}/**/*.json" for index in range(1, 5)),
        model,
    )
    old_experts = collect_all_results((legacy_root / "expert",), model)

    expected_keys = [
        (model, metric, str(sample["sample_id"]))
        for metric, package in packages.items()
        for sample in package["samples"]
    ]
    require_keys(
        qwen35,
        [
            key
            for key in expected_keys
            if key[1] in DIRECT_VISUAL_METRICS
            or key[1] in DEFERRED_VISUAL_METRICS
        ],
        "Qwen3.5 evidence",
    )
    audio_keys = [
        row_key
        for row_key in expected_keys
        if row_key[1]
        in {
            "A1_Speech_Naturalness",
            "A2_Timbre_Correctness",
            "AT1_Text_Recall",
            "AT2_Language_Intelligibility",
            "AT3_Contextual_Speech_Appropriateness",
            "AV1_Lip_Sync",
            "AV2_Speaker_Attribution_Turn_Taking",
            "AVT1_In_Video_Text_Consistency",
            "AVT2_Format_Fidelity",
            "AVT3_Fictional_Rare_Scene_Coherence",
            "AVT4_Dense_Prompt_Compliance",
        }
    ]
    require_keys(qwen_asr, audio_keys, "Qwen3-ASR evidence")
    require_keys(
        at3,
        [key for key in expected_keys if key[1].startswith("AT3_")],
        "AT3 semantic evidence",
    )

    rows: list[dict[str, Any]] = []
    for row_key in expected_keys:
        _, metric, sample_id = row_key
        if metric in DIRECT_VISUAL_METRICS:
            result = route_direct_visual(row_key, qwen35)
        elif metric == "AT3_Contextual_Speech_Appropriateness":
            result = at3[row_key]["metric_route_result"]
        elif metric == "A1_Speech_Naturalness":
            result = route_a1(row_key, broad, old_experts, qwen_asr)
        elif metric == "A2_Timbre_Correctness":
            result = route_a2(row_key, specialized, old_experts, qwen_asr)
        elif metric in {"AT1_Text_Recall", "AT2_Language_Intelligibility"}:
            result = route_at1_at2(row_key, broad, old_experts, qwen_asr)
        elif metric == "AV1_Lip_Sync":
            result = route_av1(row_key, specialists, qwen_asr)
        elif metric == "AV2_Speaker_Attribution_Turn_Taking":
            result = route_av2(row_key, specialized, specialists, qwen_asr)
        elif metric == "AV3_Action_Sync":
            result = route_av3(row_key, qwen35, specialists)
        elif metric in DEFERRED_VISUAL_METRICS:
            result = route_avt(row_key, qwen35, probes, qwen_asr)
        elif metric == "VT3_Prompt_Following":
            result = route_vt3(row_key, broad, qwen_asr)
        else:
            raise KeyError(metric)
        rows.append(
            {
                "schema": "havabench_frozen_subset_metric_route_result_v1",
                "dimension": str(packages[metric]["dimension"]),
                "metric": metric,
                "sample_id": sample_id,
                "video_model": model,
                "prompt_family": samples[(metric, sample_id)].get(
                    "prompt_family"
                ),
                "baseline_label": old_baseline_label(
                    row_key, broad, specialized, probes
                ),
                "metric_route_result": result,
            }
        )

    unusable = [
        row
        for row in rows
        if row["metric_route_result"].get("status") != "ok"
        or row["metric_route_result"].get("label") not in LABEL_SCORE
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "unusable_route_results.json").write_text(
        json.dumps(unusable, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if unusable:
        raise ValueError(
            f"Frozen subset compilation has {len(unusable)} unusable rows."
        )

    with (output_dir / "per_sample_route_results.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    aggregate_rows: list[dict[str, Any]] = []
    for metric, package in packages.items():
        selected = [row for row in rows if row["metric"] == metric]
        labels = Counter(
            row["metric_route_result"]["label"] for row in selected
        )
        score = mean(
            LABEL_SCORE[row["metric_route_result"]["label"]]
            for row in selected
        )
        aggregate_rows.append(
            {
                "dimension": package["dimension"],
                "metric_id": metric,
                "metric_short": metric.split("_", 1)[0],
                "video_model": model,
                "model_label": model_label,
                "samples": len(selected),
                "score_100": round(score, 6),
                "label_A": labels["A"],
                "label_B": labels["B"],
                "label_C": labels["C"],
            }
        )
    write_csv(output_dir / "aggregate_metric_model.csv", aggregate_rows)

    anomalies = build_anomalies(rows)
    write_csv(
        output_dir / "anomaly_queue.csv",
        anomalies
        or [
            {
                "priority": "",
                "anomaly_type": "",
                "metric": "",
                "video_model": "",
                "sample_id": "",
                "route_label": "",
                "baseline_label": "",
                "detail": "",
            }
        ],
    )
    manifest = {
        "schema": "havabench_frozen_subset_route_compilation_v1",
        "run_root": str(run_root.relative_to(ROOT)),
        "legacy_root": str(legacy_root.relative_to(ROOT)),
        "prompt_root": str(prompt_root.relative_to(ROOT)),
        "route_version": "v1-frozen-20260728",
        "metrics": len(packages),
        "models": [model],
        "prompt_cases": len(expected_keys),
        "evaluated_videos": len(rows),
        "usable_route_results": len(rows) - len(unusable),
        "unusable_route_results": len(unusable),
        "aggregation": "A=100, B=50, C=0; arithmetic mean within metric/model",
        "human_labels": "development_reference_only_not_used_in_scoring",
        "anomaly_rows": len(anomalies),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
