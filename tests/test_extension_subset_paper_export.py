from __future__ import annotations

import csv
import json

from paper.aaai2027.scripts.export_extension_subset_results_20260729 import (
    METRIC_META,
    MODELS,
    load_subset,
    render_main_table,
    render_narrative,
    render_subset_table,
)


def full_scores() -> dict[str, dict[str, float]]:
    return {
        metric: {
            model: float(index * 10 + model_index)
            for model_index, model in enumerate(MODELS)
        }
        for index, (_, metric, _, _) in enumerate(METRIC_META)
    }


def subset_scores(offset: float) -> dict[str, float]:
    return {
        metric: offset + index
        for index, (_, metric, _, _) in enumerate(METRIC_META)
    }


def test_main_table_keeps_reserved_shape_and_marks_subset_scope() -> None:
    rendered = render_main_table(
        full_scores(),
        {
            "mova": subset_scores(10.0),
            "wan27": subset_scores(20.0),
            "seedance20_standard": None,
            "veo31_fast": None,
        },
    )
    assert "\\multicolumn{10}" in rendered
    assert "\\cmidrule(lr){3-7}" in rendered
    assert "\\cmidrule(lr){8-10}" in rendered
    assert "\\textbf{Seedance}" in rendered
    assert rendered.count("\\\\") >= 20


def test_subset_table_reports_current_sample_counts() -> None:
    rendered = render_subset_table(
        {
            "mova": subset_scores(10.0),
            "wan27": subset_scores(20.0),
            "seedance20_standard": subset_scores(30.0),
            "veo31_fast": subset_scores(40.0),
        }
    )
    assert "\\textbf{(n=14)}" in rendered
    assert rendered.count("\\textbf{(n=6)}") == 3
    assert "diagnostic rather than a paired full-suite leaderboard" in rendered


def test_extension_narrative_reports_only_completed_models() -> None:
    rendered = render_narrative(
        {
            "mova": subset_scores(10.0),
            "wan27": None,
            "seedance20_standard": subset_scores(30.0),
            "veo31_fast": None,
        }
    )
    assert "MOVA" in rendered
    assert "Seedance 2.0" in rendered
    assert "Wan 2.7" not in rendered
    assert "Veo 3.1 Fast" not in rendered


def test_load_subset_accepts_frozen_mova_internal_model_id(tmp_path) -> None:
    compiled = tmp_path / "compiled"
    compiled.mkdir()
    (compiled / "manifest.json").write_text(
        json.dumps(
            {
                "metrics": 20,
                "evaluated_videos": 280,
                "usable_route_results": 280,
                "unusable_route_results": 0,
            }
        ),
        encoding="utf-8",
    )
    with (compiled / "aggregate_metric_model.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("metric_id", "video_model", "samples", "score_100"),
        )
        writer.writeheader()
        for index, (_, metric, _, _) in enumerate(METRIC_META):
            writer.writerow(
                {
                    "metric_id": metric,
                    "video_model": "mova720_selected280",
                    "samples": 14,
                    "score_100": float(index),
                }
            )

    scores = load_subset("mova", compiled, 280, 14)

    assert scores is not None
    assert len(scores) == 20
