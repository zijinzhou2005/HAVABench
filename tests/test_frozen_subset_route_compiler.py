from __future__ import annotations

import json

import pytest

from eval_tools.compile_frozen_subset_routes_20260729 import (
    force_model,
    load_prompt_packages,
)


def test_load_prompt_packages_accepts_twenty_metric_subset(tmp_path) -> None:
    for index in range(20):
        metric = f"M{index:02d}_Metric"
        path = tmp_path / f"D{index % 6}" / f"{metric}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "metric_id": metric,
                    "dimension": f"D{index % 6}",
                    "samples": [{"sample_id": f"M{index:02d}_001"}],
                }
            ),
            encoding="utf-8",
        )

    packages, samples = load_prompt_packages(tmp_path)

    assert len(packages) == 20
    assert len(samples) == 20


def test_force_model_rejects_duplicate_metric_sample_rows() -> None:
    row = {"metric": "A1_Speech_Naturalness", "sample_id": "A1_001"}
    with pytest.raises(ValueError, match="Duplicate evidence row"):
        force_model([row, row], "provider_model")
