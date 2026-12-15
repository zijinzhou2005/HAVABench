from __future__ import annotations

import pytest

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "paper/aaai2027/sec/metric_table.tex").exists():
    pytest.skip("paper sources are not part of this repo", allow_module_level=True)


def test_route_registry_and_regenerated_media_are_frozen() -> None:
    registry = json.loads(
        (ROOT / "data/evaluator_routes_v1.json").read_text(encoding="utf-8")
    )
    routes = registry["routes"]
    assert len(routes) == 20
    assert not [
        metric
        for metric, route in routes.items()
        if "in_progress" in str(route["status"])
    ]

    audit = json.loads(
        (
            ROOT
            / "paper/aaai2027/artifacts/prompt_refinement_20260728/"
            "formal_media_regeneration_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert audit["changed_samples"] == 80
    assert audit["expected_media"] == 320
    assert audit["status_counts"] == {"verified_current": 320}
    assert audit["regeneration_required"] == 0


def test_metric_table_matches_frozen_mllm_roles() -> None:
    table = (ROOT / "paper/aaai2027/sec/metric_table.tex").read_text(
        encoding="utf-8"
    )
    assert (
        "AT1 Text Recall &\n"
        "Whether the generated speech reproduces required words"
    ) in table
    assert (
        "without omission, substitution, or reordering. &\n"
        "-- & Whisper and Qwen3-ASR"
    ) in table
    assert (
        "AV1 Lip Sync &\n"
        "Whether mouth motion starts, pauses, and ends with speech"
    ) in table
    assert (
        "including side views and partial occlusion. &\n"
        "-- & SyncNet"
    ) in table
    assert (
        "fits the speaker's role, and avoids generic filler, repetition, or "
        "prompt reading. &\n"
        "3.5 & Qwen3-ASR transcript"
    ) in table
