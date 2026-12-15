import json
from pathlib import Path

import pytest

from eval_lib.metric_route_executor import (
    build_formal_media_gate,
    execute_metric_route,
    load_route_config,
    resolve_policy_function,
)
from video_generation.generation_receipt import write_generation_receipt


def test_all_twenty_routes_resolve() -> None:
    config = load_route_config()
    assert len(config["routes"]) == 20
    for metric in config["routes"]:
        function, route = resolve_policy_function(metric)
        assert callable(function)
        assert route["status"].startswith("frozen")


def test_executes_policy_and_normalizes_result() -> None:
    result = execute_metric_route(
        metric="VT4_Camera_Control",
        sample_id="VT4_001",
        evidence={
            "camera_motion_presence": "complete",
            "direction_target": "complete",
            "temporal_order": "complete",
            "background_parallax": "complete",
            "subject_motion_only": False,
        },
    )
    assert result["status"] == "ok"
    assert result["label"] == "A"
    assert result["score_0_2"] == 2
    assert result["decision_source"].endswith("score_camera_control_policy")


def test_rejects_missing_and_unknown_evidence() -> None:
    with pytest.raises(ValueError, match="missing=.*direction_target"):
        execute_metric_route(
            metric="VT4_Camera_Control",
            sample_id="VT4_001",
            evidence={
                "camera_motion_presence": "complete",
                "temporal_order": "complete",
                "background_parallax": "complete",
                "unexpected": True,
            },
        )


def test_formal_receipt_gate_withholds_stale_media(tmp_path: Path) -> None:
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"video-v1")
    job = {
        "sample_id": "VT4_001",
        "id": 1,
        "prompt": "pan left",
        "prompt_field": "prompt_ltx",
        "mode": "t2v",
    }
    write_generation_receipt(media_path=media, job=job, model="ltx23")
    media.write_bytes(b"video-v2")

    gate = build_formal_media_gate(
        media_path=media,
        sample_id="VT4_001",
        model="ltx23",
        prompt="pan left",
    )
    result = execute_metric_route(
        metric="VT4_Camera_Control",
        sample_id="VT4_001",
        evidence={},
        media_gate=gate,
    )
    assert gate["verified"] is False
    assert "media_sha256_mismatch" in gate["errors"]
    assert result["status"] == "withheld"
    assert result["label"] is None


def test_formal_media_gate_allows_explicit_legacy_attestation(
    tmp_path: Path,
) -> None:
    media = tmp_path / "legacy.mp4"
    media.write_bytes(b"legacy-media")
    gate = build_formal_media_gate(
        media_path=media,
        sample_id="V1_001",
        model="ltx23",
        prompt="unchanged frozen prompt",
        allow_legacy_no_receipt=True,
    )
    assert gate["verified"] is True
    assert gate["status"] == "verified_legacy_attestation"
    assert gate["warnings"] == ["legacy_media_has_no_generation_receipt"]


def test_receipt_json_does_not_expose_prompt(tmp_path: Path) -> None:
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"video")
    write_generation_receipt(
        media_path=media,
        job={
            "sample_id": "A1_001",
            "id": 1,
            "prompt": "private prompt",
            "prompt_field": "prompt",
            "mode": "t2v",
        },
        model="ltx23",
    )
    payload = json.loads(
        media.with_suffix(".mp4.generation.json").read_text(encoding="utf-8")
    )
    assert "prompt" not in payload
