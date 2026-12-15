import pytest

from eval_lib.route_result import (
    build_metric_route_result,
    build_route_result_from_policy,
    summarize_metric_route_results,
)


def test_build_route_result_normalizes_label_and_score() -> None:
    result = build_metric_route_result(
        metric="AV1_Lip_Sync",
        sample_id="AV1_001",
        status="ok",
        label="a",
        decision_source="syncnet",
        hard_gates=[{"name": "speech_present", "status": "pass"}],
    )

    assert result["label"] == "A"
    assert result["score_0_2"] == 2
    assert result["score_0_1"] == 1.0


def test_non_ok_result_cannot_carry_label() -> None:
    with pytest.raises(ValueError, match="must not carry"):
        build_metric_route_result(
            metric="AV1_Lip_Sync",
            sample_id="AV1_001",
            status="excluded",
            label="C",
            reason="Unreadable media",
        )


def test_incomplete_route_results_are_withheld() -> None:
    result = build_metric_route_result(
        metric="AT1_Text_Recall",
        sample_id="AT1_001",
        status="ok",
        label="A",
        decision_source="dual_asr_deterministic",
    )

    summary = summarize_metric_route_results(
        "AT1_Text_Recall",
        [result],
        expected_samples=2,
    )

    assert summary["status"] == "withheld_incomplete_normalized_route_results"


def test_policy_adapter_preserves_objective_failure_as_scored_c() -> None:
    result = build_route_result_from_policy(
        metric="AV1_Lip_Sync",
        sample_id="AV1_001",
        policy_result={
            "status": "ok",
            "label": "C",
            "hard_gate": "sustained_offset_outside_tolerance",
        },
        decision_source="syncnet_vad_face_tracks",
    )

    assert result["status"] == "ok"
    assert result["label"] == "C"
    assert result["hard_gates"][0]["status"] == "fail"


def test_policy_adapter_excludes_only_unreadable_media() -> None:
    result = build_route_result_from_policy(
        metric="AV1_Lip_Sync",
        sample_id="AV1_001",
        policy_result={"status": "exclude_corrupt_media", "label": None},
        decision_source="syncnet_vad_face_tracks",
    )

    assert result["status"] == "excluded"
    assert result["reason"] == "corrupt_or_unreadable_media"
