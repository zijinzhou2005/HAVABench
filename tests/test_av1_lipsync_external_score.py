from eval_lib.experts.av1_lipsync_external import (
    normalize_score,
    payload_judgeability_status,
    resolve_score,
)


def test_explicit_100_field_keeps_subunit_score() -> None:
    score, field, meta = resolve_score(
        {"av1_lipsync_external_100": 0.0968},
        "av1_lipsync_external_100",
    )

    assert score == 0.0968
    assert field == "av1_lipsync_external_100"
    assert meta["normalization"] == "0_100_direct"


def test_unit_interval_field_is_scaled() -> None:
    score, meta = normalize_score(0.42, field_name="confidence")

    assert score == 42.0
    assert meta["normalization"] == "0_1_to_0_100"


def test_missing_face_track_is_unjudgeable_not_zero_score() -> None:
    status = payload_judgeability_status(
        {
            "status": "no_eligible_face_track",
            "av1_lipsync_external_100": 0.0,
        }
    )

    assert status == "unjudgeable_no_eligible_face_track"
