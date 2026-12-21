import pytest

pytest.importorskip("transformers")

from eval_lib.experts.av2_active_speaker_external import normalize_score, resolve_score


def test_explicit_100_field_keeps_subunit_score() -> None:
    score, field, meta = resolve_score(
        {"av2_active_speaker_external_100": 0.5},
        "av2_active_speaker_external_100",
    )

    assert score == 0.5
    assert field == "av2_active_speaker_external_100"
    assert meta["normalization"] == "0_100_direct"


def test_unit_interval_confidence_is_scaled() -> None:
    score, meta = normalize_score(0.5, field_name="confidence")

    assert score == 50.0
    assert meta["normalization"] == "0_1_to_0_100"
