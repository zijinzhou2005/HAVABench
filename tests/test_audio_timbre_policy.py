from eval_lib.audio_timbre_judge import (
    build_family_specific_timbre_comparison_prompt,
    score_family_specific_timbre_evidence,
)


def test_wrong_source_identity_is_c_not_b() -> None:
    result = score_family_specific_timbre_evidence(
        target_presence="partial",
        source_identity="wrong",
        stability="complete",
        realism="complete",
        non_target_leakage="partial",
    )
    assert result["label"] == "C"
    assert result["hard_gate"] == "wrong_source_or_timbre_identity"


def test_missing_target_is_generation_failure() -> None:
    result = score_family_specific_timbre_evidence(
        target_presence="missing",
        source_identity="uncertain",
    )
    assert result["label"] == "C"
    assert result["hard_gate"] == "target_source_missing"


def test_related_but_ambiguous_timbre_is_b() -> None:
    result = score_family_specific_timbre_evidence(
        target_presence="complete",
        source_identity="partial",
        stability="complete",
        realism="complete",
        non_target_leakage="complete",
    )
    assert result["label"] == "B"
    assert result["score"] == 65.0


def test_clear_stable_matching_timbre_is_a() -> None:
    result = score_family_specific_timbre_evidence(
        target_presence="complete",
        source_identity="complete",
        stability="complete",
        realism="complete",
        non_target_leakage="complete",
    )
    assert result["label"] == "A"
    assert result["score"] == 100.0


def test_corrupt_media_is_excluded_but_missing_sound_is_not() -> None:
    result = score_family_specific_timbre_evidence(
        target_presence="missing",
        source_identity="missing",
        media_readable=False,
    )
    assert result["status"] == "exclude_corrupt_media"
    assert result["label"] is None


def test_comparison_prompt_makes_wrong_source_rule_explicit() -> None:
    prompt = build_family_specific_timbre_comparison_prompt(
        prompt_family="material_contrast_timbre",
        target_description="leather zipper pull followed by metal buckle click",
        blind_observation={
            "sound_events": ["camera shutter operation"],
            "summary": "A camera shutter winds and fires.",
        },
    )
    assert "must use source_identity=wrong, not partial" in prompt
    assert "Independent blind observation" in prompt
