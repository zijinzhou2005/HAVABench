from eval_lib.dense_prompt_judge import score_dense_atomic_compliance
from eval_lib.format_fidelity_judge import score_format_fidelity_policy
from eval_lib.rare_scene_judge import score_rare_scene_policy


def test_avt2_missing_format_or_core_text_is_failure() -> None:
    generic = score_format_fidelity_policy(
        format_identity="generic",
        format_sequence="complete",
        visual_grammar="complete",
        audio_script_style="complete",
        cross_modal_fit="complete",
    )
    missing_text = score_format_fidelity_policy(
        format_identity="complete",
        format_sequence="complete",
        visual_grammar="complete",
        audio_script_style="complete",
        cross_modal_fit="complete",
        required_text_status="absent",
        required_text_is_core=True,
    )
    assert generic["label"] == "C"
    assert generic["hard_gate"] == "requested_format_missing_or_wrong"
    assert missing_text["label"] == "C"
    assert missing_text["hard_gate"] == "required_format_text_missing_or_wrong"


def test_avt2_complete_and_partial_routes() -> None:
    complete = score_format_fidelity_policy(
        format_identity="complete",
        format_sequence="complete",
        visual_grammar="complete",
        audio_script_style="complete",
        cross_modal_fit="complete",
        required_text_status="exact",
        required_text_is_core=True,
    )
    partial = score_format_fidelity_policy(
        format_identity="complete",
        format_sequence="mostly_complete",
        visual_grammar="partial",
        audio_script_style="complete",
        cross_modal_fit="partial",
        required_text_status="exact",
        required_text_is_core=True,
    )
    assert complete["label"] == "A"
    assert partial["label"] == "B"


def test_avt3_rare_premise_is_a_hard_gate() -> None:
    ordinary = score_rare_scene_policy(
        rare_setup="ordinary_template",
        base_grounding="complete",
        internal_logic="complete",
        audio_speech_fit="complete",
        temporal_stability="complete",
        cross_modal_unity="complete",
    )
    partial = score_rare_scene_policy(
        rare_setup="complete",
        base_grounding="partial",
        internal_logic="complete",
        audio_speech_fit="complete",
        temporal_stability="partial",
        cross_modal_unity="complete",
    )
    assert ordinary["label"] == "C"
    assert ordinary["hard_gate"] == "rare_or_fictional_premise_missing"
    assert partial["label"] == "B"


def test_avt4_any_failed_essential_requirement_is_failure() -> None:
    result = score_dense_atomic_compliance(
        [
            {"id": "subject", "essential": True, "status": "complete"},
            {"id": "action", "essential": True, "status": "missing"},
            {"id": "lighting", "essential": False, "status": "complete"},
        ]
    )
    assert result["label"] == "C"
    assert result["hard_gate"] == "essential_atomic_requirement_failed"
    assert result["failed_essential_ids"] == ["action"]


def test_avt4_complete_and_nonessential_partial_routes() -> None:
    complete = score_dense_atomic_compliance(
        [
            {"id": "subject", "essential": True, "status": "complete"},
            {"id": "action", "essential": True, "status": "complete"},
            {"id": "audio", "essential": True, "status": "complete"},
        ]
    )
    partial = score_dense_atomic_compliance(
        [
            {"id": "subject", "essential": True, "status": "complete"},
            {"id": "action", "essential": True, "status": "complete"},
            {"id": "lighting", "essential": False, "status": "partial"},
        ]
    )
    assert complete["label"] == "A"
    assert partial["label"] == "B"


def test_avt_corrupt_media_is_excluded() -> None:
    result = score_dense_atomic_compliance([], media_readable=False)
    assert result["status"] == "exclude_corrupt_media"
    assert result["label"] is None
