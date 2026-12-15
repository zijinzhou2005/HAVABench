from eval_lib.action_sync_judge import score_action_sync_policy
from eval_lib.lip_sync_judge import score_lip_sync_policy
from eval_lib.speaker_attribution_judge import score_speaker_attribution_policy
from eval_lib.speech_naturalness_judge import score_speech_naturalness_policy
from eval_lib.ui_layout_judge import score_ui_layout_policy
from eval_lib.visible_text_judge import score_visible_text_consistency_policy


def test_a1_severe_artifact_is_c_and_mild_prosody_issue_is_b() -> None:
    severe = score_speech_naturalness_policy(
        speech_presence="complete",
        intelligibility="complete",
        prosody_pacing="complete",
        voice_continuity="complete",
        artifact_control="severe_artifact",
    )
    mild = score_speech_naturalness_policy(
        speech_presence="complete",
        intelligibility="complete",
        prosody_pacing="minor_issue",
        voice_continuity="complete",
        artifact_control="complete",
    )
    assert severe["label"] == "C"
    assert mild["label"] == "B"


def test_av1_scores_every_required_visible_speaker_track() -> None:
    result = score_lip_sync_policy(
        [
            {"speaker_id": "left", "required": True, "status": "complete"},
            {"speaker_id": "right", "required": True, "status": "missing"},
        ],
        speech_present=True,
    )
    assert result["label"] == "C"
    assert result["hard_gate"] == "required_speaker_lip_sync_failed"


def test_av2_missing_required_speaking_person_is_c() -> None:
    result = score_speaker_attribution_policy(
        required_speakers=[
            {"speaker_id": "left", "present": True, "has_required_turn": True},
            {"speaker_id": "right", "present": True, "has_required_turn": False},
        ],
        active_speaker_localization="complete",
        voice_person_binding="complete",
        turn_order_boundaries="complete",
        silent_listener_control="complete",
        offscreen_visible_policy="complete",
    )
    assert result["label"] == "C"
    assert result["failed_speaker_ids"] == ["right"]


def test_av3_wrong_action_cannot_pass_because_other_event_is_synchronized() -> None:
    result = score_action_sync_policy(
        requested_visible_event="wrong",
        requested_audio_event="complete",
        source_binding="complete",
        onset_alignment="complete",
        rhythm_duration="complete",
        order_reaction_logic="complete",
    )
    assert result["label"] == "C"
    assert result["hard_gate"] == "requested_visible_action_missing_or_wrong"


def test_avt1_ocr_and_cross_modal_consistency_are_core() -> None:
    wrong_text = score_visible_text_consistency_policy(
        ocr_status="wrong",
        readability="high",
        temporal_stability="stable",
        speech_text_consistency="consistent",
    )
    exact = score_visible_text_consistency_policy(
        ocr_status="exact",
        readability="high",
        temporal_stability="stable",
        speech_text_consistency="consistent",
    )
    assert wrong_text["label"] == "C"
    assert exact["label"] == "A"


def test_avt5_missing_region_or_required_text_is_c() -> None:
    missing_region = score_ui_layout_policy(
        ui_type_match="complete",
        required_regions=[
            {"name": "sidebar", "essential": True, "status": "missing"},
        ],
        required_text_status="exact",
        layout_stability="stable",
    )
    missing_text = score_ui_layout_policy(
        ui_type_match="complete",
        required_regions=[
            {"name": "sidebar", "essential": True, "status": "complete"},
        ],
        required_text_status="absent",
        layout_stability="stable",
    )
    assert missing_region["label"] == "C"
    assert missing_text["label"] == "C"


def test_remaining_metric_corrupt_media_is_excluded() -> None:
    result = score_lip_sync_policy([], speech_present=False, media_readable=False)
    assert result["status"] == "exclude_corrupt_media"
    assert result["label"] is None
