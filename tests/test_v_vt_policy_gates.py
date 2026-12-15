from eval_lib.camera_control_judge import score_camera_control_policy
from eval_lib.motion_continuity_judge import score_motion_continuity_policy
from eval_lib.prompt_following_judge import score_prompt_following_policy
from eval_lib.scene_motion_judge import score_scene_motion_policy
from eval_lib.structural_artifact_judge import score_structural_artifact_policy
from eval_lib.subject_scene_grounding_judge import (
    score_subject_scene_grounding_policy,
)
from eval_lib.visual_temporal_consistency_judge import score_visual_temporal_policy


def test_v1_identity_or_object_reset_is_c() -> None:
    result = score_visual_temporal_policy(
        subject_identity="complete",
        clothing_body="complete",
        scene_anchors="complete",
        prop_objects="missing",
        long_range_reappearance="complete",
    )
    assert result["label"] == "C"
    assert "prop_objects" in result["failed_axes"]


def test_v2_only_in_scope_structural_axes_can_hard_fail() -> None:
    clean = score_structural_artifact_policy(
        target_visibility="complete",
        human_anatomy="complete",
        object_structure="complete",
        contact_occlusion="complete",
        artifact_absence="absent",
    )
    broken = score_structural_artifact_policy(
        target_visibility="complete",
        human_anatomy="deformed",
        object_structure="complete",
        contact_occlusion="complete",
        artifact_absence="absent",
    )
    assert clean["label"] == "A"
    assert broken["label"] == "C"


def test_v3_missing_core_phase_is_c_and_minor_stiffness_is_b() -> None:
    missing = score_motion_continuity_policy(
        core_action_completion="complete",
        phase_order="missing",
        transition_continuity="complete",
        object_contact_state="complete",
        physical_plausibility="complete",
    )
    stiff = score_motion_continuity_policy(
        core_action_completion="complete",
        phase_order="complete",
        transition_continuity="partial",
        object_contact_state="complete",
        physical_plausibility="complete",
    )
    assert missing["label"] == "C"
    assert stiff["label"] == "B"


def test_vt1_and_vt3_use_atomic_core_gates() -> None:
    checks = [
        {"id": "subject", "essential": True, "status": "complete"},
        {"id": "named_prop", "essential": True, "status": "missing"},
        {"id": "lighting", "essential": False, "status": "complete"},
    ]
    grounding = score_subject_scene_grounding_policy(checks)
    following = score_prompt_following_policy(checks)
    assert grounding["label"] == "C"
    assert following["label"] == "C"


def test_vt2_camera_only_motion_does_not_count() -> None:
    result = score_scene_motion_policy(
        reference_preservation="complete",
        real_subject_motion="complete",
        action_completion="complete",
        motion_continuity="complete",
        camera_only_motion=True,
    )
    assert result["label"] == "C"
    assert result["hard_gate"] == "missing_real_subject_motion"


def test_vt4_subject_motion_does_not_substitute_camera_control() -> None:
    result = score_camera_control_policy(
        camera_motion_presence="complete",
        direction_target="complete",
        temporal_order="complete",
        background_parallax="missing",
        subject_motion_only=True,
    )
    assert result["label"] == "C"
    assert result["hard_gate"] == "requested_camera_motion_not_verified"


def test_v_vt_corrupt_media_is_excluded() -> None:
    result = score_camera_control_policy(
        camera_motion_presence="missing",
        direction_target="missing",
        temporal_order="missing",
        background_parallax="missing",
        media_readable=False,
    )
    assert result["status"] == "exclude_corrupt_media"
    assert result["label"] is None
