from __future__ import annotations

import json
from typing import Any

FAMILY_FOCUS = {
    "subtle_head_face_motion_from_image": "blink, gaze shift, small nod, then return to original pose; not just camera wobble",
    "speech_hand_gesture_from_image": "visible speaking motion plus two small hand gestures near the named object",
    "hand_object_interaction_from_image": "hand reaches for the named object, lifts it slightly, and sets it back naturally",
    "pose_to_body_action_from_image": "larger body pose change with clear beginning, middle, and end",
    "route_and_space_motion_from_image": "subject takes two steps through the scene while passing stable background anchors",
    "background_state_transition_from_image": "subject moves toward a doorway or adjacent area and the background changes gradually but coherently",
}

STATUS_SCORES = {
    "complete": 2,
    "clear": 2,
    "good": 2,
    "mostly_complete": 2,
    "partial": 1,
    "weak": 1,
    "too_weak": 1,
    "uncertain": 1,
    "failed": 0,
    "missing": 0,
    "wrong": 0,
    "absent": 0,
    "static": 0,
    "camera_only": 0,
    "unjudgeable": 0,
}

LABEL_SCORES = {"A": 100.0, "B": 65.0, "C": 0.0}


def normalize_status(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    text = "_".join(text.split())
    aliases = {
        "present": "complete",
        "yes": "complete",
        "ok": "complete",
        "mostly": "mostly_complete",
        "mostly_clear": "mostly_complete",
        "partly": "partial",
        "limited": "weak",
        "minor": "weak",
        "ambiguous": "uncertain",
        "no": "missing",
        "none": "missing",
        "not_visible": "missing",
        "not_judgeable": "unjudgeable",
        "mismatch": "wrong",
        "still": "static",
        "near_static": "static",
        "only_camera_motion": "camera_only",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_scene_motion_policy(
    *,
    reference_preservation: str,
    real_subject_motion: str,
    action_completion: str,
    motion_continuity: str,
    camera_only_motion: bool = False,
    media_readable: bool = True,
) -> dict[str, Any]:
    evidence = {
        "reference_preservation": normalize_status(reference_preservation),
        "real_subject_motion": normalize_status(real_subject_motion),
        "action_completion": normalize_status(action_completion),
        "motion_continuity": normalize_status(motion_continuity),
        "camera_only_motion": bool(camera_only_motion),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "evidence": evidence,
        }
    failed = {"failed", "missing", "wrong", "absent", "static", "near_static"}
    hard_gate = None
    if evidence["reference_preservation"] in failed:
        hard_gate = "reference_subject_or_anchor_collapse"
    elif evidence["camera_only_motion"] or evidence["real_subject_motion"] in failed:
        hard_gate = "missing_real_subject_motion"
    elif evidence["action_completion"] in failed:
        hard_gate = "requested_action_not_completed"
    elif evidence["motion_continuity"] in failed:
        hard_gate = "subject_motion_physically_broken"
    if hard_gate:
        label = "C"
    elif any(
        status_score(value) == 1
        for key, value in evidence.items()
        if key != "camera_only_motion"
    ):
        label = "B"
    else:
        label = "A"
    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "evidence": evidence,
    }


def _text_blob(*values: Any) -> str:
    parts: list[str] = []
    for value in values:
        if isinstance(value, (dict, list)):
            parts.append(json.dumps(value, ensure_ascii=False))
        elif value is not None:
            parts.append(str(value))
    return " ".join(parts).lower()


def score_scene_motion_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    expected_keys = {
        "reference_start_preservation",
        "motion_trace",
        "motion_activation",
        "requested_motion_match",
        "motion_quality",
        "anchor_stability",
    }
    if not isinstance(parsed, dict) or not expected_keys.issubset(parsed):
        return {
            "status": "malformed_or_unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "reference_score": None,
            "trace_score": None,
            "activation_score": None,
            "requested_motion_score": None,
            "quality_score": None,
            "anchor_score": None,
        }

    reference = parsed.get("reference_start_preservation") if isinstance(parsed.get("reference_start_preservation"), dict) else {}
    trace = parsed.get("motion_trace") if isinstance(parsed.get("motion_trace"), dict) else {}
    activation = parsed.get("motion_activation") if isinstance(parsed.get("motion_activation"), dict) else {}
    requested = parsed.get("requested_motion_match") if isinstance(parsed.get("requested_motion_match"), dict) else {}
    quality = parsed.get("motion_quality") if isinstance(parsed.get("motion_quality"), dict) else {}
    anchors = parsed.get("anchor_stability") if isinstance(parsed.get("anchor_stability"), dict) else {}

    reference_score = status_score(reference.get("status"))
    trace_score = status_score(trace.get("status"))
    activation_score = status_score(activation.get("status"))
    requested_score = status_score(requested.get("status"))
    quality_score = status_score(quality.get("status"))
    anchor_score = status_score(anchors.get("status"))

    camera_only = bool(trace.get("camera_motion_only")) or normalize_status(trace.get("status")) == "camera_only"
    evidence_text = _text_blob(
        trace.get("actual_motion_type"),
        trace.get("observed_motion_events"),
        activation.get("evidence"),
        activation.get("issues"),
        requested.get("evidence"),
        requested.get("missing_or_wrong"),
        quality.get("evidence"),
        quality.get("issues"),
        anchors.get("evidence"),
        anchors.get("issues"),
        parsed.get("reason"),
    )
    fake_transition = any(
        keyword in evidence_text
        for keyword in (
            "cross-dissolve",
            "cross dissolve",
            "fade",
            "hard cut",
            "jump cut",
            "teleport",
            "overlay transition",
            "visual transition",
            "instead of a physical",
            "not a physical",
        )
    )
    if camera_only:
        trace_score = 0
        activation_score = 0
        requested_score = 0
    if fake_transition:
        trace_score = min(trace_score, 1)
        requested_score = min(requested_score, 1)
        quality_score = min(quality_score, 1)
        anchor_score = min(anchor_score, 1)

    total = reference_score + trace_score + activation_score + requested_score + quality_score + anchor_score
    max_score = 12
    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "reference_score": reference_score,
        "trace_score": trace_score,
        "activation_score": activation_score,
        "requested_motion_score": requested_score,
        "quality_score": quality_score,
        "anchor_score": anchor_score,
        "reference_status": normalize_status(reference.get("status")),
        "trace_status": normalize_status(trace.get("status")),
        "activation_status": normalize_status(activation.get("status")),
        "requested_motion_status": normalize_status(requested.get("status")),
        "quality_status": normalize_status(quality.get("status")),
        "anchor_status": normalize_status(anchors.get("status")),
        "observed_reference_match": reference.get("evidence"),
        "observed_motion_trace": trace.get("observed_motion_events", []),
        "actual_motion_type": trace.get("actual_motion_type"),
        "camera_motion_only": trace.get("camera_motion_only"),
        "fake_transition_detected": fake_transition,
        "activation_issues": activation.get("issues", []),
        "requested_motion_issues": requested.get("missing_or_wrong", []),
        "quality_issues": quality.get("issues", []),
        "anchor_issues": anchors.get("issues", []),
    }


def build_scene_motion_extraction_prompt(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "")
    schema = {
        "reference_start_preservation": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether the generated video starts from and preserves the reference image subject, outfit, props, background layout, and composition",
            "missing_or_wrong": ["identity/layout/prop/background mismatch, or empty list"],
        },
        "motion_trace": {
            "status": "complete|mostly_complete|partial|failed|uncertain|static|camera_only|unjudgeable",
            "actual_motion_type": "face/head|speaking_gesture|hand_object|body_pose|route_walking|background_transition|camera_only|static|mixed|uncertain",
            "camera_motion_only": False,
            "observed_motion_events": [
                {"time_range": "seconds or unknown", "event": "actual visible motion", "evidence": "visual evidence"}
            ],
        },
        "motion_activation": {
            "status": "complete|mostly_complete|partial|weak|failed|static|camera_only|uncertain",
            "evidence": "whether the still reference becomes a real moving scene through subject/object/background motion",
            "issues": ["nearly static, only zoom/pan/camera wobble, loop/flicker, or empty list"],
        },
        "requested_motion_match": {
            "status": "complete|mostly_complete|partial|weak|failed|wrong|uncertain",
            "evidence": "whether the specific requested motion type and difficulty level occur",
            "missing_or_wrong": ["missing step, wrong object, too weak for requested level, wrong direction, no background transition, or empty list"],
        },
        "motion_quality": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "smoothness, physical plausibility, body/object contact, and absence of warping during motion",
            "issues": ["stiff, warped, abrupt, contact failure, identity collapse, or empty list"],
        },
        "anchor_stability": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether key reference anchors and scene geometry remain coherent while motion happens",
            "issues": ["background drift, prop replacement, layout collapse, lighting/space break, or empty list"],
        },
        "reason": "concise evidence-based summary",
    }
    return (
        "You are auditing HAVABench VT2 scene-motion ability for TI2V. Return JSON only.\n"
        "You are given the reference image first and the generated video second. Compare them visually. Ignore audio and do not judge speech wording.\n"
        "First extract actual visible motion events, then score whether the video really animates the reference image according to the prompt.\n"
        "Do not reward static images, pure camera zoom/pan, flicker, or caption overlays as real subject/object/background motion.\n"
        "For background or route changes, do not count a cross-dissolve, fade, hard cut, jump cut, or teleporting scene swap as a coherent physical scene transition. Mark it partial or failed unless the subject, camera, and background anchors move through space continuously.\n"
        "Do not infer success from the text prompt; mark requested motion missing unless visible in the video.\n\n"
        f"Prompt family: {family}\n"
        f"Expected motion focus: {FAMILY_FOCUS.get(family, 'requested motion from the reference image')}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: visual evidence clearly satisfies the subrequirement.\n"
        "- mostly_complete: clear success with only minor weakness.\n"
        "- partial/weak: some related motion exists but it is incomplete, too small, ambiguous, or misses an important step.\n"
        "- failed/wrong/static/camera_only: requested motion is absent, wrong, static, or replaced by camera motion/flicker.\n"
        "- uncertain/unjudgeable: video is too unclear to assess.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Keep evidence lists short: at most five motion events or issues per field."
    )
