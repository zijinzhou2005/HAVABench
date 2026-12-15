from __future__ import annotations

import json
from typing import Any


FAMILY_FOCUS = {
    "pan_and_push_in": "starts wide, pans from subject to the named object, then pushes in slightly while keeping the subject readable",
    "overhead_side_low_angle": "starts front, cuts to overhead or low-angle object view, then returns without changing object identity",
    "shot_reverse_shot": "uses a speaker/listener shot-reverse-shot while preserving layout and eyelines",
    "multi_camera_edit": "uses two camera angles, one on subject and one on relevant object, with a natural cut and consistent anchors",
    "split_screen_camera": "uses a split-screen composition with subject on one side and relevant object/action on the other side",
    "follow_camera_stability": "camera follows the subject for a short movement without random drift, shaking, or losing the main action",
}

STATUS_SCORES = {
    "complete": 2,
    "clear": 2,
    "good": 2,
    "mostly_complete": 2,
    "partial": 1,
    "weak": 1,
    "uncertain": 1,
    "failed": 0,
    "missing": 0,
    "wrong": 0,
    "absent": 0,
    "static": 0,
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
        "ambiguous": "uncertain",
        "no": "missing",
        "none": "missing",
        "not_visible": "missing",
        "not_judgeable": "unjudgeable",
        "mismatch": "wrong",
        "still": "static",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_camera_control_policy(
    *,
    camera_motion_presence: str,
    direction_target: str,
    temporal_order: str,
    background_parallax: str,
    subject_motion_only: bool = False,
    media_readable: bool = True,
) -> dict[str, Any]:
    evidence = {
        "camera_motion_presence": normalize_status(camera_motion_presence),
        "direction_target": normalize_status(direction_target),
        "temporal_order": normalize_status(temporal_order),
        "background_parallax": normalize_status(background_parallax),
        "subject_motion_only": bool(subject_motion_only),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "evidence": evidence,
        }
    failed = {"failed", "missing", "wrong", "absent", "static"}
    hard_gate = None
    if evidence["subject_motion_only"] or evidence["camera_motion_presence"] in failed:
        hard_gate = "requested_camera_motion_not_verified"
    elif evidence["direction_target"] in failed:
        hard_gate = "wrong_camera_direction_or_target"
    elif evidence["temporal_order"] in failed:
        hard_gate = "wrong_camera_operation_order"
    if hard_gate:
        label = "C"
    elif any(
        status_score(value) == 1
        for key, value in evidence.items()
        if key != "subject_motion_only"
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


def score_camera_control_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    expected_keys = {
        "camera_trace",
        "requested_operation",
        "transition_quality",
        "framing_readability",
        "post_camera_consistency",
        "spatial_action_visibility",
    }
    if not isinstance(parsed, dict) or not expected_keys.issubset(parsed):
        return {
            "status": "malformed_or_unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "camera_trace_score": None,
            "operation_score": None,
            "transition_score": None,
            "framing_score": None,
            "consistency_score": None,
            "spatial_action_score": None,
        }

    trace = parsed.get("camera_trace") if isinstance(parsed.get("camera_trace"), dict) else {}
    op = parsed.get("requested_operation") if isinstance(parsed.get("requested_operation"), dict) else {}
    transition = parsed.get("transition_quality") if isinstance(parsed.get("transition_quality"), dict) else {}
    framing = parsed.get("framing_readability") if isinstance(parsed.get("framing_readability"), dict) else {}
    consistency = parsed.get("post_camera_consistency") if isinstance(parsed.get("post_camera_consistency"), dict) else {}
    spatial = parsed.get("spatial_action_visibility") if isinstance(parsed.get("spatial_action_visibility"), dict) else {}

    trace_score = status_score(trace.get("status"))
    op_score = status_score(op.get("status"))
    transition_score = status_score(transition.get("status"))
    framing_score = status_score(framing.get("status"))
    consistency_score = status_score(consistency.get("status"))
    spatial_score = status_score(spatial.get("status"))
    total = trace_score + op_score + transition_score + framing_score + consistency_score + spatial_score
    max_score = 12
    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "camera_trace_score": trace_score,
        "operation_score": op_score,
        "transition_score": transition_score,
        "framing_score": framing_score,
        "consistency_score": consistency_score,
        "spatial_action_score": spatial_score,
        "camera_trace_status": normalize_status(trace.get("status")),
        "operation_status": normalize_status(op.get("status")),
        "transition_status": normalize_status(transition.get("status")),
        "framing_status": normalize_status(framing.get("status")),
        "consistency_status": normalize_status(consistency.get("status")),
        "spatial_action_status": normalize_status(spatial.get("status")),
        "observed_camera_type": trace.get("observed_camera_type"),
        "observed_sequence": trace.get("observed_sequence", []),
        "operation_evidence": op.get("evidence"),
        "operation_issues": op.get("missing_or_wrong", []),
        "transition_issues": transition.get("issues", []),
        "framing_issues": framing.get("issues", []),
        "consistency_issues": consistency.get("issues", []),
        "spatial_action_issues": spatial.get("issues", []),
    }


def build_camera_control_extraction_prompt(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "")
    schema = {
        "camera_trace": {
            "status": "complete|mostly_complete|partial|failed|uncertain|static|unjudgeable",
            "observed_camera_type": "static|pan|push_in|cut|viewpoint_change|shot_reverse_shot|multi_camera_edit|split_screen|follow_tracking|mixed|uncertain",
            "observed_sequence": [
                {"time_range": "seconds or unknown", "view_or_motion": "brief camera/framing observation", "evidence": "visible evidence"}
            ],
        },
        "requested_operation": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether the requested camera operation actually occurs",
            "missing_or_wrong": ["missing, wrong, too static, wrong target, wrong direction, or empty list"],
        },
        "transition_quality": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether camera movement/cut is intentional, smooth, and timed plausibly",
            "issues": ["random jump, unstable drift, abrupt/confusing cut, no transition, or empty list"],
        },
        "framing_readability": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether the subject, target object, and main action remain readable after movement/cut/layout change",
            "issues": ["cropped, hidden, too small, blurred, wrong target, or empty list"],
        },
        "post_camera_consistency": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether subject/object/background identity and spatial layout survive camera changes",
            "issues": ["identity drift, object replacement, scene/layout break, spatial mismatch, or empty list"],
        },
        "spatial_action_visibility": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether spatial relation and any relevant action remain visible and coherent through the camera operation",
            "issues": ["lost action, poor eyeline, bad split-screen relation, missing follow target, or empty list"],
        },
        "reason": "concise visual-only evidence-based summary",
    }
    return (
        "You are auditing HAVABench VT4 camera-control following. Return JSON only.\n"
        "Use visual evidence from the full clip. Ignore audio completely.\n"
        "First describe the actual camera/framing sequence, then judge whether it follows the requested camera instruction.\n"
        "Do not reward a static shot unless the requested operation is actually visible. Mark missing or uncertain evidence explicitly.\n\n"
        f"Prompt family: {family}\n"
        f"Expected camera behavior: {FAMILY_FOCUS.get(family, 'requested camera operation in the prompt')}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: requested camera behavior is clearly visible and stable.\n"
        "- mostly_complete: requested behavior is clear with only minor weakness.\n"
        "- partial: some camera evidence exists but important requested parts are missing or weak.\n"
        "- failed: camera is static, wrong, confusing, or breaks framing/identity/space.\n"
        "- static: no meaningful requested camera operation occurs.\n"
        "- unjudgeable: video is too unstable or unclear to assess.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Keep evidence lists short: at most five sequence items or issues per field."
    )
