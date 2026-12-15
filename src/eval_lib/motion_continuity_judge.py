from __future__ import annotations

import json
from typing import Any


FAMILY_FOCUS = {
    "dance_phrase_continuity": "ordered footwork, turn, arm path, grounded body balance, and stable start/end stance",
    "instrument_motion_continuity": "hand/tool/instrument contact, repeated strokes or strums, object identity, and non-warping fingers/tools",
    "sports_action_chain": "preparation, contact/release, object trajectory, follow-through, and recovery without teleporting or fake physics",
}

STATUS_SCORES = {
    "complete": 2,
    "clear": 2,
    "good": 2,
    "mostly_complete": 2,
    "partial": 1,
    "weak": 1,
    "minor_issue": 1,
    "uncertain": 1,
    "failed": 0,
    "missing": 0,
    "wrong": 0,
    "absent": 0,
    "static": 0,
    "camera_only": 0,
    "loop": 0,
    "freeze": 0,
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
        "minor": "minor_issue",
        "slight": "minor_issue",
        "ambiguous": "uncertain",
        "no": "missing",
        "none": "missing",
        "not_visible": "missing",
        "not_judgeable": "unjudgeable",
        "mismatch": "wrong",
        "still": "static",
        "near_static": "static",
        "only_camera_motion": "camera_only",
        "repeated": "loop",
        "repetition": "loop",
        "frozen": "freeze",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_motion_continuity_policy(
    *,
    core_action_completion: str,
    phase_order: str,
    transition_continuity: str,
    object_contact_state: str,
    physical_plausibility: str,
    media_readable: bool = True,
) -> dict[str, Any]:
    evidence = {
        "core_action_completion": normalize_status(core_action_completion),
        "phase_order": normalize_status(phase_order),
        "transition_continuity": normalize_status(transition_continuity),
        "object_contact_state": normalize_status(object_contact_state),
        "physical_plausibility": normalize_status(physical_plausibility),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "evidence": evidence,
        }
    failed = {"failed", "missing", "wrong", "absent", "frozen", "teleport", "looping"}
    core_axes = ("core_action_completion", "phase_order", "object_contact_state")
    failed_core = [key for key in core_axes if evidence[key] in failed]
    failed_motion = [
        key
        for key in ("transition_continuity", "physical_plausibility")
        if evidence[key] in failed
    ]
    if failed_core or failed_motion:
        label = "C"
        hard_gate = (
            "core_action_or_phase_missing"
            if failed_core
            else "motion_physically_broken"
        )
    elif any(status_score(value) == 1 for value in evidence.values()):
        label = "B"
        hard_gate = None
    else:
        label = "A"
        hard_gate = None
    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "failed_axes": failed_core + failed_motion,
        "evidence": evidence,
    }


def score_motion_continuity_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    expected_keys = {
        "motion_trace",
        "checkpoint_completion",
        "motion_activation",
        "temporal_continuity",
        "physical_plausibility",
        "contact_spatial_stability",
    }
    if not isinstance(parsed, dict) or not expected_keys.issubset(parsed):
        return {
            "status": "malformed_or_unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "checkpoint_score": None,
            "activation_score": None,
            "temporal_score": None,
            "physical_score": None,
            "contact_spatial_score": None,
        }

    trace = parsed.get("motion_trace") if isinstance(parsed.get("motion_trace"), dict) else {}
    checkpoints = parsed.get("checkpoint_completion") if isinstance(parsed.get("checkpoint_completion"), dict) else {}
    activation = parsed.get("motion_activation") if isinstance(parsed.get("motion_activation"), dict) else {}
    temporal = parsed.get("temporal_continuity") if isinstance(parsed.get("temporal_continuity"), dict) else {}
    physical = parsed.get("physical_plausibility") if isinstance(parsed.get("physical_plausibility"), dict) else {}
    contact = parsed.get("contact_spatial_stability") if isinstance(parsed.get("contact_spatial_stability"), dict) else {}

    checkpoint_score = status_score(checkpoints.get("status"))
    activation_score = status_score(activation.get("status"))
    temporal_score = status_score(temporal.get("status"))
    physical_score = status_score(physical.get("status"))
    contact_score = status_score(contact.get("status"))
    total = checkpoint_score + activation_score + temporal_score + physical_score + contact_score
    max_score = 10
    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "checkpoint_score": checkpoint_score,
        "activation_score": activation_score,
        "temporal_score": temporal_score,
        "physical_score": physical_score,
        "contact_spatial_score": contact_score,
        "checkpoint_status": normalize_status(checkpoints.get("status")),
        "activation_status": normalize_status(activation.get("status")),
        "temporal_status": normalize_status(temporal.get("status")),
        "physical_status": normalize_status(physical.get("status")),
        "contact_spatial_status": normalize_status(contact.get("status")),
        "observed_motion_events": trace.get("observed_motion_events", []),
        "camera_motion_only": trace.get("camera_motion_only"),
        "mostly_static": trace.get("mostly_static"),
        "completed_checkpoints": checkpoints.get("completed_checkpoints", []),
        "missing_or_wrong_checkpoints": checkpoints.get("missing_or_wrong", []),
        "activation_issues": activation.get("issues", []),
        "temporal_issues": temporal.get("issues", []),
        "physical_issues": physical.get("issues", []),
        "contact_spatial_issues": contact.get("issues", []),
        "reason": parsed.get("reason"),
    }


def build_motion_continuity_extraction_prompt(sample: dict[str, Any], *, has_reference_image: bool) -> str:
    family = str(sample.get("prompt_family") or "")
    schema = {
        "motion_trace": {
            "camera_motion_only": False,
            "mostly_static": False,
            "observed_motion_events": [
                {"time_range": "seconds or unknown", "event": "actual visible subject/object motion", "evidence": "visual evidence"}
            ],
        },
        "checkpoint_completion": {
            "status": "complete|mostly_complete|partial|weak|failed|missing|wrong|uncertain|unjudgeable",
            "completed_checkpoints": ["requested checkpoints that are visibly completed"],
            "missing_or_wrong": ["missing major checkpoint, wrong order, generic pose, wrong object, or empty list"],
            "evidence": "brief visual evidence",
        },
        "motion_activation": {
            "status": "complete|mostly_complete|partial|weak|failed|static|camera_only|uncertain|unjudgeable",
            "evidence": "whether the clip contains real sustained subject/object motion rather than still frames or camera-only motion",
            "issues": ["mostly static, only zoom/pan/parallax, tiny incidental motion, freeze, loop, or empty list"],
        },
        "temporal_continuity": {
            "status": "complete|mostly_complete|partial|failed|freeze|loop|uncertain|unjudgeable",
            "evidence": "whether the action proceeds continuously over time without repeated phases or abrupt jumps",
            "issues": ["freeze, loop, stitched jump, abrupt reset, repeated phase, or empty list"],
        },
        "physical_plausibility": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "evidence": "body/object mechanics, trajectory, speed, anatomy, and object identity during the motion",
            "issues": ["teleport, impossible trajectory, warping, body/object morphing, identity collapse, severe stutter, or empty list"],
        },
        "contact_spatial_stability": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "evidence": "hands/feet/tools/balls/instruments/floor contact and stable scene anchors while the motion occurs",
            "issues": ["sliding, penetration, detached object, broken tool/ball contact, prop disappearance, layout drift, background collapse, or empty list"],
        },
        "reason": "concise evidence-based summary",
    }
    reference_line = (
        "A reference image is provided before the video; preserve/reference it when judging TI2V starts, but still score only the generated video's motion continuity."
        if has_reference_image
        else "No reference image is provided; judge the generated video against the text prompt only."
    )
    return (
        "You are auditing HAVABench V3 Motion Continuity. Return JSON only.\n"
        "Use muted-video visual evidence from the full clip. Ignore audio, speech, music, and room tone.\n"
        f"{reference_line}\n"
        "First extract actual visible motion events. Then judge whether the requested action chain is actually completed and temporally continuous.\n"
        "Do not infer success from the prompt. Do not reward static images, pure camera zoom/pan, parallax, flicker, or caption overlays as real motion.\n"
        "Use failed/static/camera_only/loop/freeze when a major failure is visible; do not hide a missing action behind 'partial'.\n\n"
        f"Prompt family: {family}\n"
        f"Expected focus: {FAMILY_FOCUS.get(family, 'ordered action checkpoints, real motion activation, temporal continuity, physical plausibility, and contact/spatial stability')}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: the subrequirement is clearly satisfied by visible evidence.\n"
        "- mostly_complete: clear success with only minor weakness.\n"
        "- partial/weak: related motion exists but a meaningful part is incomplete or ambiguous.\n"
        "- failed/missing/wrong/static/camera_only/freeze/loop: major requested motion or continuity requirement is absent or broken.\n"
        "- uncertain/unjudgeable: video is too unclear to assess.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Keep lists short: at most five motion events or issues per field."
    )
