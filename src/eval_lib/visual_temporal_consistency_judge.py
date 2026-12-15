from __future__ import annotations

import json
from typing import Any


FAMILY_FOCUS = {
    "person_scene_object_consistency": "same person, scene anchors, and key object remain stable while the person moves or is briefly occluded",
    "expression_appearance_consistency": "same face, age impression, hair, outfit, and setup remain stable during expression changes",
    "viewpoint_reappearance_consistency": "same person and anchors remain stable after a viewpoint or body-angle change and return",
    "occlusion_reappearance_consistency": "same subject, outfit, props, and scene reappear correctly after partial occlusion or exit/re-entry",
    "clothing_prop_anchor_consistency": "clothing details, carried props, and background anchors persist without morphing, duplication, or disappearance",
    "long_range_visual_consistency": "subject, object, and scene anchors remain stable from the beginning through the end of the full clip",
}


STATUS_SCORES = {
    "complete": 2,
    "clear": 2,
    "good": 2,
    "mostly_complete": 2,
    "stable": 2,
    "minor_drift": 1,
    "partial": 1,
    "weak": 1,
    "uncertain": 1,
    "failed": 0,
    "missing": 0,
    "wrong": 0,
    "absent": 0,
    "unstable": 0,
    "morphing": 0,
    "duplicated": 0,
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
        "slight_drift": "minor_drift",
        "small_drift": "minor_drift",
        "ambiguous": "uncertain",
        "no": "missing",
        "none": "missing",
        "not_visible": "unjudgeable",
        "not_judgeable": "unjudgeable",
        "identity_changed": "failed",
        "reset": "failed",
        "disappears": "missing",
        "disappeared": "missing",
        "duplicates": "duplicated",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_visual_temporal_policy(
    *,
    subject_identity: str,
    clothing_body: str,
    scene_anchors: str,
    prop_objects: str,
    long_range_reappearance: str,
    media_readable: bool = True,
) -> dict[str, Any]:
    evidence = {
        "subject_identity": normalize_status(subject_identity),
        "clothing_body": normalize_status(clothing_body),
        "scene_anchors": normalize_status(scene_anchors),
        "prop_objects": normalize_status(prop_objects),
        "long_range_reappearance": normalize_status(long_range_reappearance),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "evidence": evidence,
        }
    failed = {
        "failed",
        "missing",
        "wrong",
        "absent",
        "unstable",
        "morphing",
        "duplicated",
    }
    failed_axes = [key for key, value in evidence.items() if value in failed]
    if failed_axes:
        label = "C"
        hard_gate = "core_temporal_consistency_failure"
    elif any(status_score(value) == 1 for value in evidence.values()):
        label = "B"
        hard_gate = None
    elif any(status_score(value) == 0 for value in evidence.values()):
        label = "B"
        hard_gate = "insufficient_visibility_requires_conservative_grade"
    else:
        label = "A"
        hard_gate = None
    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "failed_axes": failed_axes,
        "evidence": evidence,
    }


def score_visual_temporal_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    expected_keys = {
        "temporal_trace",
        "subject_identity_consistency",
        "clothing_body_consistency",
        "scene_anchor_consistency",
        "prop_object_persistence",
        "reappearance_long_range_consistency",
    }
    if not isinstance(parsed, dict) or not expected_keys.issubset(parsed):
        return {
            "status": "malformed_or_unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "subject_identity_score": None,
            "clothing_body_score": None,
            "scene_anchor_score": None,
            "prop_object_score": None,
            "reappearance_long_range_score": None,
        }

    trace = parsed.get("temporal_trace") if isinstance(parsed.get("temporal_trace"), dict) else {}
    subject = parsed.get("subject_identity_consistency") if isinstance(parsed.get("subject_identity_consistency"), dict) else {}
    clothing = parsed.get("clothing_body_consistency") if isinstance(parsed.get("clothing_body_consistency"), dict) else {}
    scene = parsed.get("scene_anchor_consistency") if isinstance(parsed.get("scene_anchor_consistency"), dict) else {}
    prop = parsed.get("prop_object_persistence") if isinstance(parsed.get("prop_object_persistence"), dict) else {}
    reappear = (
        parsed.get("reappearance_long_range_consistency")
        if isinstance(parsed.get("reappearance_long_range_consistency"), dict)
        else {}
    )

    subject_score = status_score(subject.get("status"))
    clothing_score = status_score(clothing.get("status"))
    scene_score = status_score(scene.get("status"))
    prop_score = status_score(prop.get("status"))
    reappear_score = status_score(reappear.get("status"))
    total = subject_score + clothing_score + scene_score + prop_score + reappear_score
    max_score = 10

    face_visibility = normalize_face_visibility(trace.get("face_visibility"))
    expert_gate = build_expert_gate(
        face_visibility=face_visibility,
        subject_status=normalize_status(subject.get("status")),
        reappearance_status=normalize_status(reappear.get("status")),
    )
    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "subject_identity_score": subject_score,
        "clothing_body_score": clothing_score,
        "scene_anchor_score": scene_score,
        "prop_object_score": prop_score,
        "reappearance_long_range_score": reappear_score,
        "subject_identity_status": normalize_status(subject.get("status")),
        "clothing_body_status": normalize_status(clothing.get("status")),
        "scene_anchor_status": normalize_status(scene.get("status")),
        "prop_object_status": normalize_status(prop.get("status")),
        "reappearance_long_range_status": normalize_status(reappear.get("status")),
        "face_visibility": face_visibility,
        "expert_auxiliary_gate": expert_gate,
        "start_state": trace.get("start_state"),
        "middle_state": trace.get("middle_state"),
        "end_state": trace.get("end_state"),
        "occlusion_or_view_changes": trace.get("occlusion_or_view_changes", []),
        "subject_evidence": subject.get("evidence"),
        "subject_issues": subject.get("issues", []),
        "clothing_body_evidence": clothing.get("evidence"),
        "clothing_body_issues": clothing.get("issues", []),
        "scene_anchor_evidence": scene.get("evidence"),
        "scene_anchor_issues": scene.get("issues", []),
        "prop_object_evidence": prop.get("evidence"),
        "prop_object_issues": prop.get("issues", []),
        "reappearance_evidence": reappear.get("evidence"),
        "reappearance_issues": reappear.get("issues", []),
        "reason": parsed.get("reason"),
    }


def normalize_face_visibility(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    text = "_".join(text.split())
    aliases = {
        "clear_face": "clear",
        "mostly_clear": "clear",
        "partially_visible": "partial",
        "partly_visible": "partial",
        "occluded": "mostly_hidden",
        "hidden": "mostly_hidden",
        "not_visible": "not_visible",
        "none": "not_visible",
    }
    return aliases.get(text, text or "uncertain")


def build_expert_gate(*, face_visibility: str, subject_status: str, reappearance_status: str) -> str:
    visible_failure_statuses = {"failed", "wrong", "unstable", "morphing", "duplicated", "missing", "absent"}
    if subject_status in visible_failure_statuses or reappearance_status in visible_failure_statuses:
        return "gemini_visible_identity_or_anchor_failure"
    if face_visibility in {"partial", "mostly_hidden", "not_visible", "uncertain"}:
        return "insightface_requires_visual_confirmation"
    return "insightface_auxiliary_usable"


def build_visual_temporal_extraction_prompt(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "")
    schema = {
        "temporal_trace": {
            "start_state": "visible subject, outfit, props, and scene anchors near the start",
            "middle_state": "visible subject, outfit, props, and scene anchors in the middle",
            "end_state": "visible subject, outfit, props, and scene anchors near the end",
            "occlusion_or_view_changes": [
                {"time_range": "seconds or unknown", "event": "occlusion, viewpoint/body-angle change, exit/re-entry, or long-range transition"}
            ],
            "face_visibility": "clear|partial|mostly_hidden|not_visible|uncertain",
        },
        "subject_identity_consistency": {
            "status": "complete|mostly_complete|minor_drift|partial|failed|uncertain|unjudgeable",
            "evidence": "whether the same face/body/age impression/person persists across start, middle, and end",
            "issues": ["identity, face, body, age impression, or person-count drift; empty if none"],
        },
        "clothing_body_consistency": {
            "status": "complete|mostly_complete|minor_drift|partial|failed|uncertain|unjudgeable",
            "evidence": "whether outfit, hair, body shape, and visible accessories remain stable",
            "issues": ["clothing, hair, body, or accessory drift; empty if none"],
        },
        "scene_anchor_consistency": {
            "status": "complete|mostly_complete|minor_drift|partial|failed|uncertain|unjudgeable",
            "evidence": "whether background layout, lighting, and named scene anchors remain stable",
            "issues": ["background reset, lighting jump, anchor movement/morphing/disappearance; empty if none"],
        },
        "prop_object_persistence": {
            "status": "complete|mostly_complete|minor_drift|partial|failed|uncertain|unjudgeable",
            "evidence": "whether key props and objects persist without disappearing, duplicating, or morphing",
            "issues": ["prop disappearance, duplication, morphing, wrong object, or empty if none"],
        },
        "reappearance_long_range_consistency": {
            "status": "complete|mostly_complete|minor_drift|partial|failed|uncertain|unjudgeable",
            "evidence": "whether the subject, outfit, props, and scene remain consistent after motion, occlusion, viewpoint changes, or time passing",
            "issues": ["changed identity/anchor after reappearance, late-clip reset, long-range drift, or empty if none"],
        },
        "reason": "concise visual-only evidence-based summary",
    }
    return (
        "You are auditing HAVABench V1 visual temporal consistency. Return JSON only.\n"
        "Use muted-video visual evidence from the full clip: start, middle, and end. Ignore all audio, speech, music, and room tone.\n"
        "Do not infer success from the prompt. Mark a detail stable only if it is actually visible across time.\n"
        "Do not penalize natural viewpoint, pose, lighting, or occlusion changes that the prompt asks for. A side/profile view or temporary occlusion is not identity drift by itself; only mark failure when the visible person, outfit, prop, or scene anchor actually changes, disappears, duplicates, morphs, or resets.\n"
        "The goal is not general aesthetics. The goal is whether the same subject, clothing/body, scene anchors, key props, and reappearance/long-range continuity are preserved.\n\n"
        f"Prompt family: {family}\n"
        f"Expected focus: {FAMILY_FOCUS.get(family, 'visual consistency of subject, props, scene anchors, and reappearance over time')}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: stable and clearly correct across the full clip.\n"
        "- mostly_complete: stable with only negligible ambiguity.\n"
        "- minor_drift: a small visible drift that does not break the main identity/anchor.\n"
        "- partial: some consistency is visible but important requested anchors are unclear or intermittent.\n"
        "- failed: clear identity/anchor reset, disappearance, duplication, morphing, or wrong reappearance.\n"
        "- uncertain: visual evidence is too unclear to decide.\n"
        "- unjudgeable: the relevant subject/anchor is not visible enough for this category.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Keep evidence lists short: at most five events or issues per field."
    )
