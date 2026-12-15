from __future__ import annotations

import json
from typing import Any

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
    "generic": 0,
    "generic_talking_head": 0,
    "absent": 0,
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
        "mismatch": "wrong",
        "stock": "generic",
        "talking_head": "generic_talking_head",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_subject_scene_grounding_policy(
    checks: list[dict[str, Any]],
    *,
    media_readable: bool = True,
) -> dict[str, Any]:
    normalized = [
        {
            "id": check.get("id"),
            "essential": bool(check.get("essential", True)),
            "status": normalize_status(check.get("status")),
            "evidence": check.get("evidence"),
        }
        for check in checks
    ]
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "checks": normalized,
        }
    failed = {"failed", "missing", "wrong", "absent", "generic"}
    failed_core = [
        check for check in normalized if check["essential"] and check["status"] in failed
    ]
    if not normalized:
        label, hard_gate = "C", "missing_grounding_checklist"
    elif failed_core:
        label, hard_gate = "C", "essential_subject_or_scene_anchor_failed"
    elif any(status_score(check["status"]) == 1 for check in normalized):
        label, hard_gate = "B", None
    else:
        label, hard_gate = "A", None
    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "failed_core_ids": [check["id"] for check in failed_core],
        "checks": normalized,
    }


def score_subject_scene_grounding_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        return {
            "status": "unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "subject_role_score": None,
            "outfit_prop_score": None,
            "scene_anchor_score": None,
            "pose_framing_score": None,
            "coherence_score": None,
            "specificity_score": None,
        }

    subject = parsed.get("subject_role_identity") if isinstance(parsed.get("subject_role_identity"), dict) else {}
    outfit = parsed.get("outfit_and_key_prop") if isinstance(parsed.get("outfit_and_key_prop"), dict) else {}
    scene = parsed.get("scene_background_anchors") if isinstance(parsed.get("scene_background_anchors"), dict) else {}
    pose = parsed.get("pose_framing_behavior") if isinstance(parsed.get("pose_framing_behavior"), dict) else {}
    coherence = parsed.get("subject_scene_coherence") if isinstance(parsed.get("subject_scene_coherence"), dict) else {}
    specificity = parsed.get("specificity_non_generic") if isinstance(parsed.get("specificity_non_generic"), dict) else {}

    subject_score = status_score(subject.get("status"))
    outfit_score = status_score(outfit.get("status"))
    scene_score = status_score(scene.get("status"))
    pose_score = status_score(pose.get("status"))
    coherence_score = status_score(coherence.get("status"))
    specificity_score = status_score(specificity.get("status"))
    total = subject_score + outfit_score + scene_score + pose_score + coherence_score + specificity_score
    max_score = 12

    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "subject_role_score": subject_score,
        "outfit_prop_score": outfit_score,
        "scene_anchor_score": scene_score,
        "pose_framing_score": pose_score,
        "coherence_score": coherence_score,
        "specificity_score": specificity_score,
        "subject_status": normalize_status(subject.get("status")),
        "outfit_prop_status": normalize_status(outfit.get("status")),
        "scene_anchor_status": normalize_status(scene.get("status")),
        "pose_framing_status": normalize_status(pose.get("status")),
        "coherence_status": normalize_status(coherence.get("status")),
        "specificity_status": normalize_status(specificity.get("status")),
        "observed_subject": subject.get("observed_subject"),
        "observed_scene": scene.get("observed_scene"),
        "generic_talking_head": specificity.get("generic_talking_head"),
        "missing_subject": subject.get("missing_or_wrong", []),
        "missing_outfit_prop": outfit.get("missing_or_wrong", []),
        "missing_scene": scene.get("missing_or_wrong", []),
        "missing_pose_framing": pose.get("missing_or_wrong", []),
        "coherence_issues": coherence.get("issues", []),
        "generic_issues": specificity.get("generic_or_substitution_issues", []),
    }


def build_subject_scene_grounding_extraction_prompt(sample: dict[str, Any]) -> str:
    schema = {
        "subject_role_identity": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "observed_subject": "visual description of actual person/role/identity",
            "present_evidence": ["visible role, identity, age/style, or persona cues"],
            "missing_or_wrong": ["missing or wrong role/persona cues"],
        },
        "outfit_and_key_prop": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "present_evidence": ["requested outfit, key prop, carried object, or task object actually visible"],
            "missing_or_wrong": ["missing/wrong outfit, prop, or object cues"],
        },
        "scene_background_anchors": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "observed_scene": "visual description of actual setting/background",
            "present_evidence": ["specific background anchors actually visible"],
            "missing_or_wrong": ["missing/wrong/vague scene anchors"],
        },
        "pose_framing_behavior": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "present_evidence": ["requested shot scale, posture, presenter/athlete/host behavior, or action cues visible"],
            "missing_or_wrong": ["missing/wrong posture, framing, behavior, or format cues"],
        },
        "subject_scene_coherence": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether subject, outfit, prop, posture, and scene support one requested setup",
            "issues": ["visual contradictions, implausible bindings, or empty list"],
        },
        "specificity_non_generic": {
            "status": "complete|mostly_complete|partial|failed|uncertain|generic_talking_head",
            "generic_talking_head": False,
            "evidence": "whether prompt-specific details are visible instead of a stock person/background",
            "generic_or_substitution_issues": ["generic substitution, missing specifics, or empty list"],
        },
        "reason": "concise visual-only evidence-based summary",
    }
    return (
        "You are auditing HAVABench VT1 subject-scene grounding. Return JSON only.\n"
        "You are given the full generated video. Use visual evidence only. Ignore all audio, speech, music, and room tone even if present.\n"
        "Do not infer success from the prompt; mark details missing unless they are actually visible.\n"
        "The goal is not general image quality. The goal is whether the requested subject/role, outfit, key prop, scene anchors, and format/posture cues are grounded in the video.\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: all important requested visual cues in this subcategory are verifiable.\n"
        "- mostly_complete: the requested grounding is clear with only minor weak details.\n"
        "- partial: some relevant cues appear but important cues are missing, generic, or unclear.\n"
        "- failed: this subcategory is mostly missing, wrong, vague, or contradictory.\n"
        "- generic_talking_head: the output is mainly a stock person/talking-head scene without enough prompt-specific grounding.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}"
    )
