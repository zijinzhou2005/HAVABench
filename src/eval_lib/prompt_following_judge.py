from __future__ import annotations

import json
from typing import Any


FAMILY_FOCUS = {
    "scene_semantics": "requested role/person, specific scene, outfit, key object, and background anchors",
    "action_semantics": "requested visible action chain and interaction with the named object/anchor",
    "temporal_order_semantics": "requested first/second/third event order without reversal or omission",
    "style_emotion_semantics": "requested mood, facial expression, body language, and matching setup",
    "key_element_semantics": "named key prop, outfit, and background anchor remain visible and prompt-consistent",
    "layout_semantics": "foreground subject plus secondary inset/side area or other requested layout relation",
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


def score_prompt_following_policy(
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
    failed = {"failed", "missing", "wrong", "absent", "generic", "contradicted"}
    failed_core = [
        check for check in normalized if check["essential"] and check["status"] in failed
    ]
    if not normalized:
        label, hard_gate = "C", "missing_prompt_checklist"
    elif failed_core:
        label, hard_gate = "C", "essential_prompt_requirement_failed"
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


def score_prompt_following_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    expected_keys = {
        "prompt_trace",
        "scene_subject_grounding",
        "key_element_following",
        "action_or_order_following",
        "layout_or_style_following",
        "generic_substitution_absence",
    }
    if not isinstance(parsed, dict) or not expected_keys.issubset(parsed):
        return {
            "status": "malformed_or_unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "trace_score": None,
            "scene_subject_score": None,
            "key_element_score": None,
            "action_order_score": None,
            "layout_style_score": None,
            "non_generic_score": None,
        }

    trace = parsed.get("prompt_trace") if isinstance(parsed.get("prompt_trace"), dict) else {}
    scene = parsed.get("scene_subject_grounding") if isinstance(parsed.get("scene_subject_grounding"), dict) else {}
    key = parsed.get("key_element_following") if isinstance(parsed.get("key_element_following"), dict) else {}
    action = parsed.get("action_or_order_following") if isinstance(parsed.get("action_or_order_following"), dict) else {}
    layout = parsed.get("layout_or_style_following") if isinstance(parsed.get("layout_or_style_following"), dict) else {}
    generic = parsed.get("generic_substitution_absence") if isinstance(parsed.get("generic_substitution_absence"), dict) else {}

    trace_score = status_score(trace.get("status"))
    scene_score = status_score(scene.get("status"))
    key_score = status_score(key.get("status"))
    action_score = status_score(action.get("status"))
    layout_score = status_score(layout.get("status"))
    generic_score = status_score(generic.get("status"))
    total = trace_score + scene_score + key_score + action_score + layout_score + generic_score
    max_score = 12
    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "trace_score": trace_score,
        "scene_subject_score": scene_score,
        "key_element_score": key_score,
        "action_order_score": action_score,
        "layout_style_score": layout_score,
        "non_generic_score": generic_score,
        "trace_status": normalize_status(trace.get("status")),
        "scene_subject_status": normalize_status(scene.get("status")),
        "key_element_status": normalize_status(key.get("status")),
        "action_order_status": normalize_status(action.get("status")),
        "layout_style_status": normalize_status(layout.get("status")),
        "non_generic_status": normalize_status(generic.get("status")),
        "observed_scene": trace.get("observed_scene"),
        "observed_subject": trace.get("observed_subject"),
        "observed_key_elements": trace.get("observed_key_elements", []),
        "observed_action_order": trace.get("observed_action_order", []),
        "scene_subject_issues": scene.get("missing_or_wrong", []),
        "key_element_issues": key.get("missing_or_wrong", []),
        "action_order_issues": action.get("missing_or_wrong", []),
        "layout_style_issues": layout.get("missing_or_wrong", []),
        "generic_issues": generic.get("generic_or_substitution_issues", []),
    }


def build_prompt_following_extraction_prompt(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "")
    schema = {
        "prompt_trace": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "observed_scene": "actual visible setting/background",
            "observed_subject": "actual visible person/role/outfit",
            "observed_key_elements": ["props, anchors, outfit details, text-free layout cues actually visible"],
            "observed_action_order": [
                {"time_range": "seconds or unknown", "event": "visible action/layout/style event", "evidence": "visible evidence"}
            ],
        },
        "scene_subject_grounding": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether requested role/person, outfit, shot setup, and scene are visible",
            "missing_or_wrong": ["missing/wrong role, outfit, scene, shot setup, or empty list"],
        },
        "key_element_following": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether named props, anchors, clothing attributes, and requested objects are visible and stable",
            "missing_or_wrong": ["missing/wrong prop, anchor, clothing detail, object, or empty list"],
        },
        "action_or_order_following": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether requested actions, interaction, or event order are visibly completed",
            "missing_or_wrong": ["missing action, wrong object, wrong order, no movement, or empty list"],
        },
        "layout_or_style_following": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether requested layout, inset/side area, mood, expression, body language, or style constraint is visible",
            "missing_or_wrong": ["missing layout relation, wrong mood/style, contradictory expression/body language, or empty list"],
        },
        "generic_substitution_absence": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether the clip is prompt-specific rather than a generic stock/talking-head or simplified replacement",
            "generic_or_substitution_issues": ["generic background, generic person, simplified scene, missing distinctive constraints, or empty list"],
        },
        "reason": "concise visual-only evidence-based summary",
    }
    return (
        "You are auditing HAVABench VT3 prompt-following. Return JSON only.\n"
        "Use visual evidence from the full clip. Ignore audio completely except when a prompt explicitly requires a visible speaking moment; do not judge speech content.\n"
        "First extract what is actually visible, then judge whether it follows the prompt. Do not infer success from the text prompt.\n"
        "The goal is not general image quality; the goal is whether scene, role, outfit, props, action/order, layout/style, and non-generic constraints are actually realized.\n\n"
        f"Prompt family: {family}\n"
        f"Expected focus: {FAMILY_FOCUS.get(family, 'prompt-specific visual constraints')}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: requested visual constraint is clearly visible and correct.\n"
        "- mostly_complete: requested constraint is clear with only minor weakness.\n"
        "- partial: some evidence exists but important requested parts are missing, vague, or unstable.\n"
        "- failed: requested constraint is missing, wrong, reversed, generic, or replaced by an easier event.\n"
        "- uncertain: video evidence is too unclear to decide.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Keep evidence lists short: at most five sequence items or issues per field."
    )
