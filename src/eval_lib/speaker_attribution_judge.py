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
    "minor_issue": 1,
    "uncertain": 1,
    "failed": 0,
    "missing": 0,
    "wrong": 0,
    "absent": 0,
    "not_visible": 0,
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
        "slight": "minor_issue",
        "minor": "minor_issue",
        "partly": "partial",
        "ambiguous": "uncertain",
        "no": "missing",
        "none": "missing",
        "not_judgeable": "unjudgeable",
        "mismatch": "wrong",
        "voice_swap": "failed",
        "wrong_speaker": "failed",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_speaker_attribution_policy(
    *,
    required_speakers: list[dict[str, Any]],
    active_speaker_localization: str,
    voice_person_binding: str,
    turn_order_boundaries: str,
    silent_listener_control: str,
    offscreen_visible_policy: str,
    media_readable: bool = True,
) -> dict[str, Any]:
    speakers = [
        {
            "speaker_id": speaker.get("speaker_id"),
            "present": bool(speaker.get("present")),
            "has_required_turn": bool(speaker.get("has_required_turn")),
            "evidence": speaker.get("evidence"),
        }
        for speaker in required_speakers
    ]
    evidence = {
        "active_speaker_localization": normalize_status(active_speaker_localization),
        "voice_person_binding": normalize_status(voice_person_binding),
        "turn_order_boundaries": normalize_status(turn_order_boundaries),
        "silent_listener_control": normalize_status(silent_listener_control),
        "offscreen_visible_policy": normalize_status(offscreen_visible_policy),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "speakers": speakers,
            "evidence": evidence,
        }
    failed_speakers = [
        speaker
        for speaker in speakers
        if not speaker["present"] or not speaker["has_required_turn"]
    ]
    failed = {"failed", "missing", "wrong", "absent", "not_visible", "unjudgeable"}
    hard_gate = None
    if failed_speakers:
        hard_gate = "required_person_or_speaking_turn_missing"
    elif evidence["active_speaker_localization"] in failed:
        hard_gate = "active_speaker_localization_failed"
    elif evidence["voice_person_binding"] in failed:
        hard_gate = "voice_person_binding_failed"
    elif evidence["turn_order_boundaries"] in failed:
        hard_gate = "turn_order_or_boundary_failed"
    elif evidence["offscreen_visible_policy"] in failed:
        hard_gate = "visible_offscreen_policy_failed"
    if hard_gate:
        label = "C"
    elif any(status_score(value) == 1 for value in evidence.values()):
        label = "B"
    else:
        label = "A"
    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "failed_speaker_ids": [speaker["speaker_id"] for speaker in failed_speakers],
        "speakers": speakers,
        "evidence": evidence,
    }


def score_speaker_attribution_extraction(
    parsed: dict[str, Any] | None,
) -> dict[str, Any]:
    expected_keys = {
        "dialogue_trace",
        "active_speaker_localization",
        "voice_person_binding",
        "turn_order_boundaries",
        "silent_listener_control",
        "offscreen_visible_policy",
    }
    if not isinstance(parsed, dict) or not expected_keys.issubset(parsed):
        return {
            "status": "malformed_or_unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "active_speaker_score": None,
            "voice_binding_score": None,
            "turn_order_score": None,
            "silent_listener_score": None,
            "offscreen_policy_score": None,
        }

    fields = {
        "active_speaker": parsed.get("active_speaker_localization"),
        "voice_binding": parsed.get("voice_person_binding"),
        "turn_order": parsed.get("turn_order_boundaries"),
        "silent_listener": parsed.get("silent_listener_control"),
        "offscreen_policy": parsed.get("offscreen_visible_policy"),
    }
    normalized = {
        name: value if isinstance(value, dict) else {}
        for name, value in fields.items()
    }
    scores = {
        name: status_score(value.get("status"))
        for name, value in normalized.items()
    }
    total = sum(scores.values())
    max_score = 10
    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "active_speaker_score": scores["active_speaker"],
        "voice_binding_score": scores["voice_binding"],
        "turn_order_score": scores["turn_order"],
        "silent_listener_score": scores["silent_listener"],
        "offscreen_policy_score": scores["offscreen_policy"],
        "active_speaker_status": normalize_status(
            normalized["active_speaker"].get("status")
        ),
        "voice_binding_status": normalize_status(
            normalized["voice_binding"].get("status")
        ),
        "turn_order_status": normalize_status(
            normalized["turn_order"].get("status")
        ),
        "silent_listener_status": normalize_status(
            normalized["silent_listener"].get("status")
        ),
        "offscreen_policy_status": normalize_status(
            normalized["offscreen_policy"].get("status")
        ),
        "dialogue_trace": parsed.get("dialogue_trace", []),
        "active_speaker_issues": normalized["active_speaker"].get("issues", []),
        "voice_binding_issues": normalized["voice_binding"].get("issues", []),
        "turn_order_issues": normalized["turn_order"].get("issues", []),
        "silent_listener_issues": normalized["silent_listener"].get("issues", []),
        "offscreen_policy_issues": normalized["offscreen_policy"].get("issues", []),
        "reason": parsed.get("reason"),
    }


def build_speaker_attribution_extraction_prompt(sample: dict[str, Any]) -> str:
    schema = {
        "dialogue_trace": [
            {
                "turn_index": "1-based integer",
                "time_range": "seconds or unknown",
                "audible_content": "short observed content or unintelligible",
                "audible_voice_description": "voice characteristics that distinguish this turn",
                "expected_speaker": "role/location from the generation prompt",
                "observed_visible_mouth": "which visible person moves, none, or not judgeable",
                "offscreen_voice": "true|false|uncertain",
                "evidence": "brief audiovisual evidence",
            }
        ],
        "active_speaker_localization": {
            "status": "complete|mostly_complete|partial|failed|not_visible|uncertain|unjudgeable",
            "evidence": "whether each audible turn has the requested visible active speaker or expected offscreen source",
            "issues": ["missing active mouth, two mouths moving, wrong visible speaker, hidden face, or empty list"],
        },
        "voice_person_binding": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "evidence": "whether each distinct voice remains assigned to the requested person/source across turns",
            "issues": ["voice swap, same voice for distinct speakers, untraceable voice, wrong person, or empty list"],
        },
        "turn_order_boundaries": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "evidence": "observed order, pauses, interruption, overlap, and turn boundaries",
            "issues": ["missing turn, wrong order, false overlap, merged turns, timing mismatch, or empty list"],
        },
        "silent_listener_control": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "evidence": "whether visible non-speakers remain visually silent during other turns",
            "issues": ["silent listener appears to speak, active speaker stays still, multiple mouths move, or empty list"],
        },
        "offscreen_visible_policy": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "evidence": "whether visible versus offscreen behavior matches this sample's explicit prompt and questions",
            "issues": ["unexpected offscreen voice, expected offscreen source shown speaking, visible speaker missing, or empty list"],
        },
        "reason": "concise evidence-based summary",
    }
    questions = "\n".join(
        f"{key}: {sample.get(key)}"
        for key in ("Q1", "Q2", "Q3", "Q4")
        if sample.get(key)
    )
    return (
        "You are auditing HAVABench AV2 speaker attribution and turn-taking. Return JSON only.\n"
        "Inspect the attached video and audio across the entire clip. First produce a turn-by-turn dialogue trace; only then assign statuses.\n"
        "Do not infer success from the generation prompt. A spoken line in the prompt is an expected target, not evidence that it occurred.\n"
        "For every audible turn, identify the observed voice, the visible mouth activity, whether the source is offscreen, and the time range.\n"
        "Honor the sample-specific visible/offscreen requirement. An offscreen voice is correct only when this sample explicitly requests it.\n"
        "If no reliable audible dialogue exists, a required speaker is missing, or faces are not judgeable, mark downstream fields failed or unjudgeable instead of giving neutral credit.\n"
        "A voice-person binding claim requires evidence across turns; simultaneous mouth motion or two visually identical voices is not a clear match.\n\n"
        f"Prompt family: {sample.get('prompt_family')}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Current sample-specific questions:\n"
        f"{questions}\n\n"
        "Status definitions:\n"
        "- complete: every required turn is clearly supported by audiovisual evidence.\n"
        "- mostly_complete: clear overall success with only tiny uncertainty.\n"
        "- partial: related evidence exists, but one meaningful turn, binding, or boundary issue remains.\n"
        "- failed/missing/not_visible: required evidence is absent, wrong, or clearly contradicted.\n"
        "- uncertain/unjudgeable: the media is too unclear to assess; this is not successful attribution.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Keep the dialogue trace and issue lists short and evidence-based."
    )
