from __future__ import annotations

import json
from typing import Any

from eval_lib.visible_text_judge import extract_required_text, score_visible_text_extraction


FAMILY_FOCUS = {
    "dense_identity_scene_action": "Check persistent human identity, outfit, scene anchors, key prop, and requested visible action.",
    "dense_camera_audio_script": "Check camera movement, exact/near spoken line, speech/audio presence, visible text, and scene coherence.",
    "dense_subtitle_layout_style": "Check clean label/lower-third or board text, no extra text clutter, style/lighting, and short explanation.",
    "dense_multistep_tutorial": "Check the requested three-step tutorial/action sequence using the named prop/object.",
    "dense_multispeaker_event": "Check two visible speakers, speaker-order/turn-taking, active-speaker focus, and text cue alignment.",
    "dense_environment_sound_motion": "Check object/person motion synchronized with environmental sound and stable background anchors.",
    "dense_timeline_script": "Check the explicit 0-2/2-4/4-6/6-8 second timeline, camera/action/text/speech order, and stable ending.",
    "dense_offscreen_reaction": "Check offscreen sound cue, source kept offscreen, subject reaction direction, resumed speech, and stable anchors.",
}

STATUS_SCORES = {
    "complete": 2,
    "good": 2,
    "clear": 2,
    "exact": 2,
    "mostly_complete": 1,
    "partial": 1,
    "weak": 1,
    "uncertain": 1,
    "failed": 0,
    "missing": 0,
    "wrong": 0,
    "absent": 0,
    "unreadable": 0,
    "inaudible": 0,
    "not_applicable": 1,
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
        "partly": "partial",
        "ambiguous": "uncertain",
        "no": "missing",
        "none": "missing",
        "not_visible": "missing",
        "not_audible": "inaudible",
        "mismatch": "wrong",
        "garbled": "wrong",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_dense_atomic_compliance(
    checks: list[dict[str, Any]],
    *,
    media_readable: bool = True,
) -> dict[str, Any]:
    """Score AVT4 from atomic requirements with essential-item hard gates."""

    normalized_checks: list[dict[str, Any]] = []
    for check in checks:
        status = normalize_status(check.get("status"))
        normalized_checks.append(
            {
                "id": check.get("id"),
                "requirement": check.get("requirement"),
                "essential": bool(check.get("essential", True)),
                "status": status,
                "evidence": check.get("evidence"),
            }
        )

    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "checks": normalized_checks,
        }
    if not normalized_checks:
        return {
            "status": "ok",
            "label": "C",
            "score": LABEL_SCORES["C"],
            "hard_gate": "missing_atomic_checklist",
            "checks": normalized_checks,
            "coverage": 0.0,
        }

    failed_values = {
        "failed",
        "missing",
        "wrong",
        "absent",
        "unreadable",
        "inaudible",
    }
    failed_essential = [
        check
        for check in normalized_checks
        if check["essential"] and check["status"] in failed_values
    ]
    earned = sum(status_score(check["status"]) for check in normalized_checks)
    coverage = earned / (2 * len(normalized_checks))
    hard_gate = "essential_atomic_requirement_failed" if failed_essential else None

    if hard_gate or coverage < 0.65:
        label = "C"
    elif coverage >= 0.95 and all(
        status_score(check["status"]) == 2 for check in normalized_checks
    ):
        label = "A"
    else:
        label = "B"

    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "checks": normalized_checks,
        "failed_essential_ids": [check["id"] for check in failed_essential],
        "coverage": round(coverage, 4),
    }


def score_required_text(parsed: dict[str, Any] | None, required_text: str | None) -> dict[str, Any]:
    if not required_text:
        return {"score": None, "status": "missing_required_text", "candidate": None}
    text_obj: dict[str, Any] = {}
    if isinstance(parsed, dict):
        raw = parsed.get("visible_text") or parsed.get("required_text")
        if isinstance(raw, dict):
            text_obj = dict(raw)
        else:
            text_obj = {
                "status": parsed.get("visible_text_status"),
                "best_visible_text": parsed.get("best_visible_text"),
                "exact_required_text_visible": parsed.get("exact_required_text_visible"),
            }
    score = score_visible_text_extraction(text_obj, required_text)
    return {"score": score.score, "status": score.status, "candidate": score.exact_candidate}


def score_dense_prompt_extraction(parsed: dict[str, Any] | None, sample: dict[str, Any]) -> dict[str, Any]:
    required_text = extract_required_text(str(sample.get("prompt") or ""))
    if not isinstance(parsed, dict):
        return {
            "status": "unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "core_visual_score": None,
            "text_score": None,
            "speech_audio_score": None,
            "temporal_action_score": None,
            "coherence_score": None,
        }

    core = parsed.get("core_visual") if isinstance(parsed.get("core_visual"), dict) else {}
    speech = parsed.get("speech_audio") if isinstance(parsed.get("speech_audio"), dict) else {}
    temporal = parsed.get("temporal_action") if isinstance(parsed.get("temporal_action"), dict) else {}
    coherence = parsed.get("cross_modal_coherence") if isinstance(parsed.get("cross_modal_coherence"), dict) else {}

    core_score = status_score(core.get("status"))
    text_info = score_required_text(parsed, required_text)
    text_score = text_info["score"] if text_info["score"] is not None else 0
    speech_score = status_score(speech.get("status"))
    temporal_score = status_score(temporal.get("status"))
    coherence_score = status_score(coherence.get("status"))

    total = core_score + text_score + speech_score + temporal_score + coherence_score
    max_score = 10
    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "core_visual_score": core_score,
        "text_score": text_score,
        "speech_audio_score": speech_score,
        "temporal_action_score": temporal_score,
        "coherence_score": coherence_score,
        "text_status": text_info["status"],
        "text_candidate": text_info["candidate"],
        "core_status": normalize_status(core.get("status")),
        "speech_audio_status": normalize_status(speech.get("status")),
        "temporal_action_status": normalize_status(temporal.get("status")),
        "coherence_status": normalize_status(coherence.get("status")),
        "missing_core": core.get("missing_or_wrong", []),
        "missing_speech_audio": speech.get("missing_or_wrong", []),
        "missing_temporal_action": temporal.get("missing_or_wrong", []),
        "coherence_issues": coherence.get("issues", []),
    }


def build_dense_prompt_extraction_prompt(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "")
    required_text = extract_required_text(str(sample.get("prompt") or ""))
    schema = {
        "core_visual": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "present_evidence": ["brief visible evidence for subject, outfit, scene, prop, anchors, action"],
            "missing_or_wrong": ["missing or wrong core visual constraints"],
        },
        "visible_text": {
            "target": required_text,
            "best_visible_text": "exact visible transcription or null",
            "exact_required_text_visible": False,
            "status": "exact|partial|wrong|absent|unreadable|uncertain",
            "evidence": "brief frame-grounded evidence",
        },
        "speech_audio": {
            "status": "complete|mostly_complete|partial|failed|uncertain|inaudible",
            "speech_or_audio_evidence": ["speech language/content, offscreen cue, environmental sound, room tone"],
            "missing_or_wrong": ["missing/wrong/inaudible audio constraints"],
        },
        "temporal_action": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "observed_sequence": ["ordered visible/audio events across the clip"],
            "missing_or_wrong": ["dropped, simplified, reordered, or unstable timeline/action constraints"],
        },
        "cross_modal_coherence": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether text, speech/audio, human action, camera focus, and scene bind together",
            "issues": ["cross-modal contradictions or empty list"],
        },
        "reason": "concise evidence-based summary",
    }
    focus = FAMILY_FOCUS.get(family, "Check all dense prompt constraints.")
    return (
        "You are auditing HAVABench AVT4 dense prompt compliance. Return JSON only.\n"
        "Inspect visual frames and audio carefully across the whole clip. Do not infer success from the prompt.\n"
        "Mark a constraint missing or uncertain unless it is actually visible or audible in the video.\n\n"
        f"Prompt family: {family}\n"
        f"Family-specific focus: {focus}\n"
        f"Required exact visible text: {required_text}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: all important constraints in this subcategory are verifiable.\n"
        "- mostly_complete: only minor details are weak or approximate.\n"
        "- partial: some evidence exists but important constraints are missing, wrong, or unclear.\n"
        "- failed: this subcategory is mostly missing or contradictory.\n"
        "- uncertain: the video/audio evidence is too ambiguous after inspection.\n"
        "For visible text, transcribe only text actually seen in the video; do not copy from the prompt unless visible.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}"
    )
