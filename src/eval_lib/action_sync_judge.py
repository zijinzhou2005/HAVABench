from __future__ import annotations

import json
import re
from typing import Any


FAMILY_FOCUS = {
    "percussive_hand_actions": "three repeated contacts from one explicit source and surface, with one impact sound at each visible contact",
    "instrument_action_sync": "visible hand/instrument beats with audio attacks aligned to motion",
    "mechanical_object_sync": "small latch/object opening or closing with clicks at contact/stop moments",
    "dance_rhythm_sync": "body steps/gestures land on the audible beat, not before or after it",
    "object_contact_sync": "visible contact with the specified object and a matching impact sound",
    "continuous_action_sound": "continuous visible action with sound that starts, sustains, and stops with the motion",
    "multi_event_sound_chain": "ordered visible action chain with distinct sounds in the same order",
    "offscreen_sound_reaction": "offscreen sound cue remains offscreen and the human reacts immediately in the correct direction",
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
    "inaudible": 0,
    "unjudgeable": 0,
}

LABEL_SCORES = {"A": 100.0, "B": 65.0, "C": 0.0}

SEMANTIC_MISMATCH_PATTERNS = (
    "instead of",
    "rather than",
    "not the requested",
    "not requested",
    "wrong action",
    "wrong source",
    "wrong sound",
    "different action",
    "different source",
    "substituted",
    "replaced",
    "unrelated",
    "decoupled",
    "does not correspond",
    "does not match the prompt",
    "prompt mismatch",
)

NEGATED_MISMATCH_RE = re.compile(
    r"\b(?:no|without(?:\s+any)?|not)\s+"
    r"(?:(?:missing|wrong)\s+(?:or|and)\s+)?"
    r"(?:substitut\w*|replac\w*|wrong\s+(?:action|source|sound)s?|"
    r"missing\s+(?:requested\s+)?events?)\b"
)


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
        "not_audible": "inaudible",
        "mismatch": "wrong",
        "not_judgeable": "unjudgeable",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_action_sync_policy(
    *,
    requested_visible_event: str,
    requested_audio_event: str,
    source_binding: str,
    onset_alignment: str,
    rhythm_duration: str,
    order_reaction_logic: str,
    media_readable: bool = True,
) -> dict[str, Any]:
    evidence = {
        "requested_visible_event": normalize_status(requested_visible_event),
        "requested_audio_event": normalize_status(requested_audio_event),
        "source_binding": normalize_status(source_binding),
        "onset_alignment": normalize_status(onset_alignment),
        "rhythm_duration": normalize_status(rhythm_duration),
        "order_reaction_logic": normalize_status(order_reaction_logic),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "evidence": evidence,
        }
    failed = {"failed", "missing", "wrong", "absent", "inaudible", "unjudgeable"}
    hard_gate = None
    if evidence["requested_visible_event"] in failed:
        hard_gate = "requested_visible_action_missing_or_wrong"
    elif evidence["requested_audio_event"] in failed:
        hard_gate = "requested_audio_event_missing_or_wrong"
    elif evidence["source_binding"] in failed:
        hard_gate = "wrong_action_sound_source_binding"
    elif evidence["onset_alignment"] in failed:
        hard_gate = "action_sound_onset_misaligned"
    elif evidence["order_reaction_logic"] in failed:
        hard_gate = "event_order_or_reaction_logic_failed"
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
        "evidence": evidence,
    }


def semantic_mismatch_evidence(parsed: dict[str, Any]) -> str:
    """Detect when the extraction admits prompt-action/source substitution."""

    fields: list[Any] = []
    for key in (
        "requested_prompt_match",
        "visible_event_extraction",
        "audio_event_extraction",
        "source_binding_wrong_sound",
        "order_or_reaction_logic",
    ):
        value = parsed.get(key)
        if isinstance(value, dict):
            fields.extend([value.get("status"), value.get("evidence"), value.get("reason")])
            issues = value.get("issues") or value.get("missing_or_unclear")
            if isinstance(issues, list):
                fields.extend(issues)
    fields.append(parsed.get("reason"))
    text = " ".join(str(item or "") for item in fields).lower()
    if not text.strip():
        return ""
    requested_match = parsed.get("requested_prompt_match")
    if isinstance(requested_match, dict) and normalize_status(requested_match.get("status")) in {"failed", "wrong", "missing"}:
        return str(requested_match.get("evidence") or requested_match.get("reason") or "requested_prompt_match failed")
    text = NEGATED_MISMATCH_RE.sub("", text)
    for pattern in SEMANTIC_MISMATCH_PATTERNS:
        if pattern in text and any(anchor in text for anchor in ("request", "prompt", "instead", "wrong", "substitut", "replac")):
            return pattern
    return ""


def score_action_sync_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    expected_keys = {
        "visible_event_extraction",
        "audio_event_extraction",
        "onset_alignment",
        "rhythm_duration",
        "source_binding_wrong_sound",
        "order_or_reaction_logic",
    }
    if not isinstance(parsed, dict) or not expected_keys.issubset(parsed):
        return {
            "status": "malformed_or_unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "visible_event_score": None,
            "audio_event_score": None,
            "onset_alignment_score": None,
            "rhythm_duration_score": None,
            "source_binding_score": None,
            "order_reaction_score": None,
        }

    visible = parsed.get("visible_event_extraction") if isinstance(parsed.get("visible_event_extraction"), dict) else {}
    audio = parsed.get("audio_event_extraction") if isinstance(parsed.get("audio_event_extraction"), dict) else {}
    onset = parsed.get("onset_alignment") if isinstance(parsed.get("onset_alignment"), dict) else {}
    rhythm = parsed.get("rhythm_duration") if isinstance(parsed.get("rhythm_duration"), dict) else {}
    source = parsed.get("source_binding_wrong_sound") if isinstance(parsed.get("source_binding_wrong_sound"), dict) else {}
    order = parsed.get("order_or_reaction_logic") if isinstance(parsed.get("order_or_reaction_logic"), dict) else {}

    visible_score = status_score(visible.get("status"))
    audio_score = status_score(audio.get("status"))
    onset_score = status_score(onset.get("status"))
    rhythm_score = status_score(rhythm.get("status"))
    source_score = status_score(source.get("status"))
    order_score = status_score(order.get("status"))
    semantic_evidence = semantic_mismatch_evidence(parsed)
    semantic_flag = bool(semantic_evidence)
    if semantic_flag:
        source_score = 0
    total = visible_score + audio_score + onset_score + rhythm_score + source_score + order_score
    max_score = 12
    if semantic_flag:
        total = min(total, 6)
    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "visible_event_score": visible_score,
        "audio_event_score": audio_score,
        "onset_alignment_score": onset_score,
        "rhythm_duration_score": rhythm_score,
        "source_binding_score": source_score,
        "order_reaction_score": order_score,
        "visible_status": normalize_status(visible.get("status")),
        "audio_status": normalize_status(audio.get("status")),
        "onset_status": normalize_status(onset.get("status")),
        "rhythm_status": normalize_status(rhythm.get("status")),
        "source_status": normalize_status(source.get("status")),
        "order_reaction_status": normalize_status(order.get("status")),
        "visible_events": visible.get("events", []),
        "audio_events": audio.get("events", []),
        "estimated_offsets": onset.get("estimated_offsets", []),
        "onset_issues": onset.get("issues", []),
        "rhythm_issues": rhythm.get("issues", []),
        "source_issues": source.get("issues", []),
        "order_reaction_issues": order.get("issues", []),
        "semantic_mismatch_flag": semantic_flag,
        "semantic_mismatch_evidence": semantic_evidence,
    }


def build_action_sync_extraction_prompt(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "")
    schema = {
        "visible_event_extraction": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "events": [
                {"label": "visible contact/action/reaction", "time_estimate": "seconds or unknown", "evidence": "brief visual evidence"}
            ],
            "missing_or_unclear": ["missing/hidden/ambiguous visual event evidence"],
        },
        "audio_event_extraction": {
            "status": "complete|mostly_complete|partial|failed|uncertain|inaudible",
            "events": [
                {"label": "audible clap/click/beat/impact/cue", "time_estimate": "seconds or unknown", "evidence": "brief audio evidence"}
            ],
            "missing_or_unclear": ["missing/inaudible/extra/wrong audio event evidence"],
        },
        "onset_alignment": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "estimated_offsets": ["per-event early/late/on-time estimate, e.g. sound late by ~0.3s"],
            "issues": ["early, late, missing, duplicated, or unjudgeable onset issues"],
        },
        "rhythm_duration": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether rhythm, sustained sound, repetition count, and ending follow visible actions",
            "issues": ["rhythm/count/duration/ending mismatch or empty list"],
        },
        "source_binding_wrong_sound": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether heard sounds are plausibly tied to the visible source/action or requested offscreen cue",
            "issues": ["wrong source, unrelated sound, speech/music masking, visible source contradiction, or empty list"],
        },
        "requested_prompt_match": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether the visible action/source and audible sound are the requested prompt events, not just another synchronized event",
            "issues": ["wrong substituted action/source/sound, missing requested event, or empty list"],
        },
        "order_or_reaction_logic": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "for chains: visible and audio event order; for offscreen cues: cue then reaction timing/direction; otherwise event count/order",
            "issues": ["wrong order, missing reaction, wrong direction, source appears when it should be offscreen, or empty list"],
        },
        "reason": "concise evidence-based summary",
    }
    return (
        "You are auditing HAVABench AV3 action-sound synchronization. Return JSON only.\n"
        "Inspect both visual motion and audio across the whole clip. Do not infer success from the prompt.\n"
        "First extract the actual visible events and actual audible events, then judge synchronization against the requested prompt action and sound.\n"
        "Do not reward a different generated action just because it has internally synchronized audio. If the requested source/action/sound is replaced by another event, mark the affected extraction and sync fields failed.\nIf the requested visible action or requested audible event is missing, mark downstream sync subcategories failed or unjudgeable instead of giving a neutral score.\n\n"
        f"Prompt family: {family}\n"
        f"Family focus: {FAMILY_FOCUS.get(family, 'visible action and matching sound timing')}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: the requested prompt events are present and timing/source binding is verifiably correct.\n"
        "- mostly_complete: sync is clear with only tiny uncertainty or weak details.\n"
        "- partial: some requested event evidence exists but timing/source/order is weak, incomplete, or ambiguous.\n"
        "- failed: missing requested event, wrong substituted action/source, clear early/late/mismatched sound, wrong order, prompt leakage, or unrelated audio.\n"
        "- unjudgeable: the action or sound is too hidden/noisy to assess; do not treat this as good sync.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Keep each evidence list short: at most five events or issues per field."
    )
