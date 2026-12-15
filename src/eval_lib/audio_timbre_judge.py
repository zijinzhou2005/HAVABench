from __future__ import annotations

import json
from typing import Any


FAMILY_FOCUS = {
    "human_age_voice_timbre": "speaker age/gender impression and human voice color",
    "professional_voice_timbre": "professional-role voice style such as anchor, doctor, teacher, or coach",
    "singing_voice_timbre": "wordless sung vocal color, not ordinary speech or instrumental sound",
    "instrument_timbre": "requested musical instrument identity and stable tone color",
    "instrument_technique_timbre": "requested instrument technique or tone change",
    "material_event_timbre": "single human-triggered material sound source such as glass, wood, paper, or metal",
    "material_contrast_timbre": "multiple requested material sounds remain distinguishable",
    "animal_or_object_source_timbre": "requested animal/object/environmental source identity",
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
    "generic": 0,
    "inaudible": 0,
    "unjudgeable": 0,
}

TIMBRE_LABEL_SCORES = {"A": 100.0, "B": 65.0, "C": 0.0}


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
        "ambiguous": "uncertain",
        "no": "missing",
        "none": "missing",
        "not_audible": "inaudible",
        "not_judgeable": "unjudgeable",
        "mismatch": "wrong",
        "source_confusion": "wrong",
        "generic_sound": "generic",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_audio_timbre_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    expected_keys = {
        "target_source_presence",
        "timbre_identity_match",
        "timbre_stability_dominance",
        "realism_artifact_control",
        "non_target_leakage_control",
    }
    if not isinstance(parsed, dict) or not expected_keys.issubset(parsed):
        return {
            "status": "malformed_or_unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "presence_score": None,
            "identity_score": None,
            "stability_score": None,
            "realism_score": None,
            "leakage_score": None,
        }

    presence = parsed.get("target_source_presence") if isinstance(parsed.get("target_source_presence"), dict) else {}
    identity = parsed.get("timbre_identity_match") if isinstance(parsed.get("timbre_identity_match"), dict) else {}
    stability = (
        parsed.get("timbre_stability_dominance")
        if isinstance(parsed.get("timbre_stability_dominance"), dict)
        else {}
    )
    realism = parsed.get("realism_artifact_control") if isinstance(parsed.get("realism_artifact_control"), dict) else {}
    leakage = parsed.get("non_target_leakage_control") if isinstance(parsed.get("non_target_leakage_control"), dict) else {}

    presence_score = status_score(presence.get("status"))
    identity_score = status_score(identity.get("status"))
    stability_score = status_score(stability.get("status"))
    realism_score = status_score(realism.get("status"))
    leakage_score = status_score(leakage.get("status"))
    total = presence_score + identity_score + stability_score + realism_score + leakage_score
    max_score = 10
    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "presence_score": presence_score,
        "identity_score": identity_score,
        "stability_score": stability_score,
        "realism_score": realism_score,
        "leakage_score": leakage_score,
        "presence_status": normalize_status(presence.get("status")),
        "identity_status": normalize_status(identity.get("status")),
        "stability_status": normalize_status(stability.get("status")),
        "realism_status": normalize_status(realism.get("status")),
        "leakage_status": normalize_status(leakage.get("status")),
        "heard_events": presence.get("events", []),
        "identity_issues": identity.get("issues", []),
        "stability_issues": stability.get("issues", []),
        "realism_issues": realism.get("issues", []),
        "leakage_issues": leakage.get("issues", []),
        "reason": parsed.get("reason"),
    }


def score_family_specific_timbre_evidence(
    *,
    target_presence: str,
    source_identity: str,
    stability: str = "complete",
    realism: str = "complete",
    non_target_leakage: str = "complete",
    media_readable: bool = True,
) -> dict[str, Any]:
    """Apply the strict A2 rubric after family-specific specialists run.

    Specialist stages are responsible for source/event classification. This
    function deliberately does not average unrelated scalar scores: missing or
    wrong source identity is a hard failure, while ambiguous but related
    evidence is capped at B.
    """

    normalized = {
        "target_presence": normalize_status(target_presence),
        "source_identity": normalize_status(source_identity),
        "stability": normalize_status(stability),
        "realism": normalize_status(realism),
        "non_target_leakage": normalize_status(non_target_leakage),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "evidence": normalized,
        }

    hard_fail_values = {
        "failed",
        "missing",
        "wrong",
        "absent",
        "generic",
        "inaudible",
        "unjudgeable",
    }
    hard_gate = None
    if normalized["target_presence"] in hard_fail_values:
        hard_gate = "target_source_missing"
    elif normalized["source_identity"] in hard_fail_values:
        hard_gate = "wrong_source_or_timbre_identity"

    if hard_gate:
        label = "C"
    else:
        component_scores = [
            status_score(normalized["target_presence"]),
            status_score(normalized["source_identity"]),
            status_score(normalized["stability"]),
            status_score(normalized["realism"]),
            status_score(normalized["non_target_leakage"]),
        ]
        if min(component_scores) == 0:
            label = "C"
            hard_gate = "unusable_component_evidence"
        elif min(component_scores) == 1:
            label = "B"
        else:
            label = "A"

    return {
        "status": "ok",
        "label": label,
        "score": TIMBRE_LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "evidence": normalized,
    }


def build_family_specific_timbre_comparison_prompt(
    *,
    prompt_family: str,
    target_description: str,
    blind_observation: dict[str, Any],
) -> str:
    """Build the target-comparison stage after a blind audio observation."""

    schema = {
        "target_presence": "complete|partial|missing|inaudible",
        "source_identity": "complete|partial|wrong|generic|uncertain",
        "stability": "complete|partial|failed|uncertain",
        "realism": "complete|partial|failed|uncertain",
        "non_target_leakage": "complete|partial|failed|uncertain",
        "evidence": "short comparison grounded only in the blind observation",
    }
    return (
        "You are the comparison stage of a strict audio-timbre evaluator. Return JSON only.\n"
        "The observation was produced by an audio model that listened without seeing the target. "
        "Compare that observation with the target. Never reinterpret the target as audible evidence.\n"
        "A clearly different source, speaker sex/age class, animal, object, material, instrument, "
        "technique, or ordered event sequence must use source_identity=wrong, not partial.\n"
        "Use partial only when the target family is actually present but weak, masked, unstable, "
        "or mildly ambiguous.\n\n"
        f"Prompt family: {prompt_family}\n"
        f"Target audio description: {target_description}\n\n"
        "Independent blind observation:\n"
        f"{json.dumps(blind_observation, ensure_ascii=False, indent=2)}\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}"
    )


def build_audio_timbre_extraction_prompt(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "")
    schema = {
        "target_source_presence": {
            "status": "complete|mostly_complete|partial|failed|missing|inaudible|uncertain|unjudgeable",
            "events": [
                {
                    "time_range": "seconds or unknown",
                    "evidence": "audible source, voice, instrument, material event, or environmental sound",
                }
            ],
            "issues": ["missing, too quiet, masked, replaced, or empty list"],
        },
        "timbre_identity_match": {
            "status": "complete|mostly_complete|partial|failed|wrong|generic|uncertain",
            "evidence": "whether the heard timbre/source identity matches the requested prompt target",
            "issues": ["wrong source family, generic voice/sound, ordinary speech instead of singing, wrong material/instrument, or empty list"],
        },
        "timbre_stability_dominance": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether target timbre remains stable and dominant across the clip",
            "issues": ["source drift, competing dominant sound, collapse into noise/music/speech, or empty list"],
        },
        "realism_artifact_control": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether artifacts interfere with recognizing the requested timbre",
            "issues": ["clipping, buzz, robotic texture, muffling, discontinuity, synthetic artifacts, or empty list"],
        },
        "non_target_leakage_control": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether prohibited or irrelevant sources are absent or minor",
            "issues": ["unwanted speech, music, wrong instrument/object, background noise masking target, or empty list"],
        },
        "reason": "concise audio-only evidence-based summary",
    }
    return (
        "You are auditing HAVABench A2 timbre correctness. Return JSON only.\n"
        "Use the attached audio only. Ignore all visual content, subtitles, and prompt plausibility.\n"
        "First extract what is actually audible, then judge whether the dominant source/timbre matches the prompt target.\n"
        "Do not reward generic speech, generic music, or any clear sound if it does not match the requested source/timbre.\n"
        "For no-spoken-words samples, penalize added speech. For material or instrument samples, penalize replacement by voice, generic music, or noise.\n\n"
        f"Prompt family: {family}\n"
        f"Family focus: {FAMILY_FOCUS.get(family, 'requested audio source and timbre identity')}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: clearly satisfies the subrequirement.\n"
        "- mostly_complete: clear success with only minor weakness.\n"
        "- partial/weak: related target evidence exists but is incomplete, ambiguous, weak, or partly masked.\n"
        "- failed/missing/wrong/generic/inaudible: target source or timbre is absent, replaced, generic, or not judgeable.\n"
        "- uncertain/unjudgeable: audio is too unclear to decide.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Keep lists short: at most five events or issues per field."
    )
