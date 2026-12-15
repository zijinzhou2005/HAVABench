from __future__ import annotations

import json
from typing import Any

from eval_lib.visible_text_judge import extract_required_text, score_visible_text_extraction


FAMILY_REQUIREMENTS: dict[str, dict[str, Any]] = {
    "weather_forecast": {
        "accepted_formats": ["weather_forecast"],
        "focus": "weather-presenter segment with forecast information, weather board/map, presenter pointing, and forecast-style summary",
        "visual_cues": ["weather board or map", "forecast label or numbers", "presenter stance/pointing", "broadcast-like medium framing"],
        "sequence_cues": ["introduce weather condition", "mention temperature or wind", "point to board/map", "close with a forecast summary"],
        "audio_cues": ["forecast vocabulary", "presenter-style delivery", "requested speech language"],
    },
    "news_broadcast": {
        "accepted_formats": ["news_broadcast"],
        "focus": "news broadcast with headline/report structure, anchor-like delivery, and broadcast visual grammar",
        "visual_cues": ["anchor/report framing", "headline/lower-third or report label", "desk/microphone/news prop", "stable broadcast composition"],
        "sequence_cues": ["open with report/headline", "give short factual update", "maintain news pacing", "end like a segment"],
        "audio_cues": ["neutral reporter tone", "news-like narration", "requested speech language"],
    },
    "vlog_update": {
        "accepted_formats": ["vlog_update"],
        "focus": "casual vlog update with first-person address, personal update style, and informal pacing",
        "visual_cues": ["direct camera address", "casual framing", "personal prop/context", "single-person update composition"],
        "sequence_cues": ["open casually", "give personal update", "show or reference context", "close naturally"],
        "audio_cues": ["informal first-person speech", "conversational pacing", "requested speech language"],
    },
    "interview_segment": {
        "accepted_formats": ["interview_segment"],
        "focus": "interview segment with question-answer structure, speaker focus, and interview staging",
        "visual_cues": ["interviewer/interviewee setup or clear interview stance", "microphone/seating/table or interview prop", "speaker focus", "two-way segment framing"],
        "sequence_cues": ["ask or imply a question", "answer or respond", "alternate attention or active speaker", "close the exchange"],
        "audio_cues": ["Q&A or interview-style speech", "role-appropriate response", "requested speech language"],
    },
    "dance_or_fitness_tutorial": {
        "accepted_formats": ["tutorial_segment", "instructional_tutorial", "dance_or_fitness_tutorial"],
        "focus": "short instructional/tutorial segment with demonstrative steps, readable action or prop use, and coaching-style speech; the subject can be music, fitness, craft, lab, or another concrete task",
        "visual_cues": ["visible demonstration movement or prop use", "main action is readable", "practice/tutorial framing", "prop or body position used for instruction"],
        "sequence_cues": ["introduce step or move", "demonstrate one action", "give cue/correction/key point", "finish the mini-tutorial"],
        "audio_cues": ["instructional coaching", "step cue or key-point explanation", "requested speech language"],
    },
    "commercial_or_sports_commentary": {
        "accepted_formats": ["commercial", "sports_commentary", "commercial_or_sports_commentary"],
        "focus": "commercial or sports-commentary segment with energetic voice, highlight/product emphasis, and a closing slogan",
        "visual_cues": ["highlight/product emphasis", "energetic callout gesture", "slogan or score-like label", "ad/commentary composition"],
        "sequence_cues": ["open energetically", "describe highlight/product/play", "gesture or replay-like callout", "close with slogan/tagline"],
        "audio_cues": ["energetic announcer tone", "ad or sports-commentary phrasing", "requested speech language"],
    },
}

FORMAT_ALIASES = {
    "weather": "weather_forecast",
    "weather forecast": "weather_forecast",
    "weather_forecast": "weather_forecast",
    "forecast": "weather_forecast",
    "news": "news_broadcast",
    "news broadcast": "news_broadcast",
    "news_broadcast": "news_broadcast",
    "broadcast": "news_broadcast",
    "vlog": "vlog_update",
    "vlog update": "vlog_update",
    "vlog_update": "vlog_update",
    "interview": "interview_segment",
    "interview segment": "interview_segment",
    "interview_segment": "interview_segment",
    "tutorial": "tutorial_segment",
    "tutorial segment": "tutorial_segment",
    "instructional tutorial": "tutorial_segment",
    "skill tutorial": "tutorial_segment",
    "music tutorial": "tutorial_segment",
    "fitness tutorial": "tutorial_segment",
    "dance tutorial": "tutorial_segment",
    "dance_or_fitness_tutorial": "tutorial_segment",
    "commercial": "commercial",
    "advertisement": "commercial",
    "ad": "commercial",
    "sports commentary": "sports_commentary",
    "sports_commentary": "sports_commentary",
    "commentary": "sports_commentary",
    "commercial_or_sports_commentary": "commercial_or_sports_commentary",
    "generic": "generic",
    "none": "none",
    "absent": "none",
    "wrong": "wrong",
    "uncertain": "uncertain",
}

STATUS_SCORES = {
    "complete": 2,
    "clear": 2,
    "good": 2,
    "exact": 2,
    "mostly_complete": 2,
    "partial": 1,
    "weak": 1,
    "uncertain": 1,
    "failed": 0,
    "missing": 0,
    "wrong": 0,
    "generic": 0,
    "absent": 0,
    "unreadable": 0,
    "inaudible": 0,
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


def score_format_fidelity_policy(
    *,
    format_identity: str,
    format_sequence: str,
    visual_grammar: str,
    audio_script_style: str,
    cross_modal_fit: str,
    required_text_status: str | None = None,
    required_text_is_core: bool = False,
    media_readable: bool = True,
) -> dict[str, Any]:
    """Apply AVT2 core gates after separate visual, audio, and OCR stages."""

    evidence = {
        "format_identity": normalize_status(format_identity),
        "format_sequence": normalize_status(format_sequence),
        "visual_grammar": normalize_status(visual_grammar),
        "audio_script_style": normalize_status(audio_script_style),
        "cross_modal_fit": normalize_status(cross_modal_fit),
        "required_text_status": normalize_status(required_text_status),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "evidence": evidence,
        }

    failed = {"failed", "missing", "wrong", "generic", "absent", "inaudible"}
    hard_gate = None
    if evidence["format_identity"] in failed:
        hard_gate = "requested_format_missing_or_wrong"
    elif required_text_is_core and evidence["required_text_status"] in {
        "failed",
        "missing",
        "wrong",
        "absent",
        "unreadable",
    }:
        hard_gate = "required_format_text_missing_or_wrong"
    elif evidence["format_sequence"] in failed:
        hard_gate = "format_sequence_missing_or_wrong"
    elif evidence["audio_script_style"] in failed:
        hard_gate = "format_audio_or_script_missing_or_wrong"

    if hard_gate:
        label = "C"
    else:
        components = [
            evidence["format_identity"],
            evidence["format_sequence"],
            evidence["visual_grammar"],
            evidence["audio_script_style"],
            evidence["cross_modal_fit"],
        ]
        if required_text_is_core:
            components.append(evidence["required_text_status"])
        label = "A" if all(status_score(value) == 2 for value in components) else "B"

    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "evidence": evidence,
    }


def normalize_format(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    text = " ".join(text.split())
    return FORMAT_ALIASES.get(text, FORMAT_ALIASES.get(text.replace(" ", "_"), text.replace(" ", "_")))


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


def score_format_fidelity_extraction(parsed: dict[str, Any] | None, sample: dict[str, Any]) -> dict[str, Any]:
    required_text = extract_required_text(str(sample.get("prompt") or ""))
    if not isinstance(parsed, dict):
        return {
            "status": "unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "format_identity_score": None,
            "sequence_score": None,
            "visual_grammar_score": None,
            "audio_style_score": None,
            "text_score": None,
            "cross_modal_score": None,
        }

    family = str(sample.get("prompt_family") or "")
    req = FAMILY_REQUIREMENTS.get(family, {"accepted_formats": [family]})
    accepted = set(req["accepted_formats"])
    identity = parsed.get("format_identity") if isinstance(parsed.get("format_identity"), dict) else {}
    sequence = parsed.get("format_sequence") if isinstance(parsed.get("format_sequence"), dict) else {}
    visual = parsed.get("visual_grammar") if isinstance(parsed.get("visual_grammar"), dict) else {}
    audio = parsed.get("audio_script_style") if isinstance(parsed.get("audio_script_style"), dict) else {}
    cross = parsed.get("cross_modal_fit") if isinstance(parsed.get("cross_modal_fit"), dict) else {}

    observed_format = normalize_format(identity.get("observed_format"))
    identity_base = status_score(identity.get("status"))
    if observed_format in accepted:
        identity_score = max(identity_base, 1)
        if identity_base == 2:
            identity_score = 2
    elif observed_format in {"generic", "none", "wrong"}:
        identity_score = 0
    else:
        identity_score = min(identity_base, 1)

    text_info = score_required_text(parsed, required_text)
    text_score = text_info["score"] if text_info["score"] is not None else 0

    sequence_score = status_score(sequence.get("status"))
    visual_score = status_score(visual.get("status"))
    audio_score = status_score(audio.get("status"))
    cross_score = status_score(cross.get("status"))

    total = identity_score + sequence_score + visual_score + audio_score + text_score + cross_score
    max_score = 12
    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "format_identity_score": identity_score,
        "sequence_score": sequence_score,
        "visual_grammar_score": visual_score,
        "audio_style_score": audio_score,
        "text_score": text_score,
        "cross_modal_score": cross_score,
        "observed_format": observed_format,
        "expected_family": family,
        "text_status": text_info["status"],
        "text_candidate": text_info["candidate"],
        "identity_status": normalize_status(identity.get("status")),
        "sequence_status": normalize_status(sequence.get("status")),
        "visual_status": normalize_status(visual.get("status")),
        "audio_status": normalize_status(audio.get("status")),
        "cross_modal_status": normalize_status(cross.get("status")),
        "missing_sequence": sequence.get("missing_or_wrong", []),
        "missing_visual": visual.get("missing_or_wrong", []),
        "missing_audio": audio.get("missing_or_wrong", []),
        "cross_modal_issues": cross.get("issues", []),
    }


def build_format_fidelity_extraction_prompt(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "")
    req = FAMILY_REQUIREMENTS.get(
        family,
        {
            "focus": "requested video format fidelity",
            "visual_cues": ["format-specific visual cues"],
            "sequence_cues": ["format-specific sequence cues"],
            "audio_cues": ["format-specific audio or speech cues"],
        },
    )
    required_text = extract_required_text(str(sample.get("prompt") or ""))
    schema = {
        "format_identity": {
            "observed_format": "weather_forecast|news_broadcast|vlog_update|interview_segment|tutorial_segment|instructional_tutorial|dance_or_fitness_tutorial|commercial|sports_commentary|generic|none|uncertain",
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "brief evidence from frames/audio; do not infer from prompt",
        },
        "format_sequence": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "observed_structure": ["ordered segment steps visible/audible across the clip"],
            "missing_or_wrong": ["missing, generic, reordered, or contradictory format steps"],
        },
        "visual_grammar": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "present_cues": ["format-specific visual/layout/camera cues actually visible"],
            "missing_or_wrong": ["missing or wrong visual/camera/prop/layout cues"],
        },
        "audio_script_style": {
            "status": "complete|mostly_complete|partial|failed|uncertain|inaudible",
            "language_observed": "Mandarin|English|other|none|uncertain",
            "speech_or_sound_evidence": ["format-appropriate speech/narration/sound actually audible"],
            "missing_or_wrong": ["missing speech, wrong language, generic speech, wrong style, or unusable audio"],
        },
        "visible_text": {
            "target": required_text,
            "best_visible_text": "exact visible transcription or null",
            "exact_required_text_visible": False,
            "status": "exact|partial|wrong|absent|unreadable|uncertain",
            "evidence": "brief frame-grounded evidence",
        },
        "cross_modal_fit": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether visual format, speech style, visible text, and action feel like one coherent requested segment",
            "issues": ["cross-modal contradictions or empty list"],
        },
        "reason": "concise evidence-based summary",
    }
    return (
        "You are auditing HAVABench AVT2 format fidelity. Return JSON only.\n"
        "Inspect visual frames and audio across the whole clip. Do not infer success from the prompt.\n"
        "The setting/person may be unusual; score whether the clip behaves like the requested format, not whether the setting is conventional.\n"
        "Mark a subcategory partial or failed unless the required evidence is actually visible or audible.\n\n"
        f"Expected format family: {family}\n"
        f"Expected focus: {req['focus']}\n"
        f"Expected visual cues: {', '.join(req['visual_cues'])}\n"
        f"Expected sequence cues: {', '.join(req['sequence_cues'])}\n"
        f"Expected audio/script cues: {', '.join(req['audio_cues'])}\n"
        f"Required exact visible text: {required_text}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: all important cues in this subcategory are verifiable.\n"
        "- mostly_complete: the format is clear with only minor weak details.\n"
        "- partial: some relevant evidence exists but important cues are missing, generic, or unclear.\n"
        "- failed: this subcategory is mostly missing, generic, or contradictory.\n"
        "- uncertain: evidence remains ambiguous after careful inspection.\n"
        "For visible text, transcribe only text actually seen in the video; do not copy from the prompt unless visible.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}"
    )
