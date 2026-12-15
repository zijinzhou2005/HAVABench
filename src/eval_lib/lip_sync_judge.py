from __future__ import annotations

import json
from typing import Any


FAMILY_FOCUS = {
    "front_talking_lip_sync": "front-facing mouth movement should follow spoken syllable timing",
    "side_view_lip_sync": "three-quarter or side-view mouth movement should remain visible and synchronized",
    "singing_lip_sync": "sung vowels and sustained notes should match sustained mouth shapes",
    "pause_and_silence_lip_sync": "mouth motion should stop during pauses or silence and resume with speech",
    "fast_syllable_lip_sync": "quick syllables should not lag, lead, loop, or drift away from mouth motion",
    "partial_occlusion_lip_sync": "brief occlusion is allowed, but visible mouth motion before/after it should stay synchronized",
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
    "inaudible": 0,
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
        "not_audible": "inaudible",
        "not_judgeable": "unjudgeable",
        "mismatch": "wrong",
        "desync": "failed",
        "out_of_sync": "failed",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_lip_sync_policy(
    speaker_tracks: list[dict[str, Any]],
    *,
    speech_present: bool,
    media_readable: bool = True,
) -> dict[str, Any]:
    """AV1 policy after VAD/ASR localization and per-face lip-sync scoring."""

    tracks = [
        {
            "speaker_id": track.get("speaker_id"),
            "required": bool(track.get("required", True)),
            "status": normalize_status(track.get("status")),
            "expert_score": track.get("expert_score"),
            "evidence": track.get("evidence"),
        }
        for track in speaker_tracks
    ]
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "tracks": tracks,
        }
    required = [track for track in tracks if track["required"]]
    failed = {"failed", "missing", "wrong", "absent", "not_visible", "unjudgeable"}
    hard_gate = None
    if not speech_present:
        hard_gate = "required_speech_missing"
    elif not required:
        hard_gate = "required_speaker_track_missing"
    elif any(track["status"] in failed for track in required):
        hard_gate = "required_speaker_lip_sync_failed"
    if hard_gate:
        label = "C"
    elif any(status_score(track["status"]) == 1 for track in required):
        label = "B"
    else:
        label = "A"
    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "tracks": tracks,
    }


def score_lip_sync_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    expected_keys = {
        "mouth_face_visibility",
        "foreground_speech_or_singing",
        "global_start_end_alignment",
        "local_syllable_mouth_alignment",
        "pause_silence_or_sustained_shape_behavior",
        "speaker_binding",
    }
    if not isinstance(parsed, dict) or not expected_keys.issubset(parsed):
        return {
            "status": "malformed_or_unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "mouth_visibility_score": None,
            "speech_presence_score": None,
            "global_alignment_score": None,
            "local_alignment_score": None,
            "pause_silence_score": None,
            "speaker_binding_score": None,
        }

    mouth = parsed.get("mouth_face_visibility") if isinstance(parsed.get("mouth_face_visibility"), dict) else {}
    speech = parsed.get("foreground_speech_or_singing") if isinstance(parsed.get("foreground_speech_or_singing"), dict) else {}
    global_align = (
        parsed.get("global_start_end_alignment")
        if isinstance(parsed.get("global_start_end_alignment"), dict)
        else {}
    )
    local_align = (
        parsed.get("local_syllable_mouth_alignment")
        if isinstance(parsed.get("local_syllable_mouth_alignment"), dict)
        else {}
    )
    pause = (
        parsed.get("pause_silence_or_sustained_shape_behavior")
        if isinstance(parsed.get("pause_silence_or_sustained_shape_behavior"), dict)
        else {}
    )
    speaker = parsed.get("speaker_binding") if isinstance(parsed.get("speaker_binding"), dict) else {}

    mouth_score = status_score(mouth.get("status"))
    speech_score = status_score(speech.get("status"))
    global_score = status_score(global_align.get("status"))
    local_score = status_score(local_align.get("status"))
    pause_score = status_score(pause.get("status"))
    speaker_score = status_score(speaker.get("status"))
    total = mouth_score + speech_score + global_score + local_score + pause_score + speaker_score
    max_score = 12
    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "mouth_visibility_score": mouth_score,
        "speech_presence_score": speech_score,
        "global_alignment_score": global_score,
        "local_alignment_score": local_score,
        "pause_silence_score": pause_score,
        "speaker_binding_score": speaker_score,
        "mouth_visibility_status": normalize_status(mouth.get("status")),
        "speech_presence_status": normalize_status(speech.get("status")),
        "global_alignment_status": normalize_status(global_align.get("status")),
        "local_alignment_status": normalize_status(local_align.get("status")),
        "pause_silence_status": normalize_status(pause.get("status")),
        "speaker_binding_status": normalize_status(speaker.get("status")),
        "visible_mouth_events": mouth.get("events", []),
        "audible_speech_events": speech.get("events", []),
        "global_alignment_issues": global_align.get("issues", []),
        "local_alignment_issues": local_align.get("issues", []),
        "pause_silence_issues": pause.get("issues", []),
        "speaker_binding_issues": speaker.get("issues", []),
        "reason": parsed.get("reason"),
    }


def build_lip_sync_extraction_prompt(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "")
    schema = {
        "mouth_face_visibility": {
            "status": "complete|mostly_complete|partial|failed|not_visible|uncertain|unjudgeable",
            "events": [
                {
                    "time_range": "seconds or unknown",
                    "evidence": "which face/mouth is visible during speech or singing",
                }
            ],
            "issues": ["mouth too small, blurred, hidden, wrong face, or empty list"],
        },
        "foreground_speech_or_singing": {
            "status": "complete|mostly_complete|partial|failed|missing|inaudible|uncertain",
            "events": [
                {
                    "time_range": "seconds or unknown",
                    "evidence": "audible speech/singing segments, pauses, or silence",
                }
            ],
            "issues": ["no foreground voice, unrelated audio, noise masking, or empty list"],
        },
        "global_start_end_alignment": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "evidence": "whether visible mouth activity starts and stops with heard voice",
            "issues": ["speech before mouth motion, mouth before speech, voice continues after mouth stops, or empty list"],
        },
        "local_syllable_mouth_alignment": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "evidence": "several checked moments across the clip, not just one frame",
            "issues": ["repeated lag/lead, looped mouth motion, wrong open/closed rhythm, drift, or empty list"],
        },
        "pause_silence_or_sustained_shape_behavior": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "evidence": "pause/silence behavior for speech, or sustained mouth shape for singing",
            "issues": ["mouth keeps moving during silence, stops during voice, unstable sung vowels, or empty list"],
        },
        "speaker_binding": {
            "status": "complete|mostly_complete|partial|failed|uncertain|unjudgeable",
            "evidence": "whether the audible voice is bound to the visible active speaker, not another face/source",
            "issues": ["wrong speaker moves, silent visible speaker, non-speaking mouth moves, voice swap, or empty list"],
        },
        "reason": "concise evidence-based summary",
    }
    return (
        "You are auditing HAVABench AV1 lip synchronization. Return JSON only.\n"
        "Inspect both the visible mouth/face and the attached audio across the whole clip. Do not infer success from the prompt.\n"
        "This is a lip-sync metric, not a transcript-recall metric: do not require exact word transcription, but speech or singing must be audible and bound to the visible mouth.\n"
        "Check start, middle, and end timing, plus several local moments where the mouth opens/closes or a sung vowel is sustained.\n"
        "If the mouth is hidden, no speech/singing is audible, or the voice belongs to another speaker/source, mark downstream alignment fields failed or unjudgeable instead of giving neutral credit.\n\n"
        f"Prompt family: {family}\n"
        f"Family focus: {FAMILY_FOCUS.get(family, 'visible mouth movement should align with audible voice timing')}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: clearly satisfied by visible mouth and audible voice evidence.\n"
        "- mostly_complete: clear success with only tiny uncertainty or weak visibility.\n"
        "- partial: related evidence exists but a meaningful timing, visibility, or binding issue remains.\n"
        "- failed/missing/inaudible/not_visible: major evidence is absent, mismatched, or clearly out of sync.\n"
        "- uncertain/unjudgeable: the clip is too unclear to assess; do not treat this as good lip sync.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Keep lists short: at most five events or issues per field."
    )
