from __future__ import annotations

from typing import Any


LABEL_SCORES = {"A": 100.0, "B": 65.0, "C": 0.0}
STATUS_SCORES = {
    "complete": 2,
    "clear": 2,
    "good": 2,
    "natural": 2,
    "stable": 2,
    "partial": 1,
    "minor_issue": 1,
    "weak": 1,
    "uncertain": 1,
    "failed": 0,
    "missing": 0,
    "wrong": 0,
    "absent": 0,
    "unintelligible": 0,
    "broken": 0,
    "severe_artifact": 0,
}


def normalize_status(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    text = "_".join(text.split())
    aliases = {
        "yes": "complete",
        "present": "complete",
        "mostly": "partial",
        "mostly_complete": "partial",
        "minor": "minor_issue",
        "no": "missing",
        "none": "missing",
        "inaudible": "unintelligible",
        "robotic": "broken",
        "garbled": "unintelligible",
        "major_issue": "severe_artifact",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_speech_naturalness_policy(
    *,
    speech_presence: str,
    intelligibility: str,
    prosody_pacing: str,
    voice_continuity: str,
    artifact_control: str,
    media_readable: bool = True,
) -> dict[str, Any]:
    """A1 policy: audio-model judgment is primary; signal metrics are diagnostic."""

    evidence = {
        "speech_presence": normalize_status(speech_presence),
        "intelligibility": normalize_status(intelligibility),
        "prosody_pacing": normalize_status(prosody_pacing),
        "voice_continuity": normalize_status(voice_continuity),
        "artifact_control": normalize_status(artifact_control),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "evidence": evidence,
        }
    hard_gate = None
    if status_score(evidence["speech_presence"]) == 0:
        hard_gate = "required_speech_missing"
    elif status_score(evidence["intelligibility"]) == 0:
        hard_gate = "speech_unintelligible"
    elif status_score(evidence["voice_continuity"]) == 0:
        hard_gate = "voice_break_or_identity_collapse"
    elif status_score(evidence["artifact_control"]) == 0:
        hard_gate = "severe_audio_artifact"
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
        "specialist_diagnostics_role": "DNSMOS/NISQA diagnose signal quality; they do not replace semantic naturalness.",
    }
