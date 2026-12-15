from __future__ import annotations

from typing import Any, Iterable


LABEL_SCORES = {"A": 100.0, "B": 65.0, "C": 0.0}

_LANGUAGE_ALIASES = {
    "chinese": "zh",
    "cmn": "zh",
    "en": "en",
    "english": "en",
    "ja": "ja",
    "japanese": "ja",
    "ko": "ko",
    "korean": "ko",
    "mandarin": "zh",
    "zh": "zh",
}


def normalize_language(value: Any) -> str:
    text = str(value or "").strip().lower().replace("_", "-")
    return _LANGUAGE_ALIASES.get(text, text.split("-", 1)[0] if text else "unknown")


def _valid_scores(values: Iterable[float | int | None]) -> list[float]:
    return [
        max(0.0, min(100.0, float(value)))
        for value in values
        if value is not None
    ]


def _language_evidence(
    *,
    expected_language: str,
    detected_languages: Iterable[str | None],
) -> dict[str, Any]:
    expected = normalize_language(expected_language)
    detected = [
        normalize_language(value)
        for value in detected_languages
        if normalize_language(value) != "unknown"
    ]
    matching = sum(value == expected for value in detected)
    conflicting = sum(value != expected for value in detected)
    return {
        "expected": expected,
        "detected": detected,
        "matching": matching,
        "conflicting": conflicting,
        "all_conflict": bool(detected) and conflicting == len(detected),
    }


def score_text_recall_evidence(
    *,
    asr_match_scores: Iterable[float | int | None],
    expected_language: str,
    detected_languages: Iterable[str | None],
    media_readable: bool = True,
    speech_present: bool = True,
) -> dict[str, Any]:
    """Score AT1 using strict target-text evidence from independent ASRs."""

    scores = _valid_scores(asr_match_scores)
    language = _language_evidence(
        expected_language=expected_language,
        detected_languages=detected_languages,
    )
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "asr_match_scores": scores,
            "language": language,
        }

    hard_gate = None
    if not speech_present or not scores:
        hard_gate = "missing_or_unusable_speech"
    elif language["all_conflict"]:
        hard_gate = "wrong_language"

    if hard_gate:
        label = "C"
    else:
        best = max(scores)
        worst = min(scores)
        mean = sum(scores) / len(scores)
        if best >= 90.0 and mean >= 90.0 and worst >= 85.0:
            label = "A"
        elif best >= 70.0 and mean >= 65.0:
            label = "B"
        else:
            label = "C"

    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "asr_match_scores": scores,
        "mean_asr_match_score": round(sum(scores) / len(scores), 4) if scores else None,
        "language": language,
    }


def score_language_intelligibility_evidence(
    *,
    asr_match_scores: Iterable[float | int | None],
    expected_language: str,
    detected_languages: Iterable[str | None],
    blind_speech_quality: str,
    media_readable: bool = True,
    speech_present: bool = True,
) -> dict[str, Any]:
    """Score AT2 without treating exact WER as the metric itself.

    Correct language is a hard requirement. Independent ASR recoverability
    determines whether the output contains real, target-relevant words rather
    than language-like phonemes. A blind audio-quality stage supplies evidence
    about articulation and pacing but cannot override missing/wrong content.
    """

    scores = _valid_scores(asr_match_scores)
    language = _language_evidence(
        expected_language=expected_language,
        detected_languages=detected_languages,
    )
    quality = str(blind_speech_quality or "").strip().upper()
    if quality not in LABEL_SCORES:
        quality = "B"

    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "asr_match_scores": scores,
            "language": language,
            "blind_speech_quality": quality,
        }

    hard_gate = None
    if not speech_present or not scores:
        hard_gate = "missing_or_unusable_speech"
    elif language["all_conflict"]:
        hard_gate = "wrong_language"
    elif quality == "C":
        hard_gate = "unintelligible_or_broken_speech"

    if hard_gate:
        label = "C"
    else:
        best = max(scores)
        worst = min(scores)
        mean = sum(scores) / len(scores)
        if quality == "A" and best >= 95.0 and worst >= 65.0 and mean >= 80.0:
            label = "A"
        elif best >= 45.0 and mean >= 35.0:
            label = "B"
        else:
            label = "C"

    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "asr_match_scores": scores,
        "mean_asr_match_score": round(sum(scores) / len(scores), 4) if scores else None,
        "language": language,
        "blind_speech_quality": quality,
    }
