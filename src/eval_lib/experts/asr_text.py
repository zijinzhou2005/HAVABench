from __future__ import annotations

import os
from functools import lru_cache

from eval_lib.experts.text_matching import (
    character_error_rate,
    edit_error_rate,
    extract_spoken_target,
    keyword_recall,
)
from eval_lib.video_io import PreparedMedia


LANGUAGE_TO_WHISPER = {
    "zh": "zh",
    "mandarin chinese": "zh",
    "chinese": "zh",
    "cantonese": "zh",
    "sichuan mandarin": "zh",
    "en": "en",
    "english": "en",
    "french": "fr",
    "fr": "fr",
    "german": "de",
    "de": "de",
    "spanish": "es",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
}


@lru_cache(maxsize=4)
def load_whisper_model(model_name: str, device: str):
    import whisper

    return whisper.load_model(model_name, device=device)


def get_asr_config(runtime: dict) -> dict:
    config = dict(runtime.get("asr") or {})
    config.setdefault("backend", os.getenv("HAVA_ASR_BACKEND", "whisper"))
    config.setdefault("model_name", os.getenv("HAVA_ASR_MODEL", "small"))
    config.setdefault("device", os.getenv("HAVA_ASR_DEVICE", "cuda"))
    config.setdefault("fp16", os.getenv("HAVA_ASR_FP16", "1") != "0")
    return config


def language_hint(sample: dict) -> str | None:
    raw = str(sample.get("language") or "").strip().lower()
    if not raw:
        prompt = str(sample.get("prompt") or "").lower()
        if "mandarin" in prompt:
            raw = "mandarin chinese"
        elif "cantonese" in prompt:
            raw = "cantonese"
        elif "french" in prompt:
            raw = "french"
        elif "german" in prompt:
            raw = "german"
        elif "english" in prompt:
            raw = "english"
    return LANGUAGE_TO_WHISPER.get(raw)


def run_whisper(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.audio_path is None:
        raise RuntimeError("ASR evaluation requires an extracted audio path.")
    config = get_asr_config(runtime)
    backend = str(config.get("backend"))
    if backend != "whisper":
        raise RuntimeError(f"Unsupported ASR backend: {backend}")

    model = load_whisper_model(str(config["model_name"]), str(config["device"]))
    result = model.transcribe(
        str(media.audio_path),
        language=language_hint(sample),
        task="transcribe",
        fp16=bool(config.get("fp16")),
        verbose=False,
    )
    segments = result.get("segments") or []
    return {
        "backend": "whisper",
        "model_name": config["model_name"],
        "device": config["device"],
        "language_hint": language_hint(sample),
        "detected_language": result.get("language"),
        "text": str(result.get("text") or "").strip(),
        "segments": [
            {
                "start": float(segment.get("start", 0.0)),
                "end": float(segment.get("end", 0.0)),
                "text": str(segment.get("text") or "").strip(),
            }
            for segment in segments
            if isinstance(segment, dict)
        ],
    }


def score_transcript(sample: dict, transcript: str) -> dict:
    target = extract_spoken_target(sample.get("prompt"))
    if not target:
        return {
            "target_text": None,
            "note": "No exact spoken target was found in the prompt; returning transcript diagnostics only.",
            "transcript_nonempty": bool(transcript.strip()),
            "transcript_length": len(transcript.strip()),
        }
    token_error = edit_error_rate(target, transcript)
    char_error = character_error_rate(target, transcript)
    recall = keyword_recall(target, transcript)
    return {
        "target_text": target,
        "token_or_cjk_error": token_error,
        "character_error": char_error,
        "keyword_recall": recall,
        "final_score_100": min(
            value
            for value in (
                token_error.get("similarity_100"),
                char_error.get("similarity_100"),
                recall.get("recall_100"),
            )
            if value is not None
        ),
    }


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    try:
        asr = run_whisper(sample, media, runtime)
    except Exception as exc:
        return {
            "status": "error",
            "input_modality": "audio",
            "error": f"{type(exc).__name__}: {exc}",
        }

    scoring = score_transcript(sample, asr["text"])
    language_expected = language_hint(sample)
    language_detected = asr.get("detected_language")
    language_match = (
        language_expected is not None
        and language_detected is not None
        and language_expected == language_detected
    )

    return {
        "status": "ok",
        "input_modality": "audio",
        "scope_note": (
            "ASR is an auxiliary diagnostic. It is reliable for exact recall and rough "
            "language/intelligibility checks, but dialect naturalness and semantic "
            "appropriateness remain MLLM-primary."
        ),
        "asr": asr,
        "language": {
            "expected_whisper_code": language_expected,
            "detected_whisper_code": language_detected,
            "match": language_match,
        },
        "scoring": scoring,
        "normalized_100": {
            "asr_recall_100": scoring.get("final_score_100"),
            "language_match_100": 100.0 if language_match else 0.0 if language_expected else None,
        },
        "paper_report": {
            "asr_recall_100": scoring.get("final_score_100"),
            "asr_detected_language": language_detected,
        },
    }
