from __future__ import annotations

from eval_lib.experts.at2_language_intelligibility_asr import evaluate as evaluate_asr
from eval_lib.video_io import PreparedMedia


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    """Reuse the calibrated ASR path while exposing AT1-specific semantics."""
    result = evaluate_asr(sample, media, runtime)
    if result.get("status") != "ok":
        return result

    normalized = result.get("normalized_100")
    normalized = normalized if isinstance(normalized, dict) else {}
    score = normalized.get("asr_text_match_score_100")
    bucket = normalized.get("asr_intelligibility_bucket")
    normalized["asr_exact_recall_score_100"] = score
    normalized["asr_exact_recall_bucket"] = bucket
    result["normalized_100"] = normalized
    result["scope_note"] = (
        "Whisper ASR plus deterministic CER/WER matching is candidate evidence for "
        "AT1 target-text recall. It checks recoverable words, names, and numbers from "
        "audio only, but accent, generated-speech artifacts, language support, and "
        "ASR substitutions remain confounders; human labels are the sole gold standard."
    )
    result["paper_report"] = {
        "at1_asr_exact_recall_score_100": score,
        "at1_asr_exact_recall_bucket": bucket,
    }
    return result
