from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import Any

from eval_lib.experts.at2_language_intelligibility_asr import (
    asr_bucket,
    clean_text,
    language_code,
    normalize_words,
    resolve_whisper_bin,
    run_whisper_cli,
    text_metrics,
)
from eval_lib.experts.av2_active_speaker_proxy import extract_expected_turns
from eval_lib.video_io import PreparedMedia


def subsequence_recall(reference_tokens: list[str], transcript_tokens: list[str]) -> tuple[float | None, list[int]]:
    if not reference_tokens:
        return None, []
    matched_indices: list[int] = []
    cursor = 0
    for token in reference_tokens:
        found = None
        for idx in range(cursor, len(transcript_tokens)):
            if transcript_tokens[idx] == token:
                found = idx
                break
        if found is None:
            continue
        matched_indices.append(found)
        cursor = found + 1
    return len(matched_indices) / len(reference_tokens), matched_indices


def turn_recall(turns: list[dict[str, Any]], transcript: str) -> dict[str, Any]:
    transcript_tokens = normalize_words(transcript)
    turn_rows: list[dict[str, Any]] = []
    recalls: list[float] = []
    first_indices: list[int | None] = []
    for idx, turn in enumerate(turns, 1):
        text = str(turn.get("text") or "")
        tokens = normalize_words(text)
        recall, matched = subsequence_recall(tokens, transcript_tokens)
        recall_100 = round(100.0 * recall, 4) if recall is not None else None
        if recall is not None:
            recalls.append(recall)
        first_idx = matched[0] if matched else None
        first_indices.append(first_idx)
        turn_rows.append(
            {
                "turn_index": idx,
                "speaker_label": turn.get("speaker_label"),
                "raw_label": turn.get("raw_label"),
                "expected_text": text,
                "expected_token_count": len(tokens),
                "matched_token_count": len(matched),
                "turn_text_recall_100": recall_100,
                "first_matched_token_index": first_idx,
            }
        )
    order_inversions = 0
    previous = -1
    for first_idx in first_indices:
        if first_idx is None:
            continue
        if first_idx < previous:
            order_inversions += 1
        previous = first_idx
    order_score = 100.0 if not order_inversions else max(0.0, 100.0 - 35.0 * order_inversions)
    return {
        "turns": turn_rows,
        "mean_turn_text_recall_100": round(100.0 * mean(recalls), 4) if recalls else None,
        "order_score_100": round(order_score, 4),
        "order_inversions": order_inversions,
    }


def dialogue_flags(
    *,
    text_score: float | None,
    mean_turn_recall: float | None,
    order_score: float | None,
    transcript: str,
    turn_rows: list[dict[str, Any]],
) -> list[str]:
    flags: list[str] = []
    if not transcript.strip():
        flags.append("empty_asr_transcript")
    if text_score is not None and text_score < 50:
        flags.append("low_full_dialogue_text_match")
    if mean_turn_recall is not None and mean_turn_recall < 50:
        flags.append("low_mean_turn_text_recall")
    if order_score is not None and order_score < 100:
        flags.append("possible_turn_order_mismatch")
    for row in turn_rows:
        recall = row.get("turn_text_recall_100")
        if recall is not None and float(recall) < 40:
            flags.append(f"missing_or_poor_turn_text_{row.get('turn_index')}")
    return flags


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.audio_path is None:
        raise RuntimeError("AV2 dialogue ASR proxy requires an extracted audio path.")

    config = runtime.get("whisper_asr") if isinstance(runtime.get("whisper_asr"), dict) else {}
    if not config.get("enabled", True):
        return {
            "status": "skipped_disabled",
            "input_modality": "audio_only",
            "scope_note": "AV2 dialogue ASR proxy is disabled by runtime config.",
        }

    turns = [turn for turn in extract_expected_turns(sample) if turn.get("audible") and str(turn.get("text") or "").strip()]
    if not turns:
        return {
            "status": "skipped_no_expected_dialogue",
            "input_modality": "audio_only",
            "scope_note": "No audible Dialogue sequence turns were found in the AV2 prompt.",
        }

    expected_dialogue = clean_text(" ".join(str(turn.get("text") or "") for turn in turns))
    whisper_bin = resolve_whisper_bin(config)
    if not whisper_bin:
        return {
            "status": "skipped_missing_binary",
            "input_modality": "audio_only",
            "scope_note": "Whisper CLI was not found. Set --whisper-bin or install whisper in PATH.",
        }

    result_dir = Path(runtime["result_dir"])
    output_dir = result_dir / "_tmp_whisper_av2_dialogue" / f"{sample['metric']}_{sample['id']}"
    model_dir = Path(config.get("model_dir") or Path(runtime["expert_asset_dir"]) / "whisper")
    model = str(config.get("model") or "tiny")
    device = str(config.get("device") or "cpu")
    overwrite = bool(config.get("overwrite", False))
    timeout_sec = int(config.get("timeout_sec") or 300)
    language = language_code(sample)

    payload = run_whisper_cli(
        whisper_bin=whisper_bin,
        audio_path=media.audio_path,
        output_dir=output_dir,
        model=model,
        model_dir=model_dir,
        device=device,
        language=language,
        overwrite=overwrite,
        timeout_sec=timeout_sec,
    )
    transcript = clean_text(str(payload.get("text") or ""))
    metrics = text_metrics(expected_dialogue, transcript)
    text_score = metrics.get("asr_text_match_score_100")
    turn_scores = turn_recall(turns, transcript)
    mean_turn_recall = turn_scores.get("mean_turn_text_recall_100")
    order_score = turn_scores.get("order_score_100")
    score_terms = [
        (0.50, text_score),
        (0.35, mean_turn_recall),
        (0.15, order_score),
    ]
    weighted = [(weight, float(value)) for weight, value in score_terms if value is not None]
    final_score = None
    if weighted:
        total_weight = sum(weight for weight, _ in weighted)
        final_score = round(sum(weight * value for weight, value in weighted) / total_weight, 4)
    bucket = asr_bucket(float(final_score)) if final_score is not None else None
    flags = dialogue_flags(
        text_score=float(text_score) if text_score is not None else None,
        mean_turn_recall=float(mean_turn_recall) if mean_turn_recall is not None else None,
        order_score=float(order_score) if order_score is not None else None,
        transcript=transcript,
        turn_rows=turn_scores["turns"],
    )

    return {
        "status": "ok",
        "input_modality": "audio_only",
        "scope_note": (
            "AV2 dialogue ASR proxy checks whether the requested spoken turns are recoverable "
            "from audio and roughly in order. It does not identify which visible person owns "
            "each voice, so it must be combined with active-speaker, diarization, and voice-binding evidence."
        ),
        "expected_dialogue": expected_dialogue,
        "expected_turns": turns,
        "transcript": transcript,
        "language": sample.get("language"),
        "prompt_family": sample.get("prompt_family"),
        "whisper_language": language,
        "whisper_model": model,
        "whisper_device": device,
        "whisper_output_dir": str(output_dir),
        "raw_whisper": {
            "text": payload.get("text"),
            "language": payload.get("language"),
            "segments": payload.get("segments", []),
        },
        "raw": {
            "full_dialogue": metrics,
            "turn_recall": turn_scores,
        },
        "normalized_100": {
            "av2_dialogue_asr_proxy_100": final_score,
            "full_dialogue_text_match_100": text_score,
            "mean_turn_text_recall_100": mean_turn_recall,
            "turn_order_score_100": order_score,
            "asr_bucket": bucket,
        },
        "diagnostics": {
            "flags": flags,
            "turn_count": len(turns),
        },
        "calibration": {
            "metric_role": "asr_auxiliary_not_final_voice_person_binding",
            "recommended_use": "use_with_qwen_active_speaker_diarization_and_future_voice_binding",
            "known_limitations": [
                "does_not_map_voice_to_visible_person",
                "does_not_diarize_speakers",
                "generated_short_clips_can_confuse_whisper",
            ],
        },
        "paper_report": {
            "av2_dialogue_asr_proxy_100": final_score,
            "av2_dialogue_asr_full_text_match_100": text_score,
            "av2_dialogue_asr_mean_turn_recall_100": mean_turn_recall,
            "av2_dialogue_asr_turn_order_score_100": order_score,
            "av2_dialogue_asr_bucket": bucket,
            "av2_dialogue_asr_flags": flags,
            "av2_dialogue_asr_recommended_use": "auxiliary_only_not_voice_binding",
        },
    }
