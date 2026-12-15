from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from eval_lib.experts.av2_active_speaker_proxy import extract_expected_turns
from eval_lib.video_io import PreparedMedia


DEFAULT_MIN_SPEAKERS = 1
DEFAULT_MAX_SPEAKERS = 4


def finite_round(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    if math.isnan(float(value)) or math.isinf(float(value)):
        return None
    return round(float(value), digits)


def resolve_pipeline_dir(config: dict[str, Any], runtime: dict) -> Path:
    raw = config.get("pipeline_dir")
    if raw:
        return Path(str(raw))
    return Path(runtime["expert_asset_dir"]) / "av2_diarization"


def load_pipeline(pipeline_dir: Path, device: str):
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(str(pipeline_dir))
    if device and device != "cpu":
        try:
            import torch

            pipeline.to(torch.device(device))
        except Exception:
            pass
    return pipeline


def annotation_to_segments(annotation: Any) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        start = float(getattr(turn, "start", 0.0))
        end = float(getattr(turn, "end", start))
        if end <= start:
            continue
        segments.append(
            {
                "start": finite_round(start, 4),
                "end": finite_round(end, 4),
                "duration": finite_round(end - start, 4),
                "speaker": str(speaker),
            }
        )
    segments.sort(key=lambda item: (float(item["start"]), float(item["end"])))
    return segments


def summarize_segments(segments: list[dict[str, Any]]) -> dict[str, Any]:
    speakers = sorted({str(row["speaker"]) for row in segments})
    total_speech = sum(float(row.get("duration") or 0.0) for row in segments)
    overlaps = 0
    for prev, curr in zip(segments, segments[1:]):
        if float(curr["start"]) < float(prev["end"]):
            overlaps += 1
    speaker_durations = {
        speaker: finite_round(
            sum(float(row.get("duration") or 0.0) for row in segments if row.get("speaker") == speaker),
            4,
        )
        for speaker in speakers
    }
    return {
        "speaker_count": len(speakers),
        "segment_count": len(segments),
        "total_speech_duration_sec": finite_round(total_speech, 4),
        "overlap_pair_count": overlaps,
        "speaker_durations_sec": speaker_durations,
    }


def score_against_expected(sample: dict[str, Any], segments: list[dict[str, Any]]) -> dict[str, Any]:
    expected_turns = extract_expected_turns(sample)
    summary = summarize_segments(segments)
    expected_turn_count = len(expected_turns)
    observed_turn_count = int(summary["segment_count"])
    expected_speaker_labels = {turn.get("normalized_label") for turn in expected_turns if turn.get("normalized_label")}
    expected_speaker_count = len(expected_speaker_labels) if expected_speaker_labels else None
    observed_speaker_count = int(summary["speaker_count"])
    flags: list[str] = []

    turn_score = 100.0
    if expected_turn_count:
        turn_diff = abs(observed_turn_count - expected_turn_count)
        turn_score = max(0.0, 100.0 - 25.0 * turn_diff)
        if turn_diff:
            flags.append("diarized_turn_count_mismatch")
    else:
        turn_score = 50.0

    speaker_score = 100.0
    if expected_speaker_count is not None:
        speaker_diff = abs(observed_speaker_count - expected_speaker_count)
        speaker_score = max(0.0, 100.0 - 35.0 * speaker_diff)
        if speaker_diff:
            flags.append("diarized_speaker_count_mismatch")
    else:
        speaker_score = 50.0

    overlap_score = 100.0
    if int(summary["overlap_pair_count"]) > 0:
        overlap_score = max(0.0, 100.0 - 20.0 * int(summary["overlap_pair_count"]))
        flags.append("overlapping_speaker_segments")

    if observed_turn_count == 0:
        flags.append("no_diarized_speech_segments")

    score = 0.45 * turn_score + 0.40 * speaker_score + 0.15 * overlap_score
    return {
        "expected_turn_count": expected_turn_count,
        "expected_speaker_count": expected_speaker_count,
        "observed_turn_count": observed_turn_count,
        "observed_speaker_count": observed_speaker_count,
        "turn_count_score_100": finite_round(turn_score),
        "speaker_count_score_100": finite_round(speaker_score),
        "overlap_score_100": finite_round(overlap_score),
        "av2_diarization_proxy_100": finite_round(score),
        "flags": flags,
    }


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.audio_path is None:
        raise RuntimeError("AV2 diarization expert requires extracted audio input.")

    config = runtime.get("av2_diarization") if isinstance(runtime.get("av2_diarization"), dict) else {}
    enabled = bool(config.get("enabled", True))
    if not enabled:
        return {
            "status": "skipped_disabled",
            "input_modality": "audio_only",
            "scope_note": "AV2 optional diarization route is disabled by runtime config.",
        }

    try:
        import pyannote.audio  # noqa: F401
    except Exception as exc:
        return {
            "status": "skipped_missing_dependency",
            "input_modality": "audio_only",
            "scope_note": (
                "AV2 optional diarization route requires pyannote.audio or an equivalent local diarization stack. "
                "Install the dependency and provide a local pipeline directory before using this route."
            ),
            "reason": f"{type(exc).__name__}: {exc}",
            "paper_report": {
                "av2_diarization_status": "skipped_missing_dependency",
                "av2_diarization_recommended_use": "install_local_diarization_stack_or_keep_qwen_active_proxy",
            },
        }

    pipeline_dir = resolve_pipeline_dir(config, runtime)
    if not pipeline_dir.exists():
        return {
            "status": "skipped_missing_model",
            "input_modality": "audio_only",
            "scope_note": (
                "AV2 optional diarization route is registered but no local diarization pipeline directory is available. "
                "Provide a local pyannote-compatible pipeline directory and set --av2-diarization-pipeline-dir."
            ),
            "config": {
                "pipeline_dir": str(pipeline_dir),
            },
            "paper_report": {
                "av2_diarization_status": "skipped_missing_model",
                "av2_diarization_recommended_use": "provide_local_diarization_pipeline",
            },
        }

    device = str(config.get("device") or "cpu")
    min_speakers = int(config.get("min_speakers") or DEFAULT_MIN_SPEAKERS)
    max_speakers = int(config.get("max_speakers") or DEFAULT_MAX_SPEAKERS)
    try:
        pipeline = load_pipeline(pipeline_dir, device)
        annotation = pipeline(str(media.audio_path), min_speakers=min_speakers, max_speakers=max_speakers)
        segments = annotation_to_segments(annotation)
    except Exception as exc:
        return {
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
            "input_modality": "audio_only",
            "config": {
                "pipeline_dir": str(pipeline_dir),
                "device": device,
                "min_speakers": min_speakers,
                "max_speakers": max_speakers,
            },
        }

    segment_summary = summarize_segments(segments)
    score = score_against_expected(sample, segments)
    flags = list(score.get("flags") or [])
    return {
        "status": "ok",
        "input_modality": "audio_only",
        "scope_note": (
            "Optional AV2 diarization route. It estimates speaker segments from audio and compares coarse speaker/turn counts "
            "against the prompt. It does not identify which visible person owns each voice, so it is not final voice-person binding."
        ),
        "model": {
            "type": "pyannote.audio.Pipeline",
            "pipeline_dir": str(pipeline_dir),
            "device": device,
        },
        "config": {
            "min_speakers": min_speakers,
            "max_speakers": max_speakers,
        },
        "raw": {
            "segments": segments,
            "summary": segment_summary,
        },
        "normalized_100": {
            "av2_diarization_proxy_100": score.get("av2_diarization_proxy_100"),
            "turn_count_score_100": score.get("turn_count_score_100"),
            "speaker_count_score_100": score.get("speaker_count_score_100"),
            "overlap_score_100": score.get("overlap_score_100"),
        },
        "diagnostics": {
            "flags": flags,
            "expected_turn_count": score.get("expected_turn_count"),
            "expected_speaker_count": score.get("expected_speaker_count"),
            "observed_turn_count": score.get("observed_turn_count"),
            "observed_speaker_count": score.get("observed_speaker_count"),
        },
        "calibration": {
            "metric_role": "diarization_auxiliary_not_final_voice_person_binding",
            "recommended_use": "use_with_active_speaker_proxy_qwen_and_future_voice_binding",
            "known_limitations": [
                "does_not_map_speaker_labels_to_visible_people",
                "does_not_verify_exact_spoken_text",
                "requires calibration for short generated clips",
            ],
        },
        "paper_report": {
            "av2_diarization_proxy_100": score.get("av2_diarization_proxy_100"),
            "av2_diarization_speaker_count": score.get("observed_speaker_count"),
            "av2_diarization_turn_count": score.get("observed_turn_count"),
            "av2_diarization_flags": flags,
            "av2_diarization_recommended_use": "auxiliary_only_not_voice_binding",
        },
    }
