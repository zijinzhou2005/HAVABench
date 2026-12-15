from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from eval_lib.video_io import PreparedMedia


DEFAULT_SAMPLE_RATE = 16000
DEFAULT_MAX_DURATION_SEC = 20.0
DEFAULT_HOP_LENGTH = 256


def finite_round(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    if math.isnan(float(value)) or math.isinf(float(value)):
        return None
    return round(float(value), digits)


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def mean_or_none(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.mean(values))


def percentile_or_none(values: np.ndarray, percentile: float) -> float | None:
    if values.size == 0:
        return None
    return float(np.percentile(values, percentile))


def range_score(value: float | None, low: float, high: float, *, soft: float = 0.35) -> float:
    if value is None:
        return 0.0
    if low <= value <= high:
        return 100.0
    span = max(high - low, 1e-6)
    margin = span * soft
    if value < low:
        return clamp(100.0 * (1.0 - (low - value) / max(margin, 1e-6)))
    return clamp(100.0 * (1.0 - (value - high) / max(margin, 1e-6)))


def increasing_score(value: float | None, low: float, high: float) -> float:
    if value is None:
        return 0.0
    return clamp(100.0 * (value - low) / max(high - low, 1e-6))


def decreasing_score(value: float | None, low: float, high: float) -> float:
    if value is None:
        return 0.0
    return clamp(100.0 * (high - value) / max(high - low, 1e-6))


def weighted_mean(parts: list[tuple[float, float]]) -> float:
    total_weight = sum(weight for _, weight in parts)
    if total_weight <= 0:
        return 0.0
    return sum(value * weight for value, weight in parts) / total_weight


def load_audio(path: Path, *, sample_rate: int, max_duration_sec: float) -> tuple[np.ndarray, int, dict[str, Any]]:
    audio, sr = sf.read(str(path), always_2d=True)
    mono = audio.mean(axis=1).astype(np.float32)
    meta = {
        "source_sample_rate": int(sr),
        "source_samples": int(mono.size),
        "source_duration_sec": round(mono.size / sr, 4) if sr else None,
    }
    if mono.size == 0 or sr <= 0:
        return mono, int(sr), meta

    target_samples = int(max_duration_sec * sr) if max_duration_sec > 0 else 0
    if target_samples > 0 and mono.size > target_samples:
        mono = mono[:target_samples]
        meta["truncated_to_sec"] = max_duration_sec

    if sample_rate > 0 and sr != sample_rate:
        try:
            import librosa

            mono = librosa.resample(mono, orig_sr=sr, target_sr=sample_rate)
            sr = sample_rate
            meta["resampled_to"] = sample_rate
        except Exception:
            meta["resample_warning"] = "librosa_resample_failed"

    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    mono = mono - float(np.mean(mono))
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 1.0:
        mono = mono / peak
        meta["peak_normalized"] = True
    meta["analysis_sample_rate"] = int(sr)
    meta["analysis_samples"] = int(mono.size)
    meta["analysis_duration_sec"] = round(mono.size / sr, 4) if sr else None
    return mono, int(sr), meta


def expected_class(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "").lower()
    prompt = str(sample.get("prompt") or "").lower()
    if "human_age_voice" in family or "professional_voice" in family:
        return "spoken_voice"
    if "singing_voice" in family:
        return "singing_voice"
    if "instrument" in family:
        return "instrument_or_music"
    if "material_event" in family or "material_contrast" in family:
        return "material_event"
    if "animal_or_object" in family:
        if any(token in prompt for token in ("bark", "meow", "dog", "cat")):
            return "animal_vocal_or_object"
        return "object_event"
    return "unknown"


def target_phrase(sample: dict[str, Any]) -> str:
    prompt = " ".join(str(sample.get("prompt") or "").split())
    lowered = prompt.lower()
    markers = [
        "dominant audio source should be",
        "audio should contain",
        "the audio should contain",
        "audio should reveal",
        "the audio should reveal",
        "audio:",
    ]
    starts = [lowered.find(marker) for marker in markers if lowered.find(marker) >= 0]
    if not starts:
        return prompt[:220]
    start = min(starts)
    return prompt[start : start + 320]


def analyze_audio(y: np.ndarray, sr: int, *, hop_length: int) -> dict[str, Any]:
    if y.size == 0 or sr <= 0:
        return {"status": "empty_audio"}
    try:
        import librosa
    except Exception as exc:  # pragma: no cover - depends on local optional dependency.
        return {"status": "missing_librosa", "error": f"{type(exc).__name__}: {exc}"}

    frame_length = max(512, int(round(0.046 * sr)))
    hop_length = max(64, int(hop_length))
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    stft = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop_length, center=True))
    centroid = librosa.feature.spectral_centroid(S=stft, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=stft, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=stft, sr=sr, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(S=stft)[0]
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    onset_times = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        units="time",
        backtrack=False,
    )
    harmonic, percussive = librosa.effects.hpss(y)
    harmonic_energy = float(np.mean(harmonic * harmonic)) if harmonic.size else 0.0
    percussive_energy = float(np.mean(percussive * percussive)) if percussive.size else 0.0
    total_hp = harmonic_energy + percussive_energy + 1e-12

    rms_p95 = percentile_or_none(rms, 95) or 0.0
    rms_p20 = percentile_or_none(rms, 20) or 0.0
    active_threshold = max(rms_p20 + 0.02 * max(rms_p95 - rms_p20, 0.0), 0.08 * rms_p95)
    active_ratio = float(np.mean(rms >= active_threshold)) if rms.size else 0.0
    duration_sec = y.size / sr
    onset_rate = float(len(onset_times) / duration_sec) if duration_sec > 0 else 0.0
    onset_strength_mean = mean_or_none(onset_env) or 0.0
    onset_strength_p95 = percentile_or_none(onset_env, 95) or 0.0

    centroid_mean = mean_or_none(centroid)
    centroid_std = float(np.std(centroid)) if centroid.size else None
    centroid_stability = 100.0 - clamp((centroid_std or 0.0) / 35.0, 0.0, 100.0)
    flatness_mean = mean_or_none(flatness)
    zcr_mean = mean_or_none(zcr)
    harmonic_ratio = harmonic_energy / total_hp
    percussive_ratio = percussive_energy / total_hp
    crest_factor = float((np.max(np.abs(y)) + 1e-8) / (np.sqrt(np.mean(y * y)) + 1e-8))

    presence_score = weighted_mean(
        [
            (increasing_score(active_ratio, 0.05, 0.45), 0.55),
            (increasing_score(rms_p95, 0.003, 0.030), 0.30),
            (decreasing_score(float(np.mean(rms < max(active_threshold, 1e-6))) if rms.size else 1.0, 0.80, 0.98), 0.15),
        ]
    )
    speech_likeness = weighted_mean(
        [
            (range_score(zcr_mean, 0.025, 0.18), 0.25),
            (range_score(centroid_mean, 350.0, 4200.0), 0.25),
            (decreasing_score(flatness_mean, 0.12, 0.55), 0.20),
            (range_score(onset_rate, 0.4, 9.0), 0.15),
            (increasing_score(active_ratio, 0.12, 0.65), 0.15),
        ]
    )
    tonal_likeness = weighted_mean(
        [
            (increasing_score(harmonic_ratio, 0.35, 0.80), 0.35),
            (decreasing_score(flatness_mean, 0.08, 0.45), 0.25),
            (range_score(centroid_mean, 220.0, 5600.0), 0.20),
            (increasing_score(active_ratio, 0.08, 0.45), 0.20),
        ]
    )
    percussive_likeness = weighted_mean(
        [
            (increasing_score(percussive_ratio, 0.30, 0.75), 0.35),
            (range_score(onset_rate, 0.5, 10.0), 0.25),
            (increasing_score(crest_factor, 2.5, 12.0), 0.20),
            (increasing_score(onset_strength_p95, 0.2, 4.0), 0.20),
        ]
    )
    noise_likeness = weighted_mean(
        [
            (increasing_score(flatness_mean, 0.18, 0.60), 0.45),
            (increasing_score(centroid_mean, 3000.0, 7000.0), 0.25),
            (increasing_score(zcr_mean, 0.12, 0.35), 0.20),
            (decreasing_score(centroid_stability, 15.0, 70.0), 0.10),
        ]
    )

    return {
        "status": "ok",
        "duration_sec": round(duration_sec, 4),
        "rms_mean": finite_round(mean_or_none(rms)),
        "rms_p95": finite_round(rms_p95),
        "active_ratio": finite_round(active_ratio),
        "zcr_mean": finite_round(zcr_mean),
        "spectral_centroid_mean": finite_round(centroid_mean),
        "spectral_centroid_std": finite_round(centroid_std),
        "spectral_bandwidth_mean": finite_round(mean_or_none(bandwidth)),
        "spectral_rolloff_mean": finite_round(mean_or_none(rolloff)),
        "spectral_flatness_mean": finite_round(flatness_mean),
        "harmonic_ratio": finite_round(harmonic_ratio),
        "percussive_ratio": finite_round(percussive_ratio),
        "onset_count": int(len(onset_times)),
        "onset_rate_per_sec": finite_round(onset_rate),
        "onset_strength_mean": finite_round(onset_strength_mean),
        "onset_strength_p95": finite_round(onset_strength_p95),
        "crest_factor": finite_round(crest_factor),
        "centroid_stability_score_100": finite_round(centroid_stability),
        "presence_score_100": finite_round(presence_score),
        "speech_likeness_score_100": finite_round(speech_likeness),
        "tonal_likeness_score_100": finite_round(tonal_likeness),
        "percussive_likeness_score_100": finite_round(percussive_likeness),
        "noise_likeness_score_100": finite_round(noise_likeness),
    }


def score_expected_class(expected: str, analysis: dict[str, Any], *, prompt_no_speech: bool) -> tuple[float, list[str], str]:
    presence = float(analysis.get("presence_score_100") or 0.0)
    speech = float(analysis.get("speech_likeness_score_100") or 0.0)
    tonal = float(analysis.get("tonal_likeness_score_100") or 0.0)
    percussive = float(analysis.get("percussive_likeness_score_100") or 0.0)
    noise = float(analysis.get("noise_likeness_score_100") or 0.0)
    active_ratio = float(analysis.get("active_ratio") or 0.0)
    onset_rate = float(analysis.get("onset_rate_per_sec") or 0.0)
    flags: list[str] = []
    confidence = "medium"

    if presence < 25 or active_ratio < 0.04:
        flags.append("weak_or_missing_audio")
    if noise > 70:
        flags.append("noise_like_audio")
    target_acoustic_strength = max(tonal, percussive)
    speech_dominates_target = speech > target_acoustic_strength + 12.0 and target_acoustic_strength < 80.0
    weak_target_acoustic = target_acoustic_strength < 55.0
    if (
        prompt_no_speech
        and expected not in {"spoken_voice", "singing_voice"}
        and speech > 70.0
        and (speech_dominates_target or weak_target_acoustic)
    ):
        flags.append("possible_speech_leakage")

    non_speech = 100.0 - speech if prompt_no_speech else max(0.0, 100.0 - speech * 0.55)
    low_noise = 100.0 - noise

    if expected == "spoken_voice":
        score = weighted_mean(
            [
                (presence, 0.25),
                (speech, 0.50),
                (low_noise, 0.15),
                (100.0 - abs(tonal - speech) * 0.25, 0.10),
            ]
        )
    elif expected == "singing_voice":
        score = weighted_mean(
            [
                (presence, 0.25),
                (tonal, 0.40),
                (low_noise, 0.15),
                (100.0 - clamp(percussive - tonal, 0.0, 100.0), 0.10),
                (max(speech, tonal), 0.10),
            ]
        )
        confidence = "low"
    elif expected == "instrument_or_music":
        score = weighted_mean(
            [
                (presence, 0.25),
                (max(tonal, percussive), 0.35),
                (non_speech, 0.25),
                (low_noise, 0.15),
            ]
        )
    elif expected == "material_event":
        distinct_onsets = range_score(onset_rate, 0.3, 8.0)
        score = weighted_mean(
            [
                (presence, 0.20),
                (percussive, 0.40),
                (distinct_onsets, 0.15),
                (non_speech, 0.20),
                (low_noise, 0.05),
            ]
        )
    elif expected == "object_event":
        score = weighted_mean(
            [
                (presence, 0.25),
                (percussive, 0.35),
                (non_speech, 0.25),
                (low_noise, 0.15),
            ]
        )
    elif expected == "animal_vocal_or_object":
        score = weighted_mean(
            [
                (presence, 0.30),
                (max(tonal, percussive, 100.0 - noise), 0.35),
                (non_speech, 0.20),
                (low_noise, 0.15),
            ]
        )
        confidence = "low"
    else:
        score = weighted_mean([(presence, 0.45), (max(speech, tonal, percussive), 0.35), (low_noise, 0.20)])
        confidence = "low"

    if score >= 75 and not flags:
        confidence = "high" if confidence != "low" else "medium"
    if score < 45 or flags:
        confidence = "medium" if confidence == "high" else confidence
    return clamp(score), flags, confidence


def letter_grade(score: float) -> str:
    if score >= 75:
        return "A"
    if score >= 45:
        return "B"
    return "C"


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.audio_path is None:
        raise RuntimeError("A2 timbre acoustic proxy requires an extracted audio path.")

    config = runtime.get("a2_timbre_acoustic") if isinstance(runtime.get("a2_timbre_acoustic"), dict) else {}
    sample_rate = int(config.get("sample_rate") or DEFAULT_SAMPLE_RATE)
    max_duration_sec = float(config.get("max_duration_sec") or DEFAULT_MAX_DURATION_SEC)
    hop_length = int(config.get("hop_length") or DEFAULT_HOP_LENGTH)
    y, sr, meta = load_audio(media.audio_path, sample_rate=sample_rate, max_duration_sec=max_duration_sec)
    analysis = analyze_audio(y, sr, hop_length=hop_length)
    if analysis.get("status") != "ok":
        return {
            "status": "error",
            "reason": analysis.get("status"),
            "input_modality": "audio_only",
            "scope_note": "A2 acoustic timbre proxy could not analyze audio.",
            "raw": meta,
            "analysis": analysis,
        }

    expected = expected_class(sample)
    prompt = str(sample.get("prompt") or "")
    prompt_no_speech = "no spoken dialogue" in prompt.lower() or "no spoken words" in prompt.lower()
    score, flags, confidence = score_expected_class(expected, analysis, prompt_no_speech=prompt_no_speech)
    return {
        "status": "ok",
        "input_modality": "audio_only",
        "scope_note": (
            "Auxiliary A2 acoustic timbre/source proxy. It uses local signal features "
            "(activity, spectrum, harmonic/percussive balance, onset density, and noise-likeness) "
            "to screen missing audio, speech leakage, event-like sounds, and broad acoustic class. "
            "It is not a semantic CLAP/YAMNet/PANNs-style source classifier and cannot verify exact age, "
            "gender, instrument identity, animal species, or material subtype by itself."
        ),
        "target_phrase": target_phrase(sample),
        "expected_acoustic_class": expected,
        "prompt_no_spoken_words": prompt_no_speech,
        "a2_timbre_acoustic_proxy_100": finite_round(score),
        "a2_timbre_acoustic_grade": letter_grade(score),
        "confidence": confidence,
        "flags": flags,
        "raw": meta,
        "analysis": analysis,
        "component_scores": {
            "presence_score_100": analysis.get("presence_score_100"),
            "speech_likeness_score_100": analysis.get("speech_likeness_score_100"),
            "tonal_likeness_score_100": analysis.get("tonal_likeness_score_100"),
            "percussive_likeness_score_100": analysis.get("percussive_likeness_score_100"),
            "noise_likeness_score_100": analysis.get("noise_likeness_score_100"),
        },
    }
