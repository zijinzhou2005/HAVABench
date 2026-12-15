from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from eval_lib.video_io import PreparedMedia


DEFAULT_SAMPLE_RATE = 48000
DEFAULT_MAX_DURATION_SEC = 20.0


TARGET_PATTERNS = (
    re.compile(r"dominant audio source should be\s+(.*?);", re.IGNORECASE),
    re.compile(r"audio should contain\s+(.*?)[.;]", re.IGNORECASE),
    re.compile(r"the audio should contain\s+(.*?)[.;]", re.IGNORECASE),
    re.compile(r"audio:\s*natural\s+(.*?)(?:,|\\.)", re.IGNORECASE),
    re.compile(r"audio:\s*(.*?)(?:,|\\.)", re.IGNORECASE),
)


FAMILY_NEGATIVES: dict[str, list[str]] = {
    "human_age_voice_timbre": [
        "a generic adult speaking voice",
        "a child speaking voice",
        "an elderly male speaking voice",
        "a warm adult female speaking voice",
        "background noise without a clear voice",
        "instrumental music",
    ],
    "professional_voice_timbre": [
        "a generic casual speaking voice",
        "a formal newsreader voice",
        "a calm doctor voice",
        "a clear classroom teacher voice",
        "an energetic coach voice",
        "background noise without a clear voice",
    ],
    "singing_voice_timbre": [
        "spoken speech without singing",
        "a singing voice",
        "instrumental music without a voice",
        "background noise",
    ],
    "instrument_timbre": [
        "a piano",
        "an acoustic guitar",
        "a violin",
        "a flute",
        "a drum",
        "a human speaking voice",
        "background noise",
    ],
    "instrument_technique_timbre": [
        "a plucked string instrument",
        "a bowed string instrument",
        "a struck percussion instrument",
        "a blown wind instrument",
        "a human speaking voice",
        "background noise",
    ],
    "material_event_timbre": [
        "metal clinking",
        "glass tapping",
        "wood knocking",
        "paper rustling",
        "cloth rubbing",
        "a human speaking voice",
    ],
    "material_contrast_timbre": [
        "metal clinking",
        "glass tapping",
        "wood knocking",
        "paper rustling",
        "plastic tapping",
        "a human speaking voice",
    ],
    "animal_or_object_source_timbre": [
        "a dog barking",
        "a cat meowing",
        "a bird chirping",
        "a clock ticking",
        "a phone ringing",
        "a human speaking voice",
    ],
}

# Broad CLAP labels that are compatible with the requested target must not be
# treated as negatives. For example, an electric guitar is still a plucked
# string instrument, and a requested glass tap may match "glass tapping".
TARGET_COMPATIBILITY_PATTERNS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("child",), ("child",)),
    (("elderly",), ("elderly",)),
    (("female",), ("female",)),
    (("teenage",), ("teenage",)),
    (("newsreader",), ("newsreader",)),
    (("doctor",), ("doctor",)),
    (("teacher",), ("teacher",)),
    (("coach",), ("coach",)),
    (("singing", "sung", "humming", "operatic"), ("singing", "sung", "humming", "operatic")),
    (("piano",), ("piano", "struck percussion")),
    (("guitar",), ("guitar", "plucked string")),
    (("violin",), ("violin", "plucked string", "bowed string")),
    (("flute",), ("flute", "blown wind")),
    (("drum", "percussion", "rim click"), ("drum", "struck percussion")),
    (("glass",), ("glass",)),
    (("wood", "wooden"), ("wood", "wooden")),
    (("paper",), ("paper",)),
    (("metal", "stainless"), ("metal", "stainless")),
    (("plastic", "wrapper"), ("plastic", "wrapper")),
    (("cloth",), ("cloth",)),
    (("dog",), ("dog",)),
    (("cat",), ("cat",)),
    (("bird",), ("bird",)),
    (("clock",), ("clock",)),
    (("phone",), ("phone",)),
)


def finite_round(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    if math.isnan(float(value)) or math.isinf(float(value)):
        return None
    return round(float(value), digits)


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def clean_target(text: str) -> str:
    text = " ".join(text.strip().split())
    text = re.sub(r"^a realistic\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^realistic\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r";.*$", "", text).strip()
    text = text.rstrip(".")
    return text


def extract_target_text(sample: dict[str, Any]) -> str:
    tags = sample.get("tags")
    if isinstance(tags, dict):
        for key in ("target_timbre", "target_audio_source", "audio_source", "target_sound"):
            value = tags.get(key)
            if isinstance(value, str) and value.strip():
                return clean_target(value)
    prompt = str(sample.get("prompt") or "")
    for pattern in TARGET_PATTERNS:
        match = pattern.search(prompt)
        if match:
            return clean_target(match.group(1))
    return clean_target(prompt[:180])


def is_target_compatible_negative(target: str, candidate: str) -> bool:
    target_norm = " ".join(target.casefold().split())
    candidate_norm = " ".join(candidate.casefold().split())
    return any(
        any(marker in target_norm for marker in target_markers)
        and any(marker in candidate_norm for marker in candidate_markers)
        for target_markers, candidate_markers in TARGET_COMPATIBILITY_PATTERNS
    )


def candidate_texts(sample: dict[str, Any], target: str) -> list[str]:
    family = str(sample.get("prompt_family") or "")
    base = [
        f"a clear recording of {target}",
        f"the dominant sound is {target}",
    ]
    negatives = FAMILY_NEGATIVES.get(family, [])
    seen: set[str] = set()
    result: list[str] = []
    for item in base:
        item = " ".join(str(item).strip().split())
        if not item:
            continue
        norm = item.casefold()
        if norm in seen:
            continue
        seen.add(norm)
        result.append(item)
    for item in negatives:
        item = " ".join(str(item).strip().split())
        if not item or is_target_compatible_negative(target, item):
            continue
        norm = item.casefold()
        if norm in seen:
            continue
        seen.add(norm)
        result.append(item)
    return result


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
    if max_duration_sec > 0:
        max_samples = int(round(max_duration_sec * sr))
        if mono.size > max_samples:
            mono = mono[:max_samples]
            meta["truncated_to_sec"] = max_duration_sec
    if sample_rate > 0 and sr != sample_rate:
        try:
            import librosa

            mono = librosa.resample(mono, orig_sr=sr, target_sr=sample_rate)
            sr = sample_rate
            meta["resampled_to"] = sample_rate
        except Exception as exc:
            meta["resample_warning"] = f"{type(exc).__name__}: {exc}"
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 1.0:
        mono = mono / peak
        meta["peak_normalized"] = True
    meta["analysis_sample_rate"] = int(sr)
    meta["analysis_samples"] = int(mono.size)
    meta["analysis_duration_sec"] = round(mono.size / sr, 4) if sr else None
    return mono, int(sr), meta


@lru_cache(maxsize=2)
def load_clap(model_dir: str, device: str):
    from transformers import ClapModel, ClapProcessor

    processor = ClapProcessor.from_pretrained(model_dir, local_files_only=True)
    model = ClapModel.from_pretrained(model_dir, local_files_only=True)
    model.eval()
    model.to(device)
    return processor, model


def softmax(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64)
    values = values - float(np.max(values))
    exp = np.exp(values)
    return exp / max(float(np.sum(exp)), 1e-12)


def clap_score(
    *,
    audio: np.ndarray,
    sample_rate: int,
    texts: list[str],
    model_dir: Path,
    device: str,
) -> dict[str, Any]:
    import torch

    processor, model = load_clap(str(model_dir), device)
    inputs = processor(text=texts, audio=audio, sampling_rate=sample_rate, return_tensors="pt", padding=True)
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    logits = outputs.logits_per_audio[0].detach().float().cpu().numpy()
    probs = softmax(logits)
    target_indices = [0, 1] if len(texts) > 1 else [0]
    best_target_idx = max(target_indices, key=lambda idx: float(logits[idx]))
    negative_indices = [idx for idx in range(len(texts)) if idx not in target_indices]
    best_negative_idx = max(negative_indices, key=lambda idx: float(logits[idx])) if negative_indices else None
    best_negative_logit = float(logits[best_negative_idx]) if best_negative_idx is not None else float(logits[best_target_idx])
    target_logit = float(logits[best_target_idx])
    margin = target_logit - best_negative_logit
    target_prob = float(sum(float(probs[idx]) for idx in target_indices))
    margin_score = clamp(50.0 + 12.5 * margin)
    probability_score = clamp(100.0 * target_prob)
    rank = int(1 + sum(1 for value in logits if float(value) > target_logit))
    rank_score = clamp(100.0 * (len(texts) - rank) / max(len(texts) - 1, 1))
    score = 0.45 * probability_score + 0.35 * margin_score + 0.20 * rank_score
    return {
        "semantic_clap_score_100": finite_round(score),
        "target_probability_100": finite_round(probability_score),
        "target_margin": finite_round(margin),
        "target_margin_score_100": finite_round(margin_score),
        "target_rank": rank,
        "target_text_index": best_target_idx,
        "best_negative_index": best_negative_idx,
        "texts": texts,
        "logits": [finite_round(float(value), 6) for value in logits],
        "probabilities": [finite_round(float(value), 6) for value in probs],
    }


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.audio_path is None:
        raise RuntimeError("A2 semantic CLAP expert requires extracted audio input.")

    config = runtime.get("a2_timbre_clap") if isinstance(runtime.get("a2_timbre_clap"), dict) else {}
    enabled = bool(config.get("enabled", True))
    if not enabled:
        return {
            "status": "skipped_disabled",
            "input_modality": "audio_only",
            "scope_note": "A2 semantic CLAP route is disabled by runtime config.",
        }

    model_dir = Path(config.get("model_dir") or Path(runtime["expert_asset_dir"]) / "a2_clap")
    if not model_dir.exists():
        return {
            "status": "skipped_missing_model",
            "input_modality": "audio_only",
            "scope_note": (
                "A2 semantic CLAP route is registered but no local CLAP/AudioCLAP model directory is available. "
                "Provide a local HuggingFace-compatible CLAP model directory and set --a2-clap-model-dir."
            ),
            "config": {
                "model_dir": str(model_dir),
                "expected_files": ["config.json", "preprocessor_config.json or processor files", "model weights"],
            },
            "paper_report": {
                "a2_timbre_semantic_clap_status": "skipped_missing_model",
                "a2_timbre_semantic_clap_recommended_use": "provide_local_clap_or_keep_qwen_plus_acoustic_proxy",
            },
        }

    try:
        import transformers  # noqa: F401
    except Exception as exc:
        return {
            "status": "skipped_missing_dependency",
            "input_modality": "audio_only",
            "reason": f"{type(exc).__name__}: {exc}",
            "paper_report": {
                "a2_timbre_semantic_clap_status": "skipped_missing_dependency",
                "a2_timbre_semantic_clap_recommended_use": "install_transformers_with_clap_support",
            },
        }

    sample_rate = int(config.get("sample_rate") or DEFAULT_SAMPLE_RATE)
    max_duration_sec = float(config.get("max_duration_sec") or DEFAULT_MAX_DURATION_SEC)
    device = str(config.get("device") or "cpu")
    target = extract_target_text(sample)
    texts = candidate_texts(sample, target)
    audio, sr, audio_meta = load_audio(media.audio_path, sample_rate=sample_rate, max_duration_sec=max_duration_sec)
    if audio.size == 0 or sr <= 0:
        return {
            "status": "error",
            "reason": "empty_audio",
            "input_modality": "audio_only",
            "raw": {"audio": audio_meta},
        }

    try:
        scored = clap_score(audio=audio, sample_rate=sr, texts=texts, model_dir=model_dir, device=device)
    except Exception as exc:
        return {
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
            "input_modality": "audio_only",
            "config": {
                "model_dir": str(model_dir),
                "device": device,
                "sample_rate": sample_rate,
                "max_duration_sec": max_duration_sec,
            },
            "raw": {"audio": audio_meta, "target_text": target, "candidate_texts": texts},
        }

    score = scored.get("semantic_clap_score_100")
    flags: list[str] = []
    if isinstance(score, (int, float)) and float(score) < 45:
        flags.append("low_target_audio_text_similarity")
    if scored.get("target_rank") not in (1, 2):
        flags.append("target_not_top_ranked")

    return {
        "status": "ok",
        "input_modality": "audio_only",
        "scope_note": (
            "Optional A2 semantic audio-text/timbre expert using a local CLAP-compatible model. "
            "It compares the generated audio against the target timbre/source phrase and family negatives. "
            "Use as semantic auxiliary evidence next to strict Qwen and the acoustic proxy; calibration is required before final reporting."
        ),
        "model": {
            "type": "transformers.ClapModel",
            "model_dir": str(model_dir),
            "device": device,
            "local_files_only": True,
        },
        "config": {
            "sample_rate": sr,
            "max_duration_sec": max_duration_sec,
            "target_text": target,
        },
        "normalized_100": {
            "a2_timbre_semantic_clap_100": score,
            "target_probability_100": scored.get("target_probability_100"),
            "target_margin_score_100": scored.get("target_margin_score_100"),
        },
        "diagnostics": {
            "flags": flags,
            "target_rank": scored.get("target_rank"),
            "target_margin": scored.get("target_margin"),
            "candidate_texts": texts,
        },
        "raw": {
            "audio": audio_meta,
            "clap": scored,
        },
        "calibration": {
            "metric_role": "semantic_audio_text_auxiliary_not_final_a2_score",
            "recommended_use": "candidate_semantic_expert_after_local_model_is_provided",
            "known_limitations": [
                "depends_on_prompt_text_candidate_quality",
                "requires_calibration_against_gemini_or_manual_labels",
                "may_not_separate_fine_age_gender_or_material_subtypes_without task-specific labels",
            ],
        },
        "paper_report": {
            "a2_timbre_semantic_clap_100": score,
            "a2_timbre_semantic_clap_target_probability_100": scored.get("target_probability_100"),
            "a2_timbre_semantic_clap_target_rank": scored.get("target_rank"),
            "a2_timbre_semantic_clap_flags": flags,
            "a2_timbre_semantic_clap_recommended_use": "semantic_auxiliary_after_calibration",
        },
    }
