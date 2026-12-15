from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from eval_lib.experts.a2_timbre_semantic_clap import (
    DEFAULT_MAX_DURATION_SEC,
    DEFAULT_SAMPLE_RATE,
    clap_score,
    finite_round,
    load_audio,
)
from eval_lib.video_io import PreparedMedia


FAMILY_TARGETS: dict[str, str] = {
    "percussive_hand_actions": "three repeated impact sounds from the requested contact source",
    "instrument_action_sync": "three small instrument notes or percussive audio attacks",
    "mechanical_object_sync": "small latch opening and closing click sounds",
    "dance_rhythm_sync": "four rhythmic footstep contact beats",
    "object_contact_sync": "the requested visible object-contact impact sound",
    "continuous_action_sound": "a continuous scraping sound that starts, sustains, and stops",
    "multi_event_sound_chain": "two chops, a pan sizzle, a lid clack, and one spoon stir",
    "offscreen_sound_reaction": "an offscreen phone vibration and one short notification beep",
}

FAMILY_NEGATIVES: dict[str, list[str]] = {
    "percussive_hand_actions": [
        "footsteps on a beat",
        "a phone notification beep",
        "continuous scraping noise",
        "background music without impact sounds",
        "human speech",
    ],
    "instrument_action_sync": [
        "hand claps",
        "mechanical latch clicks",
        "a phone notification beep",
        "room tone without instrument attacks",
        "human speech",
    ],
    "mechanical_object_sync": [
        "hand claps",
        "footstep beats",
        "continuous scraping noise",
        "a musical instrument phrase",
        "human speech",
    ],
    "dance_rhythm_sync": [
        "hand claps",
        "metal latch clicks",
        "a phone notification beep",
        "continuous scraping noise",
        "human speech",
    ],
    "object_contact_sync": [
        "hand claps",
        "footstep beats",
        "phone vibration and beep",
        "continuous scraping noise",
        "human speech",
    ],
    "continuous_action_sound": [
        "short hand claps",
        "single latch clicks",
        "footstep beats",
        "a phone notification beep",
        "human speech",
    ],
    "multi_event_sound_chain": [
        "only room tone",
        "only hand claps",
        "a phone vibration and beep",
        "continuous scraping noise",
        "human speech",
    ],
    "offscreen_sound_reaction": [
        "hand claps",
        "footstep beats",
        "kitchen chopping and sizzling",
        "continuous scraping noise",
        "human speech",
    ],
}

GENERIC_NEGATIVES = [
    "background room tone without the requested event",
    "unrelated music",
    "human speech or dialogue",
    "generic noise not tied to the requested action",
]


def clean_text(text: str) -> str:
    text = " ".join(text.strip().split())
    text = text.rstrip(".")
    return text


def audio_clause(prompt: str) -> str:
    match = re.search(r"\bAudio:\s*(.*?)(?:\.\s*$|\.$)", prompt, flags=re.IGNORECASE)
    if not match:
        return ""
    clause = clean_text(match.group(1))
    generic = "scene sound with action onsets aligned to visible motion and no required speech"
    return "" if clause.casefold() == generic.casefold() else clause


def extract_event_target_text(sample: dict[str, Any]) -> str:
    tags = sample.get("tags")
    if isinstance(tags, dict):
        for key in ("target_sound", "target_audio_event", "audio_event", "target_audio_source"):
            value = tags.get(key)
            if isinstance(value, str) and value.strip():
                return clean_text(value)

    prompt = str(sample.get("prompt") or "")
    clause = audio_clause(prompt)
    if clause:
        return clause

    family = str(sample.get("prompt_family") or "")
    if family in FAMILY_TARGETS:
        return FAMILY_TARGETS[family]

    for pattern in (
        r"the\s+(.{3,80}?sound)\s+should",
        r"(.{3,80}?sound)\s+should",
        r"(.{3,80}?beep)\s+occur",
    ):
        match = re.search(pattern, prompt, flags=re.IGNORECASE)
        if match:
            return clean_text(match.group(1))
    return clean_text(prompt[:180])


def candidate_texts(sample: dict[str, Any], target: str) -> list[str]:
    family = str(sample.get("prompt_family") or "")
    base = [
        f"a clear recording of {target}",
        f"the dominant audio events are {target}",
    ]
    negatives = FAMILY_NEGATIVES.get(family, []) + GENERIC_NEGATIVES
    result: list[str] = []
    seen: set[str] = set()
    for item in base + negatives:
        text = clean_text(str(item))
        norm = text.casefold()
        if not text or norm in seen:
            continue
        seen.add(norm)
        result.append(text)
    return result


def resolve_model_dir(config: dict[str, Any], runtime: dict[str, Any]) -> Path:
    explicit = config.get("model_dir")
    if explicit:
        return Path(explicit)
    expert_asset_dir = Path(runtime["expert_asset_dir"])
    candidates = [
        expert_asset_dir / "av3_event_clap",
        expert_asset_dir / "a2_clap",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.audio_path is None:
        raise RuntimeError("AV3 semantic event CLAP expert requires extracted audio input.")

    config = runtime.get("av3_event_clap") if isinstance(runtime.get("av3_event_clap"), dict) else {}
    enabled = bool(config.get("enabled", True))
    if not enabled:
        return {
            "status": "skipped_disabled",
            "input_modality": "audio_only",
            "scope_note": "AV3 semantic event CLAP route is disabled by runtime config.",
        }

    model_dir = resolve_model_dir(config, runtime)
    if not model_dir.exists():
        return {
            "status": "skipped_missing_model",
            "input_modality": "audio_only",
            "scope_note": (
                "AV3 semantic event CLAP route is registered but no local CLAP/AudioCLAP model directory is available. "
                "Provide a local HuggingFace-compatible CLAP model directory under expert assets or set --av3-event-clap-model-dir."
            ),
            "config": {
                "model_dir": str(model_dir),
                "fallback_model_dirs": [
                    str(Path(runtime["expert_asset_dir"]) / "av3_event_clap"),
                    str(Path(runtime["expert_asset_dir"]) / "a2_clap"),
                ],
                "expected_files": ["config.json", "preprocessor_config.json or processor files", "model weights"],
            },
            "paper_report": {
                "av3_event_semantic_clap_status": "skipped_missing_model",
                "av3_event_semantic_clap_recommended_use": "provide_local_clap_or_keep_qwen_plus_onset_proxy",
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
                "av3_event_semantic_clap_status": "skipped_missing_dependency",
                "av3_event_semantic_clap_recommended_use": "install_transformers_with_clap_support",
            },
        }

    sample_rate = int(config.get("sample_rate") or DEFAULT_SAMPLE_RATE)
    max_duration_sec = float(config.get("max_duration_sec") or DEFAULT_MAX_DURATION_SEC)
    device = str(config.get("device") or "cpu")
    target = extract_event_target_text(sample)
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
        flags.append("low_target_event_audio_similarity")
    if scored.get("target_rank") not in (1, 2):
        flags.append("target_event_not_top_ranked")

    return {
        "status": "ok",
        "input_modality": "audio_only",
        "scope_note": (
            "Optional AV3 semantic audio-event expert using a local CLAP-compatible model. "
            "It checks whether the generated audio resembles the requested event/source class. "
            "It does not inspect video timing; combine it with av3_action_sync_proxy and Qwen/Gemini semantic judging."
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
            "av3_event_semantic_clap_100": score,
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
            "metric_role": "semantic_audio_event_auxiliary_not_final_av3_score",
            "recommended_use": "candidate_semantic_event_expert_after_local_model_is_provided",
            "known_limitations": [
                "audio_only_no_visual_timing_or_source_localization",
                "depends_on_prompt_text_candidate_quality",
                "requires_calibration_against_qwen_gemini_or_manual_labels",
            ],
        },
        "paper_report": {
            "av3_event_semantic_clap_100": score,
            "av3_event_semantic_clap_target_probability_100": scored.get("target_probability_100"),
            "av3_event_semantic_clap_target_rank": scored.get("target_rank"),
            "av3_event_semantic_clap_flags": flags,
            "av3_event_semantic_clap_target_text": target,
            "av3_event_semantic_clap_recommended_use": "semantic_audio_event_auxiliary_after_calibration",
        },
    }
