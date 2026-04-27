from __future__ import annotations

from collections.abc import Callable
from typing import Any

from eval_lib.experts.dnsmos import run_dnsmos
from eval_lib.experts.nisqa import require_audio_path, run_nisqa_quality, run_nisqa_tts
from eval_lib.scoring import mos_to_percent_100, weighted_average_available_100
from eval_lib.video_io import PreparedMedia


ARTIFACT_WEIGHTS = {
    "discontinuity_100": 0.40,
    "noisiness_100": 0.30,
    "coloration_100": 0.30,
}

FINAL_WEIGHTS = {
    "naturalness_100": 0.50,
    "artifact_100": 0.35,
    "dnsmos_quality_100": 0.15,
}


def run_component(name: str, callback: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        result = callback()
    except Exception as exc:
        return {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    if not isinstance(result, dict):
        return {
            "status": "error",
            "error": f"{name} returned non-dict result: {type(result).__name__}",
        }
    result.setdefault("status", "ok")
    return result


def component_ok(result: dict[str, Any]) -> bool:
    return result.get("status") == "ok"


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    wav_path = require_audio_path(media)
    nisqa_tts = run_component("nisqa_tts", lambda: run_nisqa_tts(sample, media, runtime))
    nisqa_quality = run_component("nisqa_quality", lambda: run_nisqa_quality(sample, media, runtime))
    dnsmos_result = run_component(
        "dnsmos",
        lambda: {
            "status": "ok",
            "scores": run_dnsmos(wav_path),
        },
    )

    nisqa_tts_scores = nisqa_tts.get("scores", {}) if component_ok(nisqa_tts) else {}
    nisqa_quality_scores = nisqa_quality.get("scores", {}) if component_ok(nisqa_quality) else {}
    dnsmos_scores = dnsmos_result.get("scores", {}) if component_ok(dnsmos_result) else {}

    naturalness_100 = mos_to_percent_100(nisqa_tts_scores.get("naturalness"))
    noisiness_100 = mos_to_percent_100(nisqa_quality_scores.get("noisiness"))
    coloration_100 = mos_to_percent_100(nisqa_quality_scores.get("coloration"))
    discontinuity_100 = mos_to_percent_100(nisqa_quality_scores.get("discontinuity"))
    dnsmos_quality_100 = mos_to_percent_100(dnsmos_scores.get("p808_mos"))

    artifact_100 = weighted_average_available_100(
        {
            "discontinuity_100": discontinuity_100,
            "noisiness_100": noisiness_100,
            "coloration_100": coloration_100,
        },
        ARTIFACT_WEIGHTS,
    )
    final_score_100 = weighted_average_available_100(
        {
            "naturalness_100": naturalness_100,
            "artifact_100": artifact_100,
            "dnsmos_quality_100": dnsmos_quality_100,
        },
        FINAL_WEIGHTS,
    )
    component_status = {
        "nisqa_tts": nisqa_tts.get("status"),
        "nisqa_quality": nisqa_quality.get("status"),
        "dnsmos": dnsmos_result.get("status"),
    }
    if all(status == "ok" for status in component_status.values()):
        status = "ok"
    elif any(status == "ok" for status in component_status.values()):
        status = "partial_error"
    else:
        status = "error"

    return {
        "status": status,
        "input_modality": "audio_only",
        "scope_note": (
            "DNSMOS and NISQA are objective audio-quality proxies for naturalness, "
            "artifact cleanliness, and speech quality. They do not directly verify "
            "whether the generated speech says the requested text correctly."
        ),
        "component_status": component_status,
        "weights": {
            "artifact": ARTIFACT_WEIGHTS,
            "final": FINAL_WEIGHTS,
            "aggregation_rule": "Renormalize over available successful components.",
        },
        "raw": {
            "nisqa_tts": nisqa_tts,
            "nisqa_quality": nisqa_quality,
            "dnsmos": dnsmos_result,
        },
        "normalized_100": {
            "naturalness_100": naturalness_100,
            "noisiness_100": noisiness_100,
            "coloration_100": coloration_100,
            "discontinuity_100": discontinuity_100,
            "artifact_100": artifact_100,
            "dnsmos_quality_100": dnsmos_quality_100,
            "final_score_100": final_score_100,
        },
        "paper_report": {
            "nisqa_tts_naturalness_100": naturalness_100,
            "nisqa_artifact_freeness_100": artifact_100,
            "dnsmos_quality_100": dnsmos_quality_100,
            "a_speech_naturalness_artifact_100": final_score_100,
        },
    }
