from __future__ import annotations

from collections.abc import Callable
from typing import Any

from eval_lib.experts.dnsmos import resolve_dnsmos_cache_dir, run_dnsmos
from eval_lib.experts.nisqa import run_nisqa_quality, run_nisqa_tts
from eval_lib.scoring import mos_to_percent_100, weighted_average_100
from eval_lib.video_io import PreparedMedia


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
    if media.audio_path is None:
        raise RuntimeError("A1 DNSMOS evaluation requires an extracted audio path.")

    nisqa_enabled = bool((runtime.get("nisqa") or {}).get("enabled"))
    dnsmos_cache_dir = resolve_dnsmos_cache_dir(runtime)
    dnsmos_result = run_component(
        "dnsmos",
        lambda: {
            "status": "ok",
            "cache_dir": str(dnsmos_cache_dir),
            "scores": run_dnsmos(media.audio_path, cache_dir=dnsmos_cache_dir),
        },
    )
    if nisqa_enabled:
        nisqa_quality_result = run_component(
            "nisqa_quality",
            lambda: run_nisqa_quality(sample, media, runtime),
        )
        nisqa_tts_result = run_component(
            "nisqa_tts",
            lambda: run_nisqa_tts(sample, media, runtime),
        )
    else:
        nisqa_quality_result = {
            "status": "skipped_disabled",
            "note": "Pass --run-nisqa to run NISQA and NISQA-TTS auxiliary A1 experts.",
        }
        nisqa_tts_result = {
            "status": "skipped_disabled",
            "note": "Pass --run-nisqa to run NISQA and NISQA-TTS auxiliary A1 experts.",
        }

    dnsmos_scores = dnsmos_result.get("scores", {}) if component_ok(dnsmos_result) else {}
    nisqa_quality_scores = (
        nisqa_quality_result.get("scores", {}) if component_ok(nisqa_quality_result) else {}
    )
    nisqa_tts_scores = nisqa_tts_result.get("scores", {}) if component_ok(nisqa_tts_result) else {}

    dnsmos_quality_100 = mos_to_percent_100(dnsmos_scores.get("p808_mos"))
    signal_100 = mos_to_percent_100(dnsmos_scores.get("mos_sig"))
    background_100 = mos_to_percent_100(dnsmos_scores.get("mos_bak"))
    overall_100 = mos_to_percent_100(dnsmos_scores.get("mos_ovr"))
    naturalness_100 = mos_to_percent_100(nisqa_tts_scores.get("naturalness"))
    noisiness_100 = mos_to_percent_100(nisqa_quality_scores.get("noisiness"))
    coloration_100 = mos_to_percent_100(nisqa_quality_scores.get("coloration"))
    discontinuity_100 = mos_to_percent_100(nisqa_quality_scores.get("discontinuity"))
    artifact_100 = weighted_average_100(
        {
            "discontinuity_100": discontinuity_100,
            "noisiness_100": noisiness_100,
            "coloration_100": coloration_100,
        },
        {
            "discontinuity_100": 0.40,
            "noisiness_100": 0.30,
            "coloration_100": 0.30,
        },
    )
    composite_score_100 = weighted_average_100(
        {
            "naturalness_100": naturalness_100,
            "artifact_100": artifact_100,
            "dnsmos_quality_100": dnsmos_quality_100,
        },
        {
            "naturalness_100": 0.50,
            "artifact_100": 0.35,
            "dnsmos_quality_100": 0.15,
        },
    )
    final_score_100 = composite_score_100 if composite_score_100 is not None else dnsmos_quality_100
    component_status = {
        "dnsmos": dnsmos_result.get("status"),
        "nisqa_quality": nisqa_quality_result.get("status"),
        "nisqa_tts": nisqa_tts_result.get("status"),
    }
    required_ok = component_ok(dnsmos_result)
    optional_errors = nisqa_enabled and (
        not component_ok(nisqa_quality_result) or not component_ok(nisqa_tts_result)
    )
    if not required_ok:
        status = "error"
    elif optional_errors:
        status = "partial_error"
    else:
        status = "ok"

    return {
        "status": status,
        "input_modality": "audio_only",
        "scope_note": (
            "DNSMOS is an objective audio-quality proxy for speech quality. It does "
            "not directly verify whether the generated speech says the requested "
            "text correctly. When --run-nisqa is enabled, NISQA-TTS and NISQA add "
            "naturalness and artifact-freeness diagnostics; they are still audio-only "
            "quality proxies, not ASR or semantic recall experts."
        ),
        "component_status": component_status,
        "weights": {
            "dns_only_fallback": {
                "dnsmos_quality_100": 1.0,
            },
            "nisqa_composite": {
                "naturalness_100": 0.50,
                "artifact_100": 0.35,
                "dnsmos_quality_100": 0.15,
            },
            "artifact_100": {
                "discontinuity_100": 0.40,
                "noisiness_100": 0.30,
                "coloration_100": 0.30,
            },
            "aggregation_rule": (
                "Use NISQA composite when NISQA is enabled and all required NISQA "
                "scores parse; otherwise fall back to DNSMOS p808_mos as the A1 "
                "auxiliary expert diagnostic."
            ),
        },
        "raw": {
            "dnsmos": dnsmos_result,
            "nisqa_quality": nisqa_quality_result,
            "nisqa_tts": nisqa_tts_result,
        },
        "normalized_100": {
            "nisqa_tts_naturalness_100": naturalness_100,
            "nisqa_noisiness_100": noisiness_100,
            "nisqa_coloration_100": coloration_100,
            "nisqa_discontinuity_100": discontinuity_100,
            "nisqa_artifact_freeness_100": artifact_100,
            "dnsmos_quality_100": dnsmos_quality_100,
            "dnsmos_signal_100": signal_100,
            "dnsmos_background_100": background_100,
            "dnsmos_overall_100": overall_100,
            "nisqa_composite_score_100": composite_score_100,
            "final_score_100": final_score_100,
        },
        "paper_report": {
            "nisqa_tts_naturalness_100": naturalness_100,
            "nisqa_artifact_freeness_100": artifact_100,
            "dnsmos_quality_100": dnsmos_quality_100,
            "a1_speech_naturalness_expert_100": final_score_100,
            "a_speech_naturalness_artifact_100": final_score_100,
        },
    }
