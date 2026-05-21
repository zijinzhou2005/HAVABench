from __future__ import annotations

from collections.abc import Callable
from typing import Any

from eval_lib.experts.dnsmos import run_dnsmos
from eval_lib.scoring import mos_to_percent_100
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

    dnsmos_result = run_component(
        "dnsmos",
        lambda: {
            "status": "ok",
            "scores": run_dnsmos(media.audio_path),
        },
    )

    dnsmos_scores = dnsmos_result.get("scores", {}) if component_ok(dnsmos_result) else {}

    dnsmos_quality_100 = mos_to_percent_100(dnsmos_scores.get("p808_mos"))
    signal_100 = mos_to_percent_100(dnsmos_scores.get("mos_sig"))
    background_100 = mos_to_percent_100(dnsmos_scores.get("mos_bak"))
    overall_100 = mos_to_percent_100(dnsmos_scores.get("mos_ovr"))
    component_status = {
        "dnsmos": dnsmos_result.get("status"),
    }
    status = "ok" if component_ok(dnsmos_result) else "error"

    return {
        "status": status,
        "input_modality": "audio_only",
        "scope_note": (
            "DNSMOS is an objective audio-quality proxy for speech quality. It does "
            "not directly verify whether the generated speech says the requested "
            "text correctly."
        ),
        "component_status": component_status,
        "weights": {
            "final": {
                "dnsmos_quality_100": 1.0,
            },
            "aggregation_rule": "Use DNSMOS p808_mos as the auxiliary A1 expert diagnostic.",
        },
        "raw": {
            "dnsmos": dnsmos_result,
        },
        "normalized_100": {
            "dnsmos_quality_100": dnsmos_quality_100,
            "dnsmos_signal_100": signal_100,
            "dnsmos_background_100": background_100,
            "dnsmos_overall_100": overall_100,
            "final_score_100": dnsmos_quality_100,
        },
        "paper_report": {
            "dnsmos_quality_100": dnsmos_quality_100,
            "a_speech_naturalness_artifact_100": dnsmos_quality_100,
        },
    }
