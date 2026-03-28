from __future__ import annotations

from eval_lib.experts.dnsmos import run_dnsmos
from eval_lib.experts.nisqa import require_audio_path, run_nisqa_quality, run_nisqa_tts
from eval_lib.scoring import mos_to_percent_100, weighted_average_100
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


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    wav_path = require_audio_path(media)
    nisqa_tts = run_nisqa_tts(sample, media, runtime)
    nisqa_quality = run_nisqa_quality(sample, media, runtime)
    dnsmos = run_dnsmos(wav_path)

    naturalness_100 = mos_to_percent_100(nisqa_tts["scores"].get("naturalness"))
    noisiness_100 = mos_to_percent_100(nisqa_quality["scores"].get("noisiness"))
    coloration_100 = mos_to_percent_100(nisqa_quality["scores"].get("coloration"))
    discontinuity_100 = mos_to_percent_100(nisqa_quality["scores"].get("discontinuity"))
    dnsmos_quality_100 = mos_to_percent_100(dnsmos.get("p808_mos"))

    artifact_100 = weighted_average_100(
        {
            "discontinuity_100": discontinuity_100,
            "noisiness_100": noisiness_100,
            "coloration_100": coloration_100,
        },
        ARTIFACT_WEIGHTS,
    )
    final_score_100 = weighted_average_100(
        {
            "naturalness_100": naturalness_100,
            "artifact_100": artifact_100,
            "dnsmos_quality_100": dnsmos_quality_100,
        },
        FINAL_WEIGHTS,
    )

    return {
        "status": "ok",
        "input_modality": "audio_only",
        "weights": {
            "artifact": ARTIFACT_WEIGHTS,
            "final": FINAL_WEIGHTS,
        },
        "raw": {
            "nisqa_tts": nisqa_tts,
            "nisqa_quality": nisqa_quality,
            "dnsmos": dnsmos,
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
