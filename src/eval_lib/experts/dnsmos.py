from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from eval_lib.scoring import mos_to_percent_100
from eval_lib.video_io import PreparedMedia


DNSMOS_SR = 16000
DNSMOS_PERSONALIZED = False


@lru_cache(maxsize=1)
def load_audio_runtime():
    import torch
    import torchaudio
    from torchmetrics.audio.dnsmos import DeepNoiseSuppressionMeanOpinionScore

    metric = DeepNoiseSuppressionMeanOpinionScore(
        fs=DNSMOS_SR,
        personalized=DNSMOS_PERSONALIZED,
    )
    return torch, torchaudio, metric


def run_dnsmos(wav_path: Path) -> dict:
    torch, torchaudio, dnsmos_metric = load_audio_runtime()
    wav, sr = torchaudio.load(str(wav_path))

    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    if sr != DNSMOS_SR:
        wav = torchaudio.functional.resample(wav, sr, DNSMOS_SR)

    wav = wav.squeeze(0)

    with torch.no_grad():
        score = dnsmos_metric(wav)

    return {
        "p808_mos": float(score[0]),
        "mos_sig": float(score[1]),
        "mos_bak": float(score[2]),
        "mos_ovr": float(score[3]),
    }


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.audio_path is None:
        raise RuntimeError("DNSMOS evaluation requires an extracted audio path.")
    raw = run_dnsmos(media.audio_path)
    return {
        "status": "ok",
        "raw": raw,
        "normalized_100": {
            "p808_mos_100": mos_to_percent_100(raw.get("p808_mos")),
            "mos_sig_100": mos_to_percent_100(raw.get("mos_sig")),
            "mos_bak_100": mos_to_percent_100(raw.get("mos_bak")),
            "mos_ovr_100": mos_to_percent_100(raw.get("mos_ovr")),
        },
    }
