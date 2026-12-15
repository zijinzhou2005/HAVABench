from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from eval_lib.common import DEFAULT_EXPERT_CACHE_DIR
from eval_lib.scoring import mos_to_percent_100
from eval_lib.video_io import PreparedMedia


DNSMOS_SR = 16000
DNSMOS_PERSONALIZED = False


def resolve_dnsmos_cache_dir(runtime: dict[str, Any] | None = None) -> Path:
    raw_cache_dir = None
    if isinstance(runtime, dict):
        config = runtime.get("dnsmos")
        if isinstance(config, dict):
            raw_cache_dir = config.get("cache_dir")
    cache_dir = Path(raw_cache_dir) if raw_cache_dir else DEFAULT_EXPERT_CACHE_DIR / "dnsmos"
    return cache_dir.expanduser().resolve()


def patch_torchmetrics_download_timeout(dnsmos_functional: Any) -> None:
    requests_module = getattr(dnsmos_functional, "requests", None)
    if requests_module is None or getattr(requests_module.get, "_hava_timeout_wrapped", False):
        return

    original_get = requests_module.get

    def get_with_timeout(url, *args, **kwargs):
        kwargs.setdefault("timeout", (15, 180))
        response = original_get(url, *args, **kwargs)
        response.raise_for_status()
        return response

    get_with_timeout._hava_timeout_wrapped = True
    requests_module.get = get_with_timeout


@lru_cache(maxsize=4)
def load_audio_runtime(cache_dir_raw: str):
    import numpy as np
    import soundfile as sf
    import torch
    import torchmetrics.functional.audio.dnsmos as dnsmos_functional
    from scipy.signal import resample_poly
    from torchmetrics.audio.dnsmos import DeepNoiseSuppressionMeanOpinionScore

    cache_dir = Path(cache_dir_raw).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dnsmos_functional.DNSMOS_DIR = str(cache_dir)
    patch_torchmetrics_download_timeout(dnsmos_functional)

    metric = DeepNoiseSuppressionMeanOpinionScore(
        fs=DNSMOS_SR,
        personalized=DNSMOS_PERSONALIZED,
    )
    return np, sf, torch, resample_poly, metric


def run_dnsmos(wav_path: Path, *, cache_dir: Path | str | None = None) -> dict:
    resolved_cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else resolve_dnsmos_cache_dir()
    np, sf, torch, resample_poly, dnsmos_metric = load_audio_runtime(str(resolved_cache_dir))
    wav_np, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)

    if wav_np.shape[1] > 1:
        wav_np = wav_np.mean(axis=1)
    else:
        wav_np = wav_np[:, 0]

    if sr != DNSMOS_SR:
        gcd = int(np.gcd(sr, DNSMOS_SR))
        wav_np = resample_poly(wav_np, DNSMOS_SR // gcd, sr // gcd).astype("float32")

    wav = torch.from_numpy(np.asarray(wav_np, dtype="float32"))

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
    raw = run_dnsmos(media.audio_path, cache_dir=resolve_dnsmos_cache_dir(runtime))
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
