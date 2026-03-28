from __future__ import annotations

import base64
import mimetypes
import subprocess
from dataclasses import dataclass
from pathlib import Path

from eval_lib.common import build_sample_key, ensure_dir


DEFAULT_AUDIO_SR = 16000


@dataclass(frozen=True)
class PreparedMedia:
    modality: str
    video_path: Path | None = None
    audio_path: Path | None = None
    audio_sample_rate: int | None = None


def resolve_video_base_dir(video_dir: Path | None, video_root: Path, video_model_name: str) -> Path:
    if video_dir is not None:
        return video_dir
    return video_root / video_model_name


def resolve_video_path(video_base_dir: Path, sample: dict) -> Path:
    candidate_names: list[str] = []

    video_name = sample.get("video_name")
    if isinstance(video_name, str) and video_name.strip():
        candidate_names.append(Path(video_name).name)

    fallback_stem = f"{sample['metric']}_{sample['id']}"
    candidate_names.extend([f"{fallback_stem}.mp4", f"{fallback_stem}.MP4"])

    seen: set[str] = set()
    for name in candidate_names:
        if name in seen:
            continue
        seen.add(name)
        candidate = video_base_dir / name
        if candidate.exists():
            return candidate

    return video_base_dir / candidate_names[0]


def get_sample_input_modality(sample: dict) -> str:
    if sample.get("dimension") == "A":
        return "audio"
    return "video"


def extract_audio(video_path: Path, wav_path: Path, sr: int) -> Path:
    ensure_dir(wav_path.parent)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-ac",
        "1",
        "-ar",
        str(sr),
        str(wav_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return wav_path


def prepare_audio_path(
    sample: dict,
    video_path: Path,
    tmp_audio_dir: Path,
    sr: int = DEFAULT_AUDIO_SR,
) -> Path:
    ensure_dir(tmp_audio_dir)
    wav_path = tmp_audio_dir / f"{build_sample_key(sample['metric'], sample['id'])}_{sr}hz.wav"
    if wav_path.exists():
        return wav_path
    return extract_audio(video_path, wav_path, sr=sr)


def prepare_sample_media(
    sample: dict,
    video_path: Path,
    tmp_audio_dir: Path | None,
) -> PreparedMedia:
    modality = get_sample_input_modality(sample)
    if modality == "audio":
        if tmp_audio_dir is None:
            raise RuntimeError("tmp_audio_dir is required for audio-only evaluation.")
        audio_path = prepare_audio_path(sample, video_path, tmp_audio_dir, sr=DEFAULT_AUDIO_SR)
        return PreparedMedia(
            modality="audio",
            video_path=None,
            audio_path=audio_path,
            audio_sample_rate=DEFAULT_AUDIO_SR,
        )

    return PreparedMedia(modality="video", video_path=video_path)


def read_file_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def guess_mime_type(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    return mime_type or "application/octet-stream"
