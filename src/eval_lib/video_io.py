from __future__ import annotations

import base64
import hashlib
import mimetypes
import os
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
    image_path: Path | None = None
    audio_sample_rate: int | None = None
    video_audio_stripped: bool = False

    @property
    def has_audio(self) -> bool:
        return self.audio_path is not None

    @property
    def has_video(self) -> bool:
        return self.video_path is not None

    @property
    def has_image(self) -> bool:
        return self.image_path is not None


def resolve_video_base_dir(video_dir: Path | None, video_root: Path, video_model_name: str) -> Path:
    if video_dir is not None:
        return video_dir
    return video_root / video_model_name


def resolve_video_path(video_base_dir: Path, sample: dict) -> Path:
    candidate_paths: list[Path] = []

    video_path = sample.get("video_path")
    if isinstance(video_path, str) and video_path.strip():
        declared_path = Path(video_path.strip())
        if declared_path.is_absolute():
            candidate_paths.append(declared_path)
        else:
            candidate_paths.append(video_base_dir / declared_path)

    video_name = sample.get("video_name")
    if isinstance(video_name, str) and video_name.strip():
        candidate_paths.append(video_base_dir / Path(video_name).name)

    fallback_stem = f"{sample['metric']}_{sample['id']}"
    candidate_paths.extend([video_base_dir / f"{fallback_stem}.mp4", video_base_dir / f"{fallback_stem}.MP4"])

    seen: set[Path] = set()
    for candidate in candidate_paths:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists():
            return candidate

    return candidate_paths[0]


def resolve_image_path(image_root: Path, sample: dict) -> Path | None:
    image_path = sample.get("image_path")
    if not isinstance(image_path, str) or not image_path.strip():
        return None
    declared_path = Path(image_path.strip())
    if declared_path.is_absolute():
        return declared_path if declared_path.exists() else None
    candidate = image_root / declared_path
    return candidate if candidate.exists() else None


def get_sample_input_modality(sample: dict) -> str:
    dimension = sample.get("dimension")
    if dimension in {"A", "AT"}:
        return "audio"
    if dimension in {"AV", "AVT"}:
        return "audio_video"
    return "video"


def extract_audio(video_path: Path, wav_path: Path, sr: int) -> Path:
    ensure_dir(wav_path.parent)
    tmp_path = wav_path.with_name(f".{wav_path.name}.{os.getpid()}.tmp.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-ac",
        "1",
        "-ar",
        str(sr),
        str(tmp_path),
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        tmp_path.replace(wav_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return wav_path


def prepare_audio_path(
    sample: dict,
    video_path: Path,
    tmp_audio_dir: Path,
    sr: int = DEFAULT_AUDIO_SR,
) -> Path:
    ensure_dir(tmp_audio_dir)
    video_key = hashlib.sha1(str(video_path.resolve()).encode("utf-8")).hexdigest()[:12]
    wav_path = tmp_audio_dir / f"{build_sample_key(sample['metric'], sample['id'])}_{video_key}_{sr}hz.wav"
    if wav_path.exists():
        return wav_path
    return extract_audio(video_path, wav_path, sr=sr)


def strip_video_audio(video_path: Path, muted_path: Path) -> Path:
    ensure_dir(muted_path.parent)
    tmp_path = muted_path.with_name(f".{muted_path.stem}.{os.getpid()}.tmp{muted_path.suffix}")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-c:v",
        "copy",
        "-an",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        tmp_path.replace(muted_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return muted_path


def prepare_muted_video_path(
    sample: dict,
    video_path: Path,
    tmp_video_dir: Path | None = None,
) -> Path:
    cache_dir = tmp_video_dir or Path(
        os.getenv("HAVA_MUTED_VIDEO_CACHE_DIR", "outputs/_media_cache/muted")
    )
    ensure_dir(cache_dir)
    stat = video_path.stat()
    cache_key = hashlib.sha1(
        f"{video_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
    ).hexdigest()[:16]
    muted_path = cache_dir / f"{build_sample_key(sample['metric'], sample['id'])}_{cache_key}_muted.mp4"
    if muted_path.exists():
        return muted_path
    return strip_video_audio(video_path, muted_path)


def prepare_sample_media(
    sample: dict,
    video_path: Path,
    tmp_audio_dir: Path | None,
    image_root: Path | None = None,
    tmp_video_dir: Path | None = None,
) -> PreparedMedia:
    modality = get_sample_input_modality(sample)
    image_path = resolve_image_path(image_root, sample) if image_root is not None else None
    if modality == "audio":
        if tmp_audio_dir is None:
            raise RuntimeError("tmp_audio_dir is required for audio-only evaluation.")
        audio_path = prepare_audio_path(sample, video_path, tmp_audio_dir, sr=DEFAULT_AUDIO_SR)
        return PreparedMedia(
            modality="audio",
            video_path=None,
            audio_path=audio_path,
            image_path=image_path,
            audio_sample_rate=DEFAULT_AUDIO_SR,
        )

    if modality == "audio_video":
        if tmp_audio_dir is None:
            raise RuntimeError("tmp_audio_dir is required for audio-video evaluation.")
        audio_path = prepare_audio_path(sample, video_path, tmp_audio_dir, sr=DEFAULT_AUDIO_SR)
        muted_video_path = prepare_muted_video_path(
            sample=sample,
            video_path=video_path,
            tmp_video_dir=tmp_video_dir,
        )
        return PreparedMedia(
            modality="audio_video",
            video_path=muted_video_path,
            audio_path=audio_path,
            image_path=image_path,
            audio_sample_rate=DEFAULT_AUDIO_SR,
            video_audio_stripped=True,
        )

    muted_video_path = prepare_muted_video_path(
        sample=sample,
        video_path=video_path,
        tmp_video_dir=tmp_video_dir,
    )
    return PreparedMedia(
        modality="video",
        video_path=muted_video_path,
        image_path=image_path,
        video_audio_stripped=True,
    )


def read_file_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def guess_mime_type(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    return mime_type or "application/octet-stream"
