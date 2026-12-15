from __future__ import annotations

import base64
import hashlib
import subprocess
from pathlib import Path
from typing import Any


def run_ffmpeg(args: list[str], timeout_sec: int = 180) -> None:
    try:
        subprocess.run(args, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_sec)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(f"Media preparation failed: {detail[:1000]}") from exc


def prepare_compressed_video(
    video_path: Path,
    *,
    cache_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
    width: int = 640,
    fps: float = 6.0,
    include_audio: bool = False,
) -> Path:
    suffix = "av" if include_audio else "silent"
    # Include a digest of the full source path so different video models with the
    # same sample stem, e.g. magi/V1_001.mp4 and ovi/V1_001.mp4, never share a
    # compressed cache file during parallel Gemini judging.
    source_key = str(video_path.resolve())
    source_digest = hashlib.sha1(source_key.encode("utf-8")).hexdigest()[:12]
    out = cache_dir / f"{video_path.stem}_{source_digest}_{width}w_{fps:g}fps_{suffix}.mp4"
    if out.exists() and out.stat().st_mtime >= video_path.stat().st_mtime:
        return out
    cache_dir.mkdir(parents=True, exist_ok=True)
    args = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps:g},scale={width}:-2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "32",
        "-pix_fmt",
        "yuv420p",
    ]
    if include_audio:
        args.extend(["-c:a", "aac", "-ac", "1", "-ar", "16000", "-b:a", "48k"])
    else:
        args.append("-an")
    args.extend(["-movflags", "+faststart", str(out)])
    run_ffmpeg(args)
    return out


def inline_video_part(path: Path, *, fps: float) -> dict[str, Any]:
    return {
        "inline_data": {
            "mime_type": "video/mp4",
            "data": base64.b64encode(path.read_bytes()).decode("ascii"),
        },
        "video_metadata": {"fps": fps},
    }
