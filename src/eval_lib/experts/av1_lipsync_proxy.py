from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf

from eval_lib.video_io import PreparedMedia


DEFAULT_SAMPLE_FRAMES = 48
DEFAULT_RESIZE_WIDTH = 320
DEFAULT_AUDIO_WINDOW_SEC = 0.12
DEFAULT_MAX_LAG_SEC = 0.45


def frame_indices(total_frames: int, requested: int) -> list[int]:
    if total_frames <= 0:
        return []
    count = min(total_frames, max(1, requested))
    return sorted({int(round(value)) for value in np.linspace(0, total_frames - 1, count)})


def resize_rgb(frame: np.ndarray, resize_width: int) -> np.ndarray:
    if resize_width <= 0 or frame.shape[1] <= resize_width:
        return frame
    scale = resize_width / frame.shape[1]
    resized_height = max(1, int(frame.shape[0] * scale))
    return cv2.resize(frame, (resize_width, resized_height), interpolation=cv2.INTER_AREA)


def read_sampled_frames(video_path: Path, *, sample_frames: int, resize_width: int) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    indices = frame_indices(total_frames, sample_frames)
    frames: list[np.ndarray] = []
    times: list[float] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(resize_rgb(frame, resize_width))
        times.append(float(idx / fps) if fps > 0 else float(len(times)))
    cap.release()
    return frames, times, {
        "fps": round(fps, 4),
        "reported_frame_count": total_frames,
        "width": width,
        "height": height,
        "duration_sec": round(total_frames / fps, 4) if fps > 0 else None,
        "sampled_frames": len(frames),
        "sampled_frame_indices": indices,
    }


def finite_round(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    if math.isnan(float(value)) or math.isinf(float(value)):
        return None
    return round(float(value), digits)


def normalize_series(values: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo = float(np.percentile(arr, 5))
    hi = float(np.percentile(arr, 95))
    if hi <= lo + 1e-8:
        return np.zeros_like(arr)
    arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return arr


def activity_ratio(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    threshold = max(0.12, float(np.percentile(values, 65)) * 0.55)
    return float(np.mean(values >= threshold))


def largest_face(cascade: cv2.CascadeClassifier, gray: np.ndarray) -> tuple[int, int, int, int] | None:
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda item: int(item[2]) * int(item[3]))
    return int(x), int(y), int(w), int(h)


def mouth_roi_from_face(frame: np.ndarray, face: tuple[int, int, int, int] | None) -> tuple[np.ndarray, str]:
    h, w = frame.shape[:2]
    if face is not None:
        x, y, fw, fh = face
        x1 = max(0, x + int(0.18 * fw))
        x2 = min(w, x + int(0.82 * fw))
        y1 = max(0, y + int(0.53 * fh))
        y2 = min(h, y + int(0.90 * fh))
        if x2 > x1 and y2 > y1:
            return frame[y1:y2, x1:x2], "haar_face_lower_roi"
    x1 = int(0.32 * w)
    x2 = int(0.68 * w)
    y1 = int(0.42 * h)
    y2 = int(0.74 * h)
    return frame[y1:y2, x1:x2], "center_lower_fallback"


def mouth_motion_series(frames: list[np.ndarray]) -> dict[str, Any]:
    if len(frames) < 2:
        return {"status": "not_enough_frames"}
    face_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(face_path)
    if cascade.empty():
        return {"status": "missing_face_cascade", "face_cascade": face_path}

    rois: list[np.ndarray] = []
    sources: list[str] = []
    detected = 0
    previous_face: tuple[int, int, int, int] | None = None
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        face = largest_face(cascade, gray)
        if face is not None:
            previous_face = face
            detected += 1
        roi, source = mouth_roi_from_face(frame, face or previous_face)
        sources.append(source if face is not None else f"reused_or_{source}")
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        roi_gray = cv2.resize(roi_gray, (80, 48), interpolation=cv2.INTER_AREA)
        rois.append(roi_gray)

    motions: list[float] = []
    for prev, curr in zip(rois, rois[1:]):
        prev_f = prev.astype(np.float32) / 255.0
        curr_f = curr.astype(np.float32) / 255.0
        diff = float(np.mean(np.abs(curr_f - prev_f)))
        flow = cv2.calcOpticalFlowFarneback(
            prev,
            curr,
            None,
            pyr_scale=0.5,
            levels=1,
            winsize=11,
            iterations=1,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        motions.append(0.65 * diff + 0.35 * float(np.percentile(mag, 75)) / 8.0)

    normalized = normalize_series(motions)
    source_counts = {source: sources.count(source) for source in sorted(set(sources))}
    return {
        "status": "ok",
        "mouth_motion": normalized,
        "raw_motion_mean": finite_round(float(np.mean(motions)) if motions else None),
        "raw_motion_p95": finite_round(float(np.percentile(motions, 95)) if motions else None),
        "mouth_activity_ratio": finite_round(activity_ratio(normalized)),
        "face_detected_frames": detected,
        "sampled_frames": len(frames),
        "face_detection_ratio": finite_round(detected / len(frames) if frames else None),
        "roi_source_counts": source_counts,
    }


def audio_energy_series(audio_path: Path, frame_times: list[float], *, window_sec: float) -> dict[str, Any]:
    if len(frame_times) < 2:
        return {"status": "not_enough_frame_times"}
    audio, sr = sf.read(str(audio_path), always_2d=True)
    mono = audio.mean(axis=1).astype(np.float64)
    if mono.size == 0:
        return {"status": "empty_audio", "sample_rate": sr}
    mono = mono - float(np.mean(mono))
    half_window = max(1, int(sr * window_sec / 2.0))
    energies: list[float] = []
    for time_sec in frame_times[1:]:
        center = int(round(time_sec * sr))
        start = max(0, center - half_window)
        end = min(mono.size, center + half_window)
        chunk = mono[start:end]
        if chunk.size == 0:
            energies.append(0.0)
        else:
            energies.append(float(np.sqrt(np.mean(chunk * chunk))))
    normalized = normalize_series(energies)
    return {
        "status": "ok",
        "sample_rate": int(sr),
        "audio_samples": int(mono.size),
        "duration_sec": round(mono.size / sr, 4) if sr else None,
        "audio_energy": normalized,
        "raw_energy_mean": finite_round(float(np.mean(energies)) if energies else None),
        "raw_energy_p95": finite_round(float(np.percentile(energies, 95)) if energies else None),
        "audio_activity_ratio": finite_round(activity_ratio(normalized)),
    }


def pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 3 or b.size < 3 or a.size != b.size:
        return None
    if float(np.std(a)) < 1e-6 or float(np.std(b)) < 1e-6:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def lagged_correlation(audio: np.ndarray, motion: np.ndarray, *, frame_step_sec: float, max_lag_sec: float) -> dict[str, Any]:
    n = min(audio.size, motion.size)
    audio = audio[:n]
    motion = motion[:n]
    if n < 6:
        return {"status": "too_short"}
    max_lag_frames = max(0, int(round(max_lag_sec / max(frame_step_sec, 1e-6))))
    max_lag_frames = min(max_lag_frames, max(0, n // 2 - 1))
    lag_rows = []
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        if lag < 0:
            a = audio[-lag:]
            m = motion[: n + lag]
        elif lag > 0:
            a = audio[: n - lag]
            m = motion[lag:]
        else:
            a = audio
            m = motion
        corr = pearson(a, m)
        if corr is not None:
            lag_rows.append((lag, corr))
    if not lag_rows:
        return {"status": "no_valid_correlation"}
    zero_corr = next((corr for lag, corr in lag_rows if lag == 0), None)
    best_lag, best_corr = max(lag_rows, key=lambda row: row[1])
    return {
        "status": "ok",
        "zero_lag_corr": finite_round(zero_corr),
        "best_corr": finite_round(best_corr),
        "best_lag_frames": best_lag,
        "best_lag_sec": finite_round(best_lag * frame_step_sec),
        "max_lag_frames": max_lag_frames,
    }


def score_proxy(mouth: dict[str, Any], audio: dict[str, Any], corr: dict[str, Any]) -> tuple[float, list[str]]:
    flags: list[str] = []
    face_ratio = float(mouth.get("face_detection_ratio") or 0.0)
    mouth_activity = float(mouth.get("mouth_activity_ratio") or 0.0)
    audio_activity = float(audio.get("audio_activity_ratio") or 0.0)
    zero_corr = corr.get("zero_lag_corr")
    best_corr = corr.get("best_corr")
    best_lag_sec = corr.get("best_lag_sec")

    if face_ratio < 0.25:
        flags.append("low_face_detection_coverage")
    if audio_activity >= 0.35 and mouth_activity < 0.15:
        flags.append("speech_energy_without_mouth_motion")
    if mouth_activity >= 0.35 and audio_activity < 0.12:
        flags.append("mouth_motion_without_matching_audio_energy")

    sync_score = 50.0
    if isinstance(zero_corr, (int, float)):
        sync_score = max(0.0, min(100.0, 50.0 + 70.0 * float(zero_corr)))
    if isinstance(best_corr, (int, float)) and isinstance(best_lag_sec, (int, float)):
        if abs(float(best_lag_sec)) > 0.28 and float(best_corr) > 0.35:
            flags.append("possible_audio_mouth_offset")
            sync_score -= min(35.0, 80.0 * (abs(float(best_lag_sec)) - 0.28))

    mouth_score = max(0.0, min(100.0, 100.0 * mouth_activity / max(audio_activity, 0.25)))
    audio_score = max(0.0, min(100.0, 100.0 * audio_activity / 0.25))
    visibility_score = max(0.0, min(100.0, 100.0 * face_ratio / 0.55))
    score = 0.42 * sync_score + 0.28 * mouth_score + 0.15 * audio_score + 0.15 * visibility_score
    if "speech_energy_without_mouth_motion" in flags:
        score -= 25.0
    if "low_face_detection_coverage" in flags:
        score -= 10.0
    return round(max(0.0, min(100.0, score)), 4), flags


def reliability_level(flags: list[str], sampled_frames: int, face_ratio: float) -> str:
    if sampled_frames < 10 or face_ratio < 0.15:
        return "low"
    if "low_face_detection_coverage" in flags or len(flags) >= 2:
        return "medium"
    return "high"


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.video_path is None or media.audio_path is None:
        raise RuntimeError("AV1 lip-sync proxy requires both video and extracted audio input.")

    config = runtime.get("av1_lipsync_proxy") if isinstance(runtime.get("av1_lipsync_proxy"), dict) else {}
    sample_frames = int(config.get("sample_frames") or DEFAULT_SAMPLE_FRAMES)
    resize_width = int(config.get("resize_width") or DEFAULT_RESIZE_WIDTH)
    audio_window_sec = float(config.get("audio_window_sec") or DEFAULT_AUDIO_WINDOW_SEC)
    max_lag_sec = float(config.get("max_lag_sec") or DEFAULT_MAX_LAG_SEC)

    frames, frame_times, meta = read_sampled_frames(media.video_path, sample_frames=sample_frames, resize_width=resize_width)
    mouth = mouth_motion_series(frames)
    if mouth.get("status") != "ok":
        return {
            "status": "error",
            "reason": mouth.get("status"),
            "input_modality": "audio_video",
            "raw": {"video": meta, "mouth": mouth},
        }
    audio = audio_energy_series(media.audio_path, frame_times, window_sec=audio_window_sec)
    if audio.get("status") != "ok":
        return {
            "status": "error",
            "reason": audio.get("status"),
            "input_modality": "audio_video",
            "raw": {"video": meta, "mouth": mouth, "audio": audio},
        }

    frame_step_sec = float(np.median(np.diff(frame_times))) if len(frame_times) > 2 else 0.0
    corr = lagged_correlation(
        np.asarray(audio["audio_energy"], dtype=np.float64),
        np.asarray(mouth["mouth_motion"], dtype=np.float64),
        frame_step_sec=frame_step_sec,
        max_lag_sec=max_lag_sec,
    )
    score, flags = score_proxy(mouth, audio, corr)
    face_ratio = float(mouth.get("face_detection_ratio") or 0.0)
    reliability = reliability_level(flags, int(meta.get("sampled_frames") or 0), face_ratio)
    return {
        "status": "ok",
        "input_modality": "audio_video",
        "scope_note": (
            "Auxiliary AV1 lip-sync proxy. It compares audio RMS energy with motion in the "
            "detected lower-face region, falling back to a central lower ROI when face detection "
            "is weak. It can flag gross missing-mouth-motion or offset issues, but it is not a "
            "SyncNet/TalkNet/AV-HuBERT replacement and cannot verify phoneme-level alignment."
        ),
        "model": {
            "toolkit": "opencv+soundfile+numpy",
            "algorithm": "Haar face lower-ROI motion versus audio-energy lag correlation",
        },
        "config": {
            "sample_frames": sample_frames,
            "resize_width": resize_width,
            "audio_window_sec": audio_window_sec,
            "max_lag_sec": max_lag_sec,
        },
        "raw": {
            "video": meta,
            "audio": {
                key: value for key, value in audio.items() if key not in {"audio_energy"}
            },
            "mouth": {
                key: value for key, value in mouth.items() if key not in {"mouth_motion"}
            },
            "correlation": corr,
            "frame_step_sec": finite_round(frame_step_sec),
        },
        "normalized_100": {
            "av1_lipsync_proxy_100": score,
            "mouth_activity_100": finite_round(100.0 * float(mouth.get("mouth_activity_ratio") or 0.0)),
            "audio_activity_100": finite_round(100.0 * float(audio.get("audio_activity_ratio") or 0.0)),
            "face_detection_coverage_100": finite_round(100.0 * face_ratio),
        },
        "diagnostics": {
            "flags": flags,
            "flag_count": len(flags),
            "prompt_family": sample.get("prompt_family"),
            "sampled_frame_indices": meta.get("sampled_frame_indices", []),
        },
        "calibration": {
            "metric_role": "auxiliary_lipsync_proxy_not_final_av1_score",
            "reliability_level": reliability,
            "recommended_use": "use_as_auxiliary_screen",
            "known_limitations": [
                "not_phoneme_level_lip_sync",
                "face_detection_can_fail_on_profile_or_occlusion",
                "lower_face_roi_motion_can_include_head_or_camera_motion",
                "pause_and_silence_cases_need_semantic interpretation",
            ],
        },
        "paper_report": {
            "av1_lipsync_proxy_100": score,
            "av1_lipsync_proxy_flags": flags,
            "av1_lipsync_proxy_reliability": reliability,
            "av1_lipsync_proxy_recommended_use": "auxiliary_only",
        },
    }
