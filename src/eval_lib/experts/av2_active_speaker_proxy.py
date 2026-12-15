from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf

from eval_lib.video_io import PreparedMedia


DEFAULT_SAMPLE_FRAMES = 48
DEFAULT_RESIZE_WIDTH = 320
DEFAULT_AUDIO_WINDOW_SEC = 0.12
DEFAULT_MAX_FACES = 4


OFFSCREEN_FAMILY = "offscreen_vs_visible_speaker"
VISIBLE_MULTI_FAMILIES = {
    "two_person_turn_taking",
    "interruption_and_pause",
    "split_screen_dialogue",
    "group_discussion_order",
    "silent_listener_control",
}

TURN_LABEL_ALIASES = {
    "left speaker": "left",
    "right speaker": "right",
    "center speaker": "center",
    "visible speaker": "visible",
    "offscreen speaker": "offscreen",
    "right listener": "listener_right",
    "left listener": "listener_left",
}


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
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def activity_threshold(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.5
    return max(0.12, float(np.percentile(values, 65)) * 0.55)


def detect_faces(cascade: cv2.CascadeClassifier, frame: np.ndarray, *, max_faces: int) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
    result = [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]
    result.sort(key=lambda item: item[2] * item[3], reverse=True)
    return result[:max_faces]


def lower_face_roi(frame: np.ndarray, face: tuple[int, int, int, int]) -> np.ndarray:
    h, w = frame.shape[:2]
    x, y, fw, fh = face
    x1 = max(0, x + int(0.18 * fw))
    x2 = min(w, x + int(0.82 * fw))
    y1 = max(0, y + int(0.53 * fh))
    y2 = min(h, y + int(0.90 * fh))
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        roi = frame[max(0, y):min(h, y + fh), max(0, x):min(w, x + fw)]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (80, 48), interpolation=cv2.INTER_AREA)


def face_center(face: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = face
    return x + w / 2.0, y + h / 2.0


def match_previous_face(
    face: tuple[int, int, int, int],
    previous_faces: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int] | None:
    if not previous_faces:
        return None
    cx, cy = face_center(face)
    fw = max(face[2], 1)
    best_face = None
    best_dist = float("inf")
    for candidate in previous_faces:
        px, py = face_center(candidate)
        dist = math.sqrt((cx - px) ** 2 + (cy - py) ** 2) / fw
        if dist < best_dist:
            best_face = candidate
            best_dist = dist
    return best_face if best_dist < 0.85 else None


def roi_motion(prev: np.ndarray, curr: np.ndarray) -> float:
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
    return 0.65 * diff + 0.35 * float(np.percentile(mag, 75)) / 8.0


def face_activity_series(frames: list[np.ndarray], *, max_faces: int) -> dict[str, Any]:
    if len(frames) < 2:
        return {"status": "not_enough_frames"}
    face_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(face_path)
    if cascade.empty():
        return {"status": "missing_face_cascade", "face_cascade": face_path}

    faces_by_frame = [detect_faces(cascade, frame, max_faces=max_faces) for frame in frames]
    face_counts = [len(faces) for faces in faces_by_frame]
    raw_motions_by_step: list[list[float]] = []
    all_raw_motions: list[float] = []
    for idx in range(1, len(frames)):
        previous_faces = faces_by_frame[idx - 1]
        current_faces = faces_by_frame[idx]
        step_motions: list[float] = []
        for face in current_faces:
            previous = match_previous_face(face, previous_faces)
            if previous is None:
                continue
            prev_roi = lower_face_roi(frames[idx - 1], previous)
            curr_roi = lower_face_roi(frames[idx], face)
            motion = roi_motion(prev_roi, curr_roi)
            step_motions.append(motion)
            all_raw_motions.append(motion)
        raw_motions_by_step.append(step_motions)

    normalized_all = normalize_series(all_raw_motions)
    threshold = activity_threshold(normalized_all)
    cursor = 0
    active_counts: list[int] = []
    max_activity: list[float] = []
    matched_counts: list[int] = []
    for step_motions in raw_motions_by_step:
        count = len(step_motions)
        matched_counts.append(count)
        if count == 0:
            active_counts.append(0)
            max_activity.append(0.0)
            continue
        norm_step = normalized_all[cursor: cursor + count]
        cursor += count
        active_counts.append(int(np.sum(norm_step >= threshold)))
        max_activity.append(float(np.max(norm_step)))

    return {
        "status": "ok",
        "active_counts": np.asarray(active_counts, dtype=np.float64),
        "max_activity": np.asarray(max_activity, dtype=np.float64),
        "mean_face_count": finite_round(float(np.mean(face_counts)) if face_counts else None),
        "max_face_count": int(max(face_counts) if face_counts else 0),
        "multi_face_frame_ratio": finite_round(float(np.mean(np.asarray(face_counts) >= 2)) if face_counts else None),
        "face_detection_coverage": finite_round(float(np.mean(np.asarray(face_counts) > 0)) if face_counts else None),
        "matched_face_activity_coverage": finite_round(float(np.mean(np.asarray(matched_counts) > 0)) if matched_counts else None),
        "mouth_activity_threshold": finite_round(threshold),
        "raw_motion_mean": finite_round(float(np.mean(all_raw_motions)) if all_raw_motions else None),
        "raw_motion_p95": finite_round(float(np.percentile(all_raw_motions, 95)) if all_raw_motions else None),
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
        energies.append(float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0)
    normalized = normalize_series(energies)
    threshold = activity_threshold(normalized)
    return {
        "status": "ok",
        "sample_rate": int(sr),
        "audio_samples": int(mono.size),
        "duration_sec": round(mono.size / sr, 4) if sr else None,
        "audio_energy": normalized,
        "audio_activity_threshold": finite_round(threshold),
        "audio_activity_ratio": finite_round(float(np.mean(normalized >= threshold)) if normalized.size else None),
        "raw_energy_mean": finite_round(float(np.mean(energies)) if energies else None),
        "raw_energy_p95": finite_round(float(np.percentile(energies, 95)) if energies else None),
    }


def compute_pattern(face: dict[str, Any], audio: dict[str, Any]) -> dict[str, Any]:
    active_counts = face["active_counts"]
    max_activity = face["max_activity"]
    audio_energy = audio["audio_energy"]
    n = min(active_counts.size, max_activity.size, audio_energy.size)
    if n == 0:
        return {"status": "empty"}
    active_counts = active_counts[:n]
    max_activity = max_activity[:n]
    audio_energy = audio_energy[:n]
    speech = audio_energy >= float(audio.get("audio_activity_threshold") or 0.5)
    speech_count = int(np.sum(speech))
    if speech_count == 0:
        return {
            "status": "no_speech_activity",
            "speech_frame_count": 0,
            "visible_active_speech_ratio": 0.0,
            "no_visible_active_speech_ratio": 0.0,
            "multi_active_speech_ratio": 0.0,
        }
    speech_active_counts = active_counts[speech]
    visible_active = speech_active_counts >= 1
    no_visible = speech_active_counts == 0
    multi_active = speech_active_counts >= 2
    return {
        "status": "ok",
        "speech_frame_count": speech_count,
        "visible_active_speech_ratio": finite_round(float(np.mean(visible_active))),
        "no_visible_active_speech_ratio": finite_round(float(np.mean(no_visible))),
        "multi_active_speech_ratio": finite_round(float(np.mean(multi_active))),
        "max_mouth_activity_during_speech": finite_round(float(np.max(max_activity[speech]))),
        "mean_mouth_activity_during_speech": finite_round(float(np.mean(max_activity[speech]))),
    }


def extract_expected_turns(sample: dict[str, Any]) -> list[dict[str, Any]]:
    prompt = " ".join(str(sample.get("prompt") or "").split())
    match = re.search(r"Dialogue sequence:\s*(.*?)(?:\s+No captions|\s+Audio:|$)", prompt, flags=re.IGNORECASE)
    if not match:
        return []
    sequence = match.group(1)
    turns: list[dict[str, Any]] = []
    for raw_part in sequence.split(";"):
        part = raw_part.strip()
        if not part:
            continue
        says = re.match(r"(?P<label>[^:.;]+?)\s+says:\s*(?P<text>.+)", part, flags=re.IGNORECASE)
        if says:
            raw_label = " ".join(says.group("label").lower().split())
            turns.append(
                {
                    "raw_label": says.group("label").strip(),
                    "speaker_label": TURN_LABEL_ALIASES.get(raw_label, raw_label.replace(" ", "_")),
                    "audible": True,
                    "text": says.group("text").strip(),
                }
            )
            continue
        silent = re.match(r"(?P<label>.+?)\s+remains\s+silent\.?", part, flags=re.IGNORECASE)
        if silent:
            raw_label = " ".join(silent.group("label").lower().split())
            turns.append(
                {
                    "raw_label": silent.group("label").strip(),
                    "speaker_label": TURN_LABEL_ALIASES.get(raw_label, raw_label.replace(" ", "_")),
                    "audible": False,
                    "text": "",
                }
            )
    return turns


def speech_segments(speech: np.ndarray, times: list[float], *, max_gap_steps: int = 3) -> list[tuple[int, int, float, float]]:
    if speech.size == 0:
        return []
    smoothed = speech.astype(bool).copy()
    idx = 0
    while idx < smoothed.size:
        if smoothed[idx]:
            idx += 1
            continue
        start = idx
        while idx < smoothed.size and not smoothed[idx]:
            idx += 1
        end = idx
        if 0 < start and end < smoothed.size and end - start <= max_gap_steps:
            smoothed[start:end] = True

    segments: list[tuple[int, int, float, float]] = []
    idx = 0
    while idx < smoothed.size:
        if not smoothed[idx]:
            idx += 1
            continue
        start = idx
        while idx < smoothed.size and smoothed[idx]:
            idx += 1
        end = idx
        start_time = times[start] if start < len(times) else float(start)
        end_idx = min(end - 1, len(times) - 1)
        end_time = times[end_idx] if end_idx >= 0 else float(end)
        if end_time <= start_time and len(times) >= 2:
            step = abs(times[1] - times[0])
            end_time = start_time + step
        segments.append((start, end, float(start_time), float(end_time)))
    return segments


def score_turn_count(expected_count: int, observed_count: int) -> float:
    if expected_count <= 0:
        return 100.0 if observed_count == 0 else 50.0
    diff = abs(observed_count - expected_count)
    if diff == 0:
        return 100.0
    if diff == 1:
        return 70.0
    if diff == 2:
        return 35.0
    return 0.0


def analyze_turn_structure(
    sample: dict[str, Any],
    face: dict[str, Any],
    audio: dict[str, Any],
    frame_times: list[float],
) -> dict[str, Any]:
    expected_turns = extract_expected_turns(sample)
    expected_audible = [turn for turn in expected_turns if turn.get("audible")]
    audio_energy = audio["audio_energy"]
    active_counts = face["active_counts"]
    n = min(audio_energy.size, active_counts.size, max(0, len(frame_times) - 1))
    if n <= 0:
        return {
            "status": "empty",
            "expected_turns": expected_turns,
            "expected_audible_turn_count": len(expected_audible),
        }
    audio_energy = audio_energy[:n]
    active_counts = active_counts[:n]
    step_times = frame_times[1 : n + 1]
    threshold = float(audio.get("audio_activity_threshold") or 0.5)
    speech = audio_energy >= threshold
    segments = speech_segments(speech, step_times)
    observed = []
    for start, end, start_time, end_time in segments:
        segment_active = active_counts[start:end]
        if segment_active.size == 0:
            visible_ratio = 0.0
            no_visible_ratio = 0.0
            multi_ratio = 0.0
        else:
            visible_ratio = float(np.mean(segment_active >= 1))
            no_visible_ratio = float(np.mean(segment_active == 0))
            multi_ratio = float(np.mean(segment_active >= 2))
        observed.append(
            {
                "start_sec": finite_round(start_time),
                "end_sec": finite_round(end_time),
                "duration_sec": finite_round(max(0.0, end_time - start_time)),
                "visible_active_ratio": finite_round(visible_ratio),
                "no_visible_active_ratio": finite_round(no_visible_ratio),
                "multi_active_ratio": finite_round(multi_ratio),
            }
        )

    expected_count = len(expected_audible)
    observed_count = len(observed)
    turn_count_score = score_turn_count(expected_count, observed_count)
    if expected_count <= 1:
        boundary_score = 100.0 if observed_count <= 1 else max(0.0, 100.0 - 35.0 * (observed_count - 1))
    else:
        boundary_score = turn_count_score
        if observed_count == 1:
            boundary_score = min(boundary_score, 35.0)

    family = str(sample.get("prompt_family") or "")
    flags: list[str] = []
    if expected_count and observed_count != expected_count:
        flags.append("turn_count_mismatch")
    if expected_count > 1 and observed_count <= 1:
        flags.append("merged_or_missing_turn_boundaries")

    segment_alignment = 100.0
    if observed:
        visible_by_segment = [float(item["visible_active_ratio"] or 0.0) for item in observed]
        no_visible_by_segment = [float(item["no_visible_active_ratio"] or 0.0) for item in observed]
        multi_by_segment = [float(item["multi_active_ratio"] or 0.0) for item in observed]
        if family == OFFSCREEN_FAMILY:
            first_no_visible = no_visible_by_segment[0] if no_visible_by_segment else 0.0
            later_visible = max(visible_by_segment[1:] or [0.0])
            offscreen_score = min(100.0, 100.0 * first_no_visible / 0.55)
            visible_score = min(100.0, 100.0 * later_visible / 0.55)
            segment_alignment = 0.5 * offscreen_score + 0.5 * visible_score
            if first_no_visible < 0.25:
                flags.append("expected_offscreen_turn_has_visible_mouth_activity")
            if later_visible < 0.25:
                flags.append("expected_visible_response_has_weak_mouth_activity")
        else:
            mean_visible = float(np.mean(visible_by_segment))
            mean_multi = float(np.mean(multi_by_segment))
            segment_alignment = 0.75 * min(100.0, 100.0 * mean_visible / 0.70) + 0.25 * max(
                0.0, 100.0 * (1.0 - min(1.0, mean_multi / 0.45))
            )
            if mean_visible < 0.35:
                flags.append("weak_visible_active_speaker_by_turn")
            if family in VISIBLE_MULTI_FAMILIES and mean_multi > 0.45:
                flags.append("multiple_mouths_active_across_turns")
    else:
        segment_alignment = 0.0 if expected_count else 100.0
        if expected_count:
            flags.append("no_audio_turn_segments_detected")

    score = 0.40 * turn_count_score + 0.30 * boundary_score + 0.30 * segment_alignment
    return {
        "status": "ok",
        "expected_turns": expected_turns,
        "expected_audible_turn_count": expected_count,
        "observed_speech_segment_count": observed_count,
        "observed_speech_segments": observed,
        "turn_count_score_100": finite_round(turn_count_score),
        "boundary_score_100": finite_round(boundary_score),
        "segment_alignment_score_100": finite_round(segment_alignment),
        "av2_turn_structure_proxy_100": finite_round(max(0.0, min(100.0, score))),
        "flags": flags,
    }


def score_pattern(sample: dict[str, Any], face: dict[str, Any], audio: dict[str, Any], pattern: dict[str, Any]) -> tuple[float, list[str]]:
    family = str(sample.get("prompt_family") or "")
    flags: list[str] = []
    face_coverage = float(face.get("face_detection_coverage") or 0.0)
    matched_coverage = float(face.get("matched_face_activity_coverage") or 0.0)
    visible_ratio = float(pattern.get("visible_active_speech_ratio") or 0.0)
    no_visible_ratio = float(pattern.get("no_visible_active_speech_ratio") or 0.0)
    multi_ratio = float(pattern.get("multi_active_speech_ratio") or 0.0)

    if face_coverage < 0.30:
        flags.append("low_face_detection_coverage")
    if matched_coverage < 0.25:
        flags.append("low_matched_face_activity_coverage")

    visibility_score = max(0.0, min(100.0, 100.0 * face_coverage / 0.65))
    if family == OFFSCREEN_FAMILY:
        # Offscreen-vs-visible prompts should contain both offscreen speech evidence
        # and visible response evidence. This is only a weak pattern check.
        visible_component = max(0.0, min(100.0, 100.0 * visible_ratio / 0.35))
        offscreen_component = max(0.0, min(100.0, 100.0 * no_visible_ratio / 0.20))
        multi_penalty_component = max(0.0, 100.0 * (1.0 - min(1.0, multi_ratio / 0.35)))
        score = 0.35 * visible_component + 0.25 * offscreen_component + 0.20 * multi_penalty_component + 0.20 * visibility_score
        if visible_ratio < 0.15:
            flags.append("missing_visible_speaker_response_pattern")
        if no_visible_ratio < 0.08:
            flags.append("missing_offscreen_speech_pattern")
        if multi_ratio > 0.35:
            flags.append("multiple_visible_mouths_during_speech")
    else:
        active_component = max(0.0, min(100.0, 100.0 * visible_ratio / 0.70))
        no_visible_component = max(0.0, 100.0 * (1.0 - min(1.0, no_visible_ratio / 0.35)))
        multi_penalty_component = max(0.0, 100.0 * (1.0 - min(1.0, multi_ratio / 0.35)))
        score = 0.45 * active_component + 0.25 * no_visible_component + 0.15 * multi_penalty_component + 0.15 * visibility_score
        if no_visible_ratio > 0.50:
            flags.append("speech_without_visible_active_mouth")
        if multi_ratio > 0.35:
            flags.append("multiple_visible_mouths_during_speech")
        if family in VISIBLE_MULTI_FAMILIES and float(face.get("mean_face_count") or 0.0) < 1.35:
            flags.append("low_visible_speaker_count_for_multi_speaker_prompt")

    if "low_face_detection_coverage" in flags:
        score -= 12.0
    if "low_matched_face_activity_coverage" in flags:
        score -= 8.0
    return round(max(0.0, min(100.0, score)), 4), flags


def reliability_level(flags: list[str], sampled_frames: int, face_coverage: float) -> str:
    if sampled_frames < 10 or face_coverage < 0.15:
        return "low"
    if "low_face_detection_coverage" in flags or "low_matched_face_activity_coverage" in flags:
        return "medium"
    return "high"


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.video_path is None or media.audio_path is None:
        raise RuntimeError("AV2 active-speaker proxy requires both video and extracted audio input.")

    config = runtime.get("av2_active_speaker_proxy") if isinstance(runtime.get("av2_active_speaker_proxy"), dict) else {}
    if not config.get("enabled", True):
        return {
            "status": "skipped_disabled",
            "input_modality": "audio_video",
            "scope_note": "AV2 active-speaker proxy is disabled by runtime config.",
        }
    sample_frames = int(config.get("sample_frames") or DEFAULT_SAMPLE_FRAMES)
    resize_width = int(config.get("resize_width") or DEFAULT_RESIZE_WIDTH)
    audio_window_sec = float(config.get("audio_window_sec") or DEFAULT_AUDIO_WINDOW_SEC)
    max_faces = int(config.get("max_faces") or DEFAULT_MAX_FACES)

    frames, frame_times, meta = read_sampled_frames(media.video_path, sample_frames=sample_frames, resize_width=resize_width)
    face = face_activity_series(frames, max_faces=max_faces)
    if face.get("status") != "ok":
        return {
            "status": "error",
            "reason": face.get("status"),
            "input_modality": "audio_video",
            "raw": {"video": meta, "face": face},
        }
    audio = audio_energy_series(media.audio_path, frame_times, window_sec=audio_window_sec)
    if audio.get("status") != "ok":
        return {
            "status": "error",
            "reason": audio.get("status"),
            "input_modality": "audio_video",
            "raw": {"video": meta, "face": face, "audio": audio},
        }
    pattern = compute_pattern(face, audio)
    score, flags = score_pattern(sample, face, audio, pattern)
    turn_structure = analyze_turn_structure(sample, face, audio, frame_times)
    turn_score = (
        float(turn_structure.get("av2_turn_structure_proxy_100"))
        if turn_structure.get("av2_turn_structure_proxy_100") is not None
        else score
    )
    composite_score = round(max(0.0, min(100.0, 0.65 * score + 0.35 * turn_score)), 4)
    face_coverage = float(face.get("face_detection_coverage") or 0.0)
    reliability = reliability_level(flags, int(meta.get("sampled_frames") or 0), face_coverage)
    return {
        "status": "ok",
        "input_modality": "audio_video",
        "scope_note": (
            "Auxiliary AV2 active-speaker gross proxy. It checks visible face count, lower-face "
            "motion during speech-energy windows, offscreen-vs-visible activity patterns, and "
            "multiple moving mouths. It also extracts weak audio turn segments from speech-energy "
            "windows and compares them to the prompt's expected dialogue turns. It does not perform "
            "speaker diarization, voice identity matching, transcript ASR, or true speaker attribution."
        ),
        "model": {
            "toolkit": "opencv+soundfile+numpy",
            "algorithm": "Haar face lower-ROI activity pattern versus audio-energy speech windows",
        },
        "config": {
            "sample_frames": sample_frames,
            "resize_width": resize_width,
            "audio_window_sec": audio_window_sec,
            "max_faces": max_faces,
        },
        "raw": {
            "video": meta,
            "audio": {key: value for key, value in audio.items() if key not in {"audio_energy"}},
            "face": {key: value for key, value in face.items() if key not in {"active_counts", "max_activity"}},
            "pattern": pattern,
            "turn_structure": turn_structure,
        },
        "normalized_100": {
            "av2_active_speaker_proxy_100": score,
            "av2_turn_structure_proxy_100": turn_structure.get("av2_turn_structure_proxy_100"),
            "av2_active_speaker_turn_composite_100": composite_score,
            "visible_active_speech_100": finite_round(100.0 * float(pattern.get("visible_active_speech_ratio") or 0.0)),
            "no_visible_active_speech_100": finite_round(100.0 * float(pattern.get("no_visible_active_speech_ratio") or 0.0)),
            "multi_active_speech_100": finite_round(100.0 * float(pattern.get("multi_active_speech_ratio") or 0.0)),
            "face_detection_coverage_100": finite_round(100.0 * face_coverage),
        },
        "diagnostics": {
            "flags": flags,
            "turn_flags": turn_structure.get("flags", []),
            "flag_count": len(flags),
            "prompt_family": sample.get("prompt_family"),
            "sampled_frame_indices": meta.get("sampled_frame_indices", []),
        },
        "calibration": {
            "metric_role": "auxiliary_active_speaker_proxy_not_final_av2_score",
            "reliability_level": reliability,
            "recommended_use": "use_as_auxiliary_screen",
            "known_limitations": [
                "does_not_identify_which_voice_belongs_to_which_face",
                "turn_structure_uses_energy_segments_not_asr_or_speaker_diarization",
                "offscreen_vs_visible_pattern_check_is_weak",
                "face_detection_can_fail_under profile_occlusion_or_small_faces",
            ],
        },
        "paper_report": {
            "av2_active_speaker_proxy_100": score,
            "av2_turn_structure_proxy_100": turn_structure.get("av2_turn_structure_proxy_100"),
            "av2_active_speaker_turn_composite_100": composite_score,
            "av2_active_speaker_proxy_flags": flags,
            "av2_turn_structure_proxy_flags": turn_structure.get("flags", []),
            "av2_active_speaker_proxy_reliability": reliability,
            "av2_active_speaker_proxy_recommended_use": "auxiliary_only",
        },
    }
