from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf

from eval_lib.video_io import PreparedMedia


DEFAULT_SAMPLE_FRAMES = 64
DEFAULT_RESIZE_WIDTH = 320
DEFAULT_AUDIO_WINDOW_SEC = 0.10
DEFAULT_MAX_LAG_SEC = 0.65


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


def read_sampled_frames(
    video_path: Path,
    *,
    sample_frames: int,
    resize_width: int,
) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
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


def mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def normalize_series(values: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo = float(np.percentile(arr, 5))
    hi = float(np.percentile(arr, 95))
    if hi <= lo + 1e-8:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def positive_derivative(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    derivative = np.diff(values, prepend=values[0])
    derivative = np.maximum(derivative, 0.0)
    return normalize_series(derivative)


def activity_ratio(values: np.ndarray, *, floor: float = 0.18) -> float | None:
    if values.size == 0:
        return None
    threshold = max(floor, float(np.percentile(values, 70)) * 0.60)
    return float(np.mean(values >= threshold))


def visual_event_series(frames: list[np.ndarray], times: list[float]) -> dict[str, Any]:
    if len(frames) < 3 or len(times) < 3:
        return {"status": "not_enough_frames"}

    grays = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    grays_f = [gray.astype(np.float32) / 255.0 for gray in grays]
    residual_p95s: list[float] = []
    residual_means: list[float] = []
    frame_diffs: list[float] = []
    global_flows: list[float] = []
    for prev, curr, prev_f, curr_f in zip(grays, grays[1:], grays_f, grays_f[1:]):
        frame_diffs.append(float(np.mean(np.abs(curr_f - prev_f))))
        flow = cv2.calcOpticalFlowFarneback(
            prev,
            curr,
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=15,
            iterations=2,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        median_x = float(np.median(flow[..., 0]))
        median_y = float(np.median(flow[..., 1]))
        residual = np.sqrt((flow[..., 0] - median_x) ** 2 + (flow[..., 1] - median_y) ** 2)
        residual_means.append(float(np.mean(residual)))
        residual_p95s.append(float(np.percentile(residual, 95)))
        global_flows.append(math.sqrt(median_x * median_x + median_y * median_y))

    residual_signal = normalize_series(residual_p95s)
    diff_signal = normalize_series(frame_diffs)
    visual_motion = normalize_series(0.70 * residual_signal + 0.30 * diff_signal)
    visual_onset = positive_derivative(visual_motion)
    pair_times = times[1:]
    return {
        "status": "ok",
        "times": pair_times,
        "visual_motion": visual_motion,
        "visual_onset": visual_onset,
        "visual_activity_ratio": finite_round(activity_ratio(visual_motion)),
        "visual_onset_activity_ratio": finite_round(activity_ratio(visual_onset, floor=0.16)),
        "raw_residual_flow_p95_mean": finite_round(mean_or_none(residual_p95s)),
        "raw_residual_flow_mean": finite_round(mean_or_none(residual_means)),
        "raw_frame_diff_mean": finite_round(mean_or_none(frame_diffs)),
        "raw_global_flow_mean": finite_round(mean_or_none(global_flows)),
    }


def audio_event_series(audio_path: Path, times: list[float], *, window_sec: float) -> dict[str, Any]:
    if len(times) < 3:
        return {"status": "not_enough_times"}
    audio, sr = sf.read(str(audio_path), always_2d=True)
    mono = audio.mean(axis=1).astype(np.float64)
    if mono.size == 0 or sr <= 0:
        return {"status": "empty_audio", "sample_rate": int(sr) if sr else None}
    mono = mono - float(np.mean(mono))
    half_window = max(1, int(sr * window_sec / 2.0))
    rms: list[float] = []
    peak_abs: list[float] = []
    for time_sec in times:
        center = int(round(time_sec * sr))
        start = max(0, center - half_window)
        end = min(mono.size, center + half_window)
        chunk = mono[start:end]
        if chunk.size == 0:
            rms.append(0.0)
            peak_abs.append(0.0)
        else:
            rms.append(float(np.sqrt(np.mean(chunk * chunk))))
            peak_abs.append(float(np.max(np.abs(chunk))))

    energy = normalize_series(0.75 * normalize_series(rms) + 0.25 * normalize_series(peak_abs))
    onset = positive_derivative(energy)
    event_strength = normalize_series(0.62 * onset + 0.38 * energy)
    return {
        "status": "ok",
        "sample_rate": int(sr),
        "audio_samples": int(mono.size),
        "duration_sec": round(mono.size / sr, 4),
        "audio_energy": energy,
        "audio_onset": onset,
        "audio_event_strength": event_strength,
        "audio_activity_ratio": finite_round(activity_ratio(energy)),
        "audio_onset_activity_ratio": finite_round(activity_ratio(onset, floor=0.16)),
        "raw_rms_mean": finite_round(mean_or_none(rms)),
        "raw_rms_p95": finite_round(float(np.percentile(rms, 95)) if rms else None),
        "raw_peak_abs_mean": finite_round(mean_or_none(peak_abs)),
    }


def pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 3 or b.size < 3 or a.size != b.size:
        return None
    if float(np.std(a)) < 1e-6 or float(np.std(b)) < 1e-6:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def lagged_correlation(a: np.ndarray, b: np.ndarray, *, frame_step_sec: float, max_lag_sec: float) -> dict[str, Any]:
    n = min(a.size, b.size)
    a = a[:n]
    b = b[:n]
    if n < 6:
        return {"status": "too_short"}
    max_lag_frames = max(0, int(round(max_lag_sec / max(frame_step_sec, 1e-6))))
    max_lag_frames = min(max_lag_frames, max(0, n // 2 - 1))
    rows = []
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        if lag < 0:
            aa = a[-lag:]
            bb = b[: n + lag]
        elif lag > 0:
            aa = a[: n - lag]
            bb = b[lag:]
        else:
            aa = a
            bb = b
        corr = pearson(aa, bb)
        if corr is not None:
            rows.append((lag, corr))
    if not rows:
        return {"status": "no_valid_correlation"}
    zero_corr = next((corr for lag, corr in rows if lag == 0), None)
    best_lag, best_corr = max(rows, key=lambda row: row[1])
    return {
        "status": "ok",
        "zero_lag_corr": finite_round(zero_corr),
        "best_corr": finite_round(best_corr),
        "best_lag_frames": best_lag,
        "best_lag_sec": finite_round(best_lag * frame_step_sec),
        "max_lag_frames": max_lag_frames,
    }


def peak_indices(values: np.ndarray, *, threshold: float = 0.55, min_distance: int = 2) -> list[int]:
    if values.size < 3:
        return []
    candidates: list[tuple[int, float]] = []
    for idx in range(1, values.size - 1):
        value = float(values[idx])
        if value < threshold:
            continue
        if value >= float(values[idx - 1]) and value >= float(values[idx + 1]):
            candidates.append((idx, value))
    selected: list[int] = []
    for idx, _ in sorted(candidates, key=lambda item: item[1], reverse=True):
        if all(abs(idx - prev) >= min_distance for prev in selected):
            selected.append(idx)
    return sorted(selected)


def peak_match_summary(audio_signal: np.ndarray, visual_signal: np.ndarray, times: list[float]) -> dict[str, Any]:
    audio_peaks = peak_indices(audio_signal)
    visual_peaks = peak_indices(visual_signal)
    if not audio_peaks or not visual_peaks:
        return {
            "audio_peak_count": len(audio_peaks),
            "visual_peak_count": len(visual_peaks),
            "matched_peak_count": 0,
            "peak_match_ratio": 0.0,
            "mean_abs_peak_offset_sec": None,
            "audio_peak_times": [finite_round(times[idx]) for idx in audio_peaks if idx < len(times)],
            "visual_peak_times": [finite_round(times[idx]) for idx in visual_peaks if idx < len(times)],
        }
    offsets: list[float] = []
    matched = 0
    for a_idx in audio_peaks:
        nearest = min(visual_peaks, key=lambda v_idx: abs(v_idx - a_idx))
        offset = abs(float(times[nearest]) - float(times[a_idx])) if a_idx < len(times) and nearest < len(times) else 999.0
        offsets.append(offset)
        if offset <= 0.35:
            matched += 1
    ratio = matched / max(len(audio_peaks), len(visual_peaks), 1)
    return {
        "audio_peak_count": len(audio_peaks),
        "visual_peak_count": len(visual_peaks),
        "matched_peak_count": matched,
        "peak_match_ratio": finite_round(ratio),
        "mean_abs_peak_offset_sec": finite_round(mean_or_none(offsets)),
        "audio_peak_times": [finite_round(times[idx]) for idx in audio_peaks if idx < len(times)],
        "visual_peak_times": [finite_round(times[idx]) for idx in visual_peaks if idx < len(times)],
    }


def score_ratio(value: float | None, target: float) -> float:
    if value is None or target <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * float(value) / target))


def score_proxy(
    *,
    sample_family: str,
    visual: dict[str, Any],
    audio: dict[str, Any],
    event_corr: dict[str, Any],
    energy_corr: dict[str, Any],
    peak_match: dict[str, Any],
) -> tuple[float, list[str]]:
    flags: list[str] = []
    visual_activity = float(visual.get("visual_activity_ratio") or 0.0)
    visual_onset_activity = float(visual.get("visual_onset_activity_ratio") or 0.0)
    audio_activity = float(audio.get("audio_activity_ratio") or 0.0)
    audio_onset_activity = float(audio.get("audio_onset_activity_ratio") or 0.0)
    peak_ratio = float(peak_match.get("peak_match_ratio") or 0.0)

    if visual_activity < 0.10 and visual_onset_activity < 0.08:
        flags.append("weak_visible_motion_event_signal")
    if audio_activity < 0.10 and audio_onset_activity < 0.08:
        flags.append("weak_audio_event_signal")
    if abs(int(peak_match.get("audio_peak_count") or 0) - int(peak_match.get("visual_peak_count") or 0)) >= 3:
        flags.append("audio_visual_event_count_mismatch")
    if peak_ratio < 0.35:
        flags.append("low_audio_visual_peak_match")

    zero_event_corr = event_corr.get("zero_lag_corr")
    best_event_corr = event_corr.get("best_corr")
    best_event_lag = event_corr.get("best_lag_sec")
    zero_energy_corr = energy_corr.get("zero_lag_corr")
    best_energy_corr = energy_corr.get("best_corr")
    best_energy_lag = energy_corr.get("best_lag_sec")

    corr_values = [
        value for value in (zero_event_corr, zero_energy_corr) if isinstance(value, (int, float))
    ]
    zero_corr = max(corr_values) if corr_values else None
    best_values = [
        value for value in (best_event_corr, best_energy_corr) if isinstance(value, (int, float))
    ]
    best_corr = max(best_values) if best_values else None
    lag_values = [
        value for value in (best_event_lag, best_energy_lag) if isinstance(value, (int, float))
    ]
    best_abs_lag = min(abs(float(value)) for value in lag_values) if lag_values else None

    alignment_score = 45.0
    if isinstance(zero_corr, (int, float)):
        alignment_score = max(0.0, min(100.0, 50.0 + 72.0 * float(zero_corr)))
    if isinstance(best_corr, (int, float)) and isinstance(best_abs_lag, (int, float)):
        if best_abs_lag > 0.42 and float(best_corr) > 0.32:
            flags.append("possible_audio_visual_offset")
            alignment_score -= min(35.0, 70.0 * (best_abs_lag - 0.42))
    if zero_corr is not None and float(zero_corr) < 0.05 and peak_ratio < 0.45:
        flags.append("poor_audio_visual_correlation")

    visual_score = 0.55 * score_ratio(visual_activity, 0.22) + 0.45 * score_ratio(visual_onset_activity, 0.18)
    audio_score = 0.55 * score_ratio(audio_activity, 0.20) + 0.45 * score_ratio(audio_onset_activity, 0.16)
    peak_score = score_ratio(peak_ratio, 0.70)

    if sample_family == "continuous_action_sound":
        score = 0.30 * visual_score + 0.30 * audio_score + 0.30 * alignment_score + 0.10 * peak_score
    elif sample_family == "offscreen_sound_reaction":
        score = 0.20 * visual_score + 0.35 * audio_score + 0.30 * alignment_score + 0.15 * peak_score
    else:
        score = 0.24 * visual_score + 0.26 * audio_score + 0.30 * alignment_score + 0.20 * peak_score

    if "weak_visible_motion_event_signal" in flags:
        score -= 12.0
    if "weak_audio_event_signal" in flags:
        score -= 18.0
    if "poor_audio_visual_correlation" in flags:
        score -= 8.0
    return round(max(0.0, min(100.0, score)), 4), flags


def reliability_level(flags: list[str], sampled_frames: int) -> str:
    if sampled_frames < 12:
        return "low"
    if "weak_audio_event_signal" in flags or "weak_visible_motion_event_signal" in flags:
        return "medium"
    if len(flags) >= 3:
        return "medium"
    return "high"


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.video_path is None or media.audio_path is None:
        raise RuntimeError("AV3 action-sync proxy requires both video and extracted audio input.")

    config = runtime.get("av3_action_sync_proxy") if isinstance(runtime.get("av3_action_sync_proxy"), dict) else {}
    enabled = bool(config.get("enabled", True))
    if not enabled:
        return {
            "status": "skipped_disabled",
            "input_modality": "audio_video",
            "scope_note": "AV3 action-sync proxy is disabled by runtime config.",
        }

    sample_frames = int(config.get("sample_frames") or DEFAULT_SAMPLE_FRAMES)
    resize_width = int(config.get("resize_width") or DEFAULT_RESIZE_WIDTH)
    audio_window_sec = float(config.get("audio_window_sec") or DEFAULT_AUDIO_WINDOW_SEC)
    max_lag_sec = float(config.get("max_lag_sec") or DEFAULT_MAX_LAG_SEC)

    frames, frame_times, meta = read_sampled_frames(
        media.video_path,
        sample_frames=sample_frames,
        resize_width=resize_width,
    )
    visual = visual_event_series(frames, frame_times)
    if visual.get("status") != "ok":
        return {
            "status": "error",
            "reason": visual.get("status"),
            "input_modality": "audio_video",
            "raw": {"video": meta, "visual": visual},
        }
    times = list(visual["times"])
    audio = audio_event_series(media.audio_path, times, window_sec=audio_window_sec)
    if audio.get("status") != "ok":
        return {
            "status": "error",
            "reason": audio.get("status"),
            "input_modality": "audio_video",
            "raw": {"video": meta, "visual": visual, "audio": audio},
        }

    frame_step_sec = float(np.median(np.diff(times))) if len(times) > 2 else 0.0
    audio_event = np.asarray(audio["audio_event_strength"], dtype=np.float64)
    visual_onset = np.asarray(visual["visual_onset"], dtype=np.float64)
    audio_energy = np.asarray(audio["audio_energy"], dtype=np.float64)
    visual_motion = np.asarray(visual["visual_motion"], dtype=np.float64)
    event_corr = lagged_correlation(
        audio_event,
        visual_onset,
        frame_step_sec=frame_step_sec,
        max_lag_sec=max_lag_sec,
    )
    energy_corr = lagged_correlation(
        audio_energy,
        visual_motion,
        frame_step_sec=frame_step_sec,
        max_lag_sec=max_lag_sec,
    )
    peak_match = peak_match_summary(audio_event, visual_onset, times)
    score, flags = score_proxy(
        sample_family=str(sample.get("prompt_family") or ""),
        visual=visual,
        audio=audio,
        event_corr=event_corr,
        energy_corr=energy_corr,
        peak_match=peak_match,
    )
    reliability = reliability_level(flags, int(meta.get("sampled_frames") or 0))
    return {
        "status": "ok",
        "input_modality": "audio_video",
        "scope_note": (
            "Auxiliary AV3 action-sync proxy. It compares audio event/onset energy with "
            "residual visual motion/onset timing through peak matching and lag correlation. "
            "It cannot verify semantic source identity, event order, or wrong-sound type."
        ),
        "model": {
            "toolkit": "opencv+soundfile+numpy",
            "algorithm": "audio onset/energy versus residual visual motion/onset proxy",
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
                key: value
                for key, value in audio.items()
                if key not in {"audio_energy", "audio_onset", "audio_event_strength"}
            },
            "visual": {
                key: value
                for key, value in visual.items()
                if key not in {"times", "visual_motion", "visual_onset"}
            },
            "event_correlation": event_corr,
            "energy_correlation": energy_corr,
            "peak_match": peak_match,
            "frame_step_sec": finite_round(frame_step_sec),
        },
        "normalized_100": {
            "av3_action_sync_proxy_100": score,
            "visual_activity_100": finite_round(100.0 * float(visual.get("visual_activity_ratio") or 0.0)),
            "visual_onset_activity_100": finite_round(100.0 * float(visual.get("visual_onset_activity_ratio") or 0.0)),
            "audio_activity_100": finite_round(100.0 * float(audio.get("audio_activity_ratio") or 0.0)),
            "audio_onset_activity_100": finite_round(100.0 * float(audio.get("audio_onset_activity_ratio") or 0.0)),
            "peak_match_100": finite_round(100.0 * float(peak_match.get("peak_match_ratio") or 0.0)),
        },
        "diagnostics": {
            "flags": flags,
            "flag_count": len(flags),
            "prompt_family": sample.get("prompt_family"),
            "sampled_frame_indices": meta.get("sampled_frame_indices", []),
        },
        "calibration": {
            "metric_role": "auxiliary_event_onset_proxy_not_final_av3_score",
            "reliability_level": reliability,
            "recommended_use": "use_as_auxiliary_screen",
            "known_limitations": [
                "does_not_identify_the_semantic_sound_source",
                "does_not_verify_exact_ordered_action_chain",
                "ambient_motion_or_camera_motion_can_affect_visual_signal",
                "offscreen_reaction_cases_require_semantic_interpretation",
            ],
        },
        "paper_report": {
            "av3_action_sync_proxy_100": score,
            "av3_action_sync_proxy_flags": flags,
            "av3_action_sync_proxy_reliability": reliability,
            "av3_action_sync_proxy_recommended_use": "auxiliary_only",
        },
    }
