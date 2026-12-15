from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from eval_lib.video_io import PreparedMedia


DEFAULT_SAMPLE_FRAMES = 48
DEFAULT_RESIZE_WIDTH = 256

FAMILY_RESIDUAL_THRESHOLDS = {
    "single_gesture_flow": 0.24,
    "dance_phrase_continuity": 0.38,
    "instrument_motion_continuity": 0.28,
    "object_interaction_continuity": 0.32,
    "sports_action_chain": 0.42,
    "walking_spatial_path": 0.40,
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


def read_sampled_frames(video_path: Path, *, sample_frames: int, resize_width: int) -> tuple[list[np.ndarray], dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    indices = frame_indices(total_frames, sample_frames)
    frames: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(resize_rgb(frame, resize_width))
    cap.release()
    return frames, {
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


def percentile_or_none(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def safe_cv(values: list[float]) -> float | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    mean_value = float(arr.mean())
    if mean_value <= 1e-6:
        return None
    return float(arr.std() / mean_value)


def normalized_activation(value: float | None, threshold: float) -> float:
    if value is None or threshold <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * value / threshold))


def longest_low_run(values: list[float], threshold: float) -> int:
    longest = 0
    current = 0
    for value in values:
        if value < threshold:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def nonadjacent_repeat_ratio(grays: list[np.ndarray]) -> float | None:
    if len(grays) < 6:
        return None
    checked = 0
    repeated = 0
    step = max(3, len(grays) // 10)
    for i in range(0, len(grays), max(1, step // 2)):
        for j in range(i + step, len(grays), step):
            checked += 1
            try:
                if float(ssim(grays[i], grays[j], data_range=255)) >= 0.992:
                    repeated += 1
            except Exception:
                continue
    if checked == 0:
        return None
    return repeated / checked


def analyze_motion(frames: list[np.ndarray], prompt_family: str | None) -> dict[str, Any]:
    if len(frames) < 2:
        return {"status": "not_enough_frames"}

    grays = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    grays_f = [gray.astype(np.float32) / 255.0 for gray in grays]
    frame_diffs: list[float] = []
    adjacent_ssims: list[float] = []
    flow_means: list[float] = []
    flow_p95s: list[float] = []
    global_flows: list[float] = []
    residual_means: list[float] = []
    residual_p95s: list[float] = []

    for prev, curr, prev_f, curr_f in zip(grays, grays[1:], grays_f, grays_f[1:]):
        frame_diffs.append(float(np.mean(np.abs(curr_f - prev_f))))
        try:
            adjacent_ssims.append(float(ssim(prev, curr, data_range=255)))
        except Exception:
            adjacent_ssims.append(float("nan"))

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
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        median_x = float(np.median(flow[..., 0]))
        median_y = float(np.median(flow[..., 1]))
        global_mag = math.sqrt(median_x * median_x + median_y * median_y)
        residual = np.sqrt((flow[..., 0] - median_x) ** 2 + (flow[..., 1] - median_y) ** 2)
        flow_means.append(float(np.mean(mag)))
        flow_p95s.append(float(np.percentile(mag, 95)))
        global_flows.append(global_mag)
        residual_means.append(float(np.mean(residual)))
        residual_p95s.append(float(np.percentile(residual, 95)))

    valid_ssims = [value for value in adjacent_ssims if not math.isnan(value)]
    near_duplicate_ratio = (
        sum(1 for value in valid_ssims if value >= 0.995) / len(valid_ssims)
        if valid_ssims
        else None
    )
    freeze_like_ratio = (
        sum(1 for value in frame_diffs if value < 0.003) / len(frame_diffs)
        if frame_diffs
        else None
    )
    repeat_ratio = nonadjacent_repeat_ratio(grays)

    threshold = FAMILY_RESIDUAL_THRESHOLDS.get(str(prompt_family or ""), 0.32)
    residual_p95_mean = mean_or_none(residual_p95s)
    residual_activation = normalized_activation(residual_p95_mean, threshold)
    low_motion_threshold = threshold * 0.18
    longest_dropout = longest_low_run(residual_p95s, low_motion_threshold)
    dropout_ratio = longest_dropout / len(residual_p95s) if residual_p95s else None
    flow_cv = safe_cv(residual_p95s)
    frame_diff_p95 = percentile_or_none(frame_diffs, 95)
    ssim_min = min(valid_ssims) if valid_ssims else None
    global_mean = mean_or_none(global_flows)
    residual_mean = mean_or_none(residual_means)
    flow_mean = mean_or_none(flow_means)
    residual_ratio = (
        float(residual_mean / (float(flow_mean) + 1e-6))
        if residual_mean is not None and flow_mean is not None
        else None
    )

    flags: list[str] = []
    if residual_activation < 30:
        flags.append("weak_residual_motion")
    if freeze_like_ratio is not None and freeze_like_ratio > 0.35:
        flags.append("freeze_or_static_segments")
    if near_duplicate_ratio is not None and near_duplicate_ratio > 0.45:
        flags.append("near_duplicate_adjacent_frames")
    if dropout_ratio is not None and dropout_ratio > 0.30:
        flags.append("long_motion_dropout")
    if flow_cv is not None and flow_cv > 1.35:
        flags.append("jerky_motion_energy")
    if (frame_diff_p95 is not None and frame_diff_p95 > 0.24) or (ssim_min is not None and ssim_min < 0.50):
        flags.append("large_frame_jump_or_stitch")
    if repeat_ratio is not None and repeat_ratio > 0.35:
        flags.append("loop_like_repeated_pose")
    if global_mean is not None and residual_ratio is not None and global_mean > 0.28 and residual_ratio < 0.38:
        flags.append("camera_dominant_motion")

    non_static_score = 100.0
    if freeze_like_ratio is not None:
        non_static_score -= 55.0 * freeze_like_ratio
    if near_duplicate_ratio is not None:
        non_static_score -= 25.0 * near_duplicate_ratio
    if dropout_ratio is not None:
        non_static_score -= 35.0 * dropout_ratio
    non_static_score = max(0.0, min(100.0, non_static_score))

    smoothness_score = 100.0
    if flow_cv is not None:
        smoothness_score -= min(55.0, 28.0 * flow_cv)
    if frame_diff_p95 is not None and frame_diff_p95 > 0.12:
        smoothness_score -= min(30.0, 200.0 * (frame_diff_p95 - 0.12))
    if ssim_min is not None and ssim_min < 0.65:
        smoothness_score -= min(25.0, 80.0 * (0.65 - ssim_min))
    smoothness_score = max(0.0, min(100.0, smoothness_score))

    continuity_score = 0.40 * residual_activation + 0.35 * smoothness_score + 0.25 * non_static_score
    if "camera_dominant_motion" in flags:
        continuity_score -= 15.0
    if "loop_like_repeated_pose" in flags:
        continuity_score -= 10.0
    continuity_score = max(0.0, min(100.0, continuity_score))

    return {
        "status": "ok",
        "threshold": threshold,
        "flags": flags,
        "flag_count": len(flags),
        "v3_motion_continuity_proxy_100": round(continuity_score, 4),
        "residual_motion_activation_score_100": round(residual_activation, 4),
        "smoothness_score_100": round(smoothness_score, 4),
        "non_static_score_100": round(non_static_score, 4),
        "flow_mean": finite_round(flow_mean),
        "flow_p95_mean": finite_round(mean_or_none(flow_p95s)),
        "global_flow_mean": finite_round(global_mean),
        "residual_flow_mean": finite_round(residual_mean),
        "residual_flow_p95_mean": finite_round(residual_p95_mean),
        "residual_to_total_flow_ratio": finite_round(residual_ratio),
        "frame_diff_mean": finite_round(mean_or_none(frame_diffs)),
        "frame_diff_p95": finite_round(frame_diff_p95),
        "adjacent_ssim_mean": finite_round(float(np.mean(valid_ssims)) if valid_ssims else None),
        "adjacent_ssim_min": finite_round(ssim_min),
        "near_duplicate_ratio": finite_round(near_duplicate_ratio),
        "freeze_like_ratio": finite_round(freeze_like_ratio),
        "nonadjacent_repeat_ratio": finite_round(repeat_ratio),
        "residual_flow_p95_cv": finite_round(flow_cv),
        "longest_low_motion_run": longest_dropout,
        "longest_low_motion_run_ratio": finite_round(dropout_ratio),
    }


def reliability_level(flags: list[str], sampled_frames: int) -> str:
    if sampled_frames < 8:
        return "low"
    if len(flags) >= 4:
        return "medium"
    return "high"


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.video_path is None:
        raise RuntimeError("V3 motion-continuity proxy requires video input.")

    config = runtime.get("v3_motion_continuity") if isinstance(runtime.get("v3_motion_continuity"), dict) else {}
    sample_frames = int(config.get("sample_frames") or DEFAULT_SAMPLE_FRAMES)
    resize_width = int(config.get("resize_width") or DEFAULT_RESIZE_WIDTH)

    frames, meta = read_sampled_frames(media.video_path, sample_frames=sample_frames, resize_width=resize_width)
    motion = analyze_motion(frames, sample.get("prompt_family"))
    if motion.get("status") != "ok":
        return {
            "status": "error",
            "reason": motion.get("status"),
            "input_modality": "video_only",
            "scope_note": "V3 motion-continuity proxy could not decode enough frames.",
            "raw": {"video": meta},
        }

    flags = list(motion["flags"])
    score = float(motion["v3_motion_continuity_proxy_100"])
    reliability = reliability_level(flags, int(meta.get("sampled_frames") or 0))
    return {
        "status": "ok",
        "input_modality": "video_only",
        "scope_note": (
            "Auxiliary V3 low-level motion-continuity proxy. It checks residual optical-flow "
            "activation, freeze/static segments, motion dropout, jerkiness, frame jumps, loop-like "
            "repeated poses, and camera-dominant motion. It does not verify semantic action "
            "completion or whether the requested action is the correct one."
        ),
        "model": {
            "toolkit": "opencv+skimage",
            "algorithm": "sampled optical-flow residual continuity plus frame-diff/SSIM proxy",
        },
        "config": {
            "sample_frames": sample_frames,
            "resize_width": resize_width,
            "family_residual_thresholds": FAMILY_RESIDUAL_THRESHOLDS,
        },
        "raw": {
            "video": meta,
            "motion": {
                key: value
                for key, value in motion.items()
                if key not in {"status", "flags", "flag_count", "v3_motion_continuity_proxy_100"}
            },
        },
        "normalized_100": {
            "v3_motion_continuity_proxy_100": score,
            "residual_motion_activation_score_100": motion["residual_motion_activation_score_100"],
            "smoothness_score_100": motion["smoothness_score_100"],
            "non_static_score_100": motion["non_static_score_100"],
        },
        "diagnostics": {
            "flags": flags,
            "flag_count": motion["flag_count"],
            "prompt_family": sample.get("prompt_family"),
            "sampled_frame_indices": meta.get("sampled_frame_indices", []),
        },
        "calibration": {
            "metric_role": "auxiliary_lowlevel_proxy_not_final_v3_score",
            "reliability_level": reliability,
            "recommended_use": "use_as_auxiliary_screen",
            "known_limitations": [
                "does_not_verify_semantic_action_completion",
                "camera_motion_compensation_is_approximate",
                "low-light or motion-blur can distort optical flow",
                "subtle intended action can look weak under residual-flow thresholds",
            ],
        },
        "paper_report": {
            "v3_motion_continuity_proxy_100": score,
            "v3_motion_continuity_proxy_flags": flags,
            "v3_motion_continuity_proxy_reliability": reliability,
            "v3_motion_continuity_proxy_recommended_use": "auxiliary_only",
        },
    }
