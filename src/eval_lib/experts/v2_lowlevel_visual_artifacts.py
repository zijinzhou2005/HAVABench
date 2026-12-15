from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from eval_lib.video_io import PreparedMedia


DEFAULT_SAMPLE_FRAMES = 32
DEFAULT_RESIZE_WIDTH = 256


def frame_indices(total_frames: int, requested: int) -> list[int]:
    if total_frames <= 0:
        return []
    count = min(total_frames, max(1, requested))
    return sorted({int(round(value)) for value in np.linspace(0, total_frames - 1, count)})


def read_sampled_frames(
    video_path: Path,
    *,
    sample_frames: int,
    resize_width: int,
) -> tuple[list[np.ndarray], dict[str, Any]]:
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
        if resize_width > 0 and frame.shape[1] > resize_width:
            scale = resize_width / frame.shape[1]
            resized_height = max(1, int(frame.shape[0] * scale))
            frame = cv2.resize(frame, (resize_width, resized_height), interpolation=cv2.INTER_AREA)
        frames.append(frame)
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


def percentile(values: list[float] | np.ndarray, p: float) -> float | None:
    if len(values) == 0:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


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


def analyze_frames(frames: list[np.ndarray]) -> dict[str, Any]:
    if not frames:
        return {"status": "no_frames"}

    grays = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    grays_f = [gray.astype(np.float32) / 255.0 for gray in grays]
    brightness = [float(gray.mean() / 255.0) for gray in grays]
    contrast = [float(gray.std() / 255.0) for gray in grays]
    blur = [float(cv2.Laplacian(gray, cv2.CV_64F).var()) for gray in grays]

    diffs: list[float] = []
    ssims: list[float] = []
    brightness_deltas: list[float] = []
    flow_means: list[float] = []
    flow_p95s: list[float] = []
    for prev, curr, prev_f, curr_f in zip(grays, grays[1:], grays_f, grays_f[1:]):
        diffs.append(float(np.mean(np.abs(curr_f - prev_f))))
        brightness_deltas.append(abs(float(curr.mean() / 255.0) - float(prev.mean() / 255.0)))
        try:
            ssims.append(float(ssim(prev, curr, data_range=255)))
        except Exception:
            ssims.append(float("nan"))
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
        flow_means.append(float(np.mean(mag)))
        flow_p95s.append(float(np.percentile(mag, 95)))

    valid_ssims = [value for value in ssims if not math.isnan(value)]
    near_duplicate_ratio = (
        sum(1 for value in valid_ssims if value >= 0.995) / len(valid_ssims)
        if valid_ssims
        else None
    )
    freeze_like_ratio = (
        sum(1 for value in diffs if value < 0.003) / len(diffs)
        if diffs
        else None
    )

    blur_p10 = percentile(blur, 10)
    diff_p95 = percentile(diffs, 95)
    brightness_delta_p95 = percentile(brightness_deltas, 95)
    ssim_min = min(valid_ssims) if valid_ssims else None

    anomaly_flags: list[str] = []
    if blur_p10 is not None and blur_p10 < 15:
        anomaly_flags.append("low_sharpness")
    if (near_duplicate_ratio is not None and near_duplicate_ratio > 0.75) or (
        freeze_like_ratio is not None and freeze_like_ratio > 0.75
    ):
        anomaly_flags.append("near_static_or_repeated_frames")
    if brightness_delta_p95 is not None and brightness_delta_p95 > 0.12:
        anomaly_flags.append("brightness_flicker")
    if (diff_p95 is not None and diff_p95 > 0.28) or (
        ssim_min is not None and ssim_min < 0.45
    ):
        anomaly_flags.append("large_frame_jump_or_instability")

    penalty = 20.0 * len(anomaly_flags)
    lowlevel_score = max(0.0, 100.0 - penalty)

    return {
        "status": "ok",
        "anomaly_flags": anomaly_flags,
        "anomaly_count": len(anomaly_flags),
        "lowlevel_aux_score_100": round(lowlevel_score, 4),
        "brightness_mean": finite_round(mean_or_none(brightness)),
        "brightness_std": finite_round(float(np.std(brightness)) if brightness else None),
        "brightness_delta_mean": finite_round(mean_or_none(brightness_deltas)),
        "brightness_delta_p95": finite_round(brightness_delta_p95),
        "contrast_mean": finite_round(mean_or_none(contrast)),
        "blur_laplacian_mean": finite_round(mean_or_none(blur)),
        "blur_laplacian_p10": finite_round(blur_p10),
        "frame_diff_mean": finite_round(mean_or_none(diffs)),
        "frame_diff_p95": finite_round(diff_p95),
        "adjacent_ssim_mean": finite_round(float(np.mean(valid_ssims)) if valid_ssims else None),
        "adjacent_ssim_min": finite_round(ssim_min),
        "near_duplicate_ratio": finite_round(near_duplicate_ratio),
        "freeze_like_ratio": finite_round(freeze_like_ratio),
        "flow_mean": finite_round(mean_or_none(flow_means)),
        "flow_p95_mean": finite_round(mean_or_none(flow_p95s)),
    }


def reliability_level(anomaly_count: int, sampled_frames: int) -> str:
    if sampled_frames < 8:
        return "low"
    if anomaly_count >= 2:
        return "medium"
    return "high"


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.video_path is None:
        raise RuntimeError("V2 low-level visual artifact evaluation requires video input.")

    config = runtime.get("v2_lowlevel_visual") if isinstance(runtime.get("v2_lowlevel_visual"), dict) else {}
    sample_frames = int(config.get("sample_frames") or DEFAULT_SAMPLE_FRAMES)
    resize_width = int(config.get("resize_width") or DEFAULT_RESIZE_WIDTH)

    frames, meta = read_sampled_frames(
        media.video_path,
        sample_frames=sample_frames,
        resize_width=resize_width,
    )
    analysis = analyze_frames(frames)
    if analysis.get("status") != "ok":
        return {
            "status": "error",
            "reason": analysis.get("status"),
            "input_modality": "video_only",
            "scope_note": "Low-level visual artifact proxy could not decode enough frames.",
            "raw": meta,
        }

    anomaly_flags = analysis["anomaly_flags"]
    score = analysis["lowlevel_aux_score_100"]
    reliability = reliability_level(int(analysis["anomaly_count"]), int(meta.get("sampled_frames") or 0))
    return {
        "status": "ok",
        "input_modality": "video_only",
        "scope_note": (
            "Auxiliary V2 low-level visual artifact proxy. It detects blur, repeated/static frames, "
            "brightness flicker, and large frame jumps. It does not judge semantic hand, face, teeth, "
            "body, or contact correctness."
        ),
        "model": {
            "toolkit": "opencv+skimage",
            "algorithm": "sampled-frame sharpness/diff/ssim/brightness/flow proxy",
        },
        "config": {
            "sample_frames": sample_frames,
            "resize_width": resize_width,
            "thresholds": {
                "low_sharpness_blur_p10_lt": 15,
                "near_duplicate_ratio_gt": 0.75,
                "freeze_like_ratio_gt": 0.75,
                "brightness_delta_p95_gt": 0.12,
                "frame_diff_p95_gt": 0.28,
                "adjacent_ssim_min_lt": 0.45,
            },
        },
        "raw": {
            "video": meta,
            "metrics": {
                key: value
                for key, value in analysis.items()
                if key not in {"status", "anomaly_flags", "anomaly_count", "lowlevel_aux_score_100"}
            },
        },
        "normalized_100": {
            "lowlevel_aux_score_100": score,
            "v2_lowlevel_visual_artifact_proxy_100": score,
        },
        "diagnostics": {
            "anomaly_flags": anomaly_flags,
            "anomaly_count": analysis["anomaly_count"],
            "prompt_family": sample.get("prompt_family"),
            "sampled_frame_indices": meta.get("sampled_frame_indices", []),
        },
        "calibration": {
            "metric_role": "auxiliary_lowlevel_proxy_not_final_v2_score",
            "reliability_level": reliability,
            "recommended_use": "use_as_auxiliary_screen",
            "known_limitations": [
                "does_not_detect_semantic_anatomy_errors",
                "does_not_detect_hand_finger_count_or_face_structure_directly",
                "near_static_flag_can_be_prompt_dependent",
            ],
        },
        "paper_report": {
            "v2_lowlevel_visual_artifact_proxy_100": score,
            "v2_lowlevel_visual_artifact_proxy_flags": anomaly_flags,
            "v2_lowlevel_visual_artifact_proxy_reliability": reliability,
            "v2_lowlevel_visual_artifact_proxy_recommended_use": "auxiliary_only",
        },
    }
