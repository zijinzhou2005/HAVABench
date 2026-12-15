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


FAMILY_MOTION_THRESHOLDS = {
    "subtle_head_face_motion_from_image": 0.18,
    "speech_hand_gesture_from_image": 0.22,
    "hand_object_interaction_from_image": 0.30,
    "pose_to_body_action_from_image": 0.36,
    "route_and_space_motion_from_image": 0.42,
    "background_state_transition_from_image": 0.45,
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


def read_reference_image(image_path: Path | None, *, resize_width: int, shape: tuple[int, int] | None) -> np.ndarray | None:
    if image_path is None:
        return None
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = resize_rgb(image, resize_width)
    if shape is not None and (image.shape[0], image.shape[1]) != shape:
        image = cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return image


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


def score_from_threshold(value: float | None, threshold: float) -> float:
    if value is None:
        return 0.0
    if threshold <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * float(value) / threshold))


def hsv_hist(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def hist_similarity(a: np.ndarray, b: np.ndarray) -> float:
    value = cv2.compareHist(hsv_hist(a), hsv_hist(b), cv2.HISTCMP_CORREL)
    return max(0.0, min(1.0, (float(value) + 1.0) / 2.0))


def gray_ssim(a: np.ndarray, b: np.ndarray) -> float | None:
    gray_a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    if gray_a.shape != gray_b.shape:
        gray_b = cv2.resize(gray_b, (gray_a.shape[1], gray_a.shape[0]), interpolation=cv2.INTER_AREA)
    try:
        return float(ssim(gray_a, gray_b, data_range=255))
    except Exception:
        return None


def analyze_motion(frames: list[np.ndarray], prompt_family: str | None) -> dict[str, Any]:
    if len(frames) < 2:
        return {"status": "not_enough_frames"}

    grays = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    grays_f = [gray.astype(np.float32) / 255.0 for gray in grays]
    frame_diffs: list[float] = []
    adjacent_ssims: list[float] = []
    flow_means: list[float] = []
    flow_p95s: list[float] = []
    global_flow_means: list[float] = []
    residual_flow_means: list[float] = []
    residual_flow_p95s: list[float] = []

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
        global_flow_means.append(global_mag)
        residual_flow_means.append(float(np.mean(residual)))
        residual_flow_p95s.append(float(np.percentile(residual, 95)))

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
    global_mean = mean_or_none(global_flow_means)
    residual_mean = mean_or_none(residual_flow_means)
    residual_p95 = mean_or_none(residual_flow_p95s)
    flow_mean = mean_or_none(flow_means)
    residual_ratio = (
        float(residual_mean / (float(flow_mean) + 1e-6))
        if residual_mean is not None and flow_mean is not None
        else None
    )

    threshold = FAMILY_MOTION_THRESHOLDS.get(str(prompt_family or ""), 0.32)
    motion_activation_score = score_from_threshold(residual_p95, threshold)
    non_static_score = 100.0
    if freeze_like_ratio is not None:
        non_static_score -= 70.0 * freeze_like_ratio
    if near_duplicate_ratio is not None:
        non_static_score -= 30.0 * near_duplicate_ratio
    non_static_score = max(0.0, min(100.0, non_static_score))

    camera_only_penalty = 0.0
    camera_dominant = False
    if global_mean is not None and residual_ratio is not None:
        camera_dominant = global_mean > 0.28 and residual_ratio < 0.38
        if camera_dominant:
            camera_only_penalty = 25.0
    if str(prompt_family or "") in {"route_and_space_motion_from_image", "background_state_transition_from_image"}:
        camera_only_penalty *= 1.35

    return {
        "status": "ok",
        "threshold": threshold,
        "motion_activation_score_100": round(motion_activation_score, 4),
        "non_static_score_100": round(non_static_score, 4),
        "camera_only_penalty": round(camera_only_penalty, 4),
        "camera_dominant_motion": camera_dominant,
        "flow_mean": finite_round(flow_mean),
        "flow_p95_mean": finite_round(mean_or_none(flow_p95s)),
        "global_flow_mean": finite_round(global_mean),
        "residual_flow_mean": finite_round(residual_mean),
        "residual_flow_p95_mean": finite_round(residual_p95),
        "residual_to_total_flow_ratio": finite_round(residual_ratio),
        "frame_diff_mean": finite_round(mean_or_none(frame_diffs)),
        "adjacent_ssim_mean": finite_round(float(np.mean(valid_ssims)) if valid_ssims else None),
        "adjacent_ssim_min": finite_round(min(valid_ssims) if valid_ssims else None),
        "near_duplicate_ratio": finite_round(near_duplicate_ratio),
        "freeze_like_ratio": finite_round(freeze_like_ratio),
    }


def analyze_anchor(frames: list[np.ndarray], reference: np.ndarray | None) -> dict[str, Any]:
    if not frames:
        return {"status": "no_frames"}
    first = frames[0]
    middle = frames[len(frames) // 2]
    last = frames[-1]
    intra_hist = [hist_similarity(first, middle), hist_similarity(first, last)]
    intra_ssim = [value for value in [gray_ssim(first, middle), gray_ssim(first, last)] if value is not None]
    intra_hist_score = 100.0 * float(np.mean(intra_hist))
    intra_ssim_score = 100.0 * max(0.0, min(1.0, (float(np.mean(intra_ssim)) if intra_ssim else 0.0)))
    intra_anchor_score = 0.65 * intra_hist_score + 0.35 * intra_ssim_score

    result: dict[str, Any] = {
        "status": "ok",
        "intra_video_anchor_score_100": round(intra_anchor_score, 4),
        "first_mid_hist_similarity": finite_round(intra_hist[0]),
        "first_last_hist_similarity": finite_round(intra_hist[1]),
        "first_mid_ssim": finite_round(intra_ssim[0] if len(intra_ssim) > 0 else None),
        "first_last_ssim": finite_round(intra_ssim[1] if len(intra_ssim) > 1 else None),
    }

    if reference is not None:
        ref_hist = [hist_similarity(reference, frame) for frame in (first, middle, last)]
        ref_ssim = [value for value in [gray_ssim(reference, frame) for frame in (first, middle, last)] if value is not None]
        ref_hist_score = 100.0 * float(np.mean(ref_hist))
        ref_ssim_score = 100.0 * max(0.0, min(1.0, (float(np.mean(ref_ssim)) if ref_ssim else 0.0)))
        result.update(
            {
                "reference_anchor_score_100": round(0.8 * ref_hist_score + 0.2 * ref_ssim_score, 4),
                "reference_hist_similarity_mean": finite_round(float(np.mean(ref_hist))),
                "reference_ssim_mean": finite_round(float(np.mean(ref_ssim)) if ref_ssim else None),
            }
        )
    return result


def combine_scores(motion: dict[str, Any], anchor: dict[str, Any]) -> tuple[float, list[str]]:
    flags: list[str] = []
    motion_score = float(motion.get("motion_activation_score_100") or 0.0)
    non_static = float(motion.get("non_static_score_100") or 0.0)
    intra_anchor = float(anchor.get("intra_video_anchor_score_100") or 0.0)
    reference_anchor = anchor.get("reference_anchor_score_100")
    anchor_score = (
        0.65 * intra_anchor + 0.35 * float(reference_anchor)
        if isinstance(reference_anchor, (int, float))
        else intra_anchor
    )
    score = 0.45 * motion_score + 0.25 * non_static + 0.20 * anchor_score + 10.0
    score -= float(motion.get("camera_only_penalty") or 0.0)
    score = max(0.0, min(100.0, score))

    if motion_score < 35:
        flags.append("weak_motion_activation")
    if non_static < 55:
        flags.append("near_static_or_repeated_frames")
    if motion.get("camera_dominant_motion"):
        flags.append("camera_dominant_motion")
    if anchor_score < 45:
        flags.append("reference_or_anchor_drift")
    return round(score, 4), flags


def reliability_level(flags: list[str], sampled_frames: int, has_reference_image: bool) -> str:
    if sampled_frames < 8:
        return "low"
    if not has_reference_image:
        return "medium"
    if len(flags) >= 3:
        return "medium"
    return "high"


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.video_path is None:
        raise RuntimeError("VT2 scene-motion proxy requires video input.")

    config = runtime.get("vt2_scene_motion") if isinstance(runtime.get("vt2_scene_motion"), dict) else {}
    sample_frames = int(config.get("sample_frames") or DEFAULT_SAMPLE_FRAMES)
    resize_width = int(config.get("resize_width") or DEFAULT_RESIZE_WIDTH)

    frames, meta = read_sampled_frames(media.video_path, sample_frames=sample_frames, resize_width=resize_width)
    if not frames:
        return {
            "status": "error",
            "reason": "no_frames",
            "input_modality": "video_plus_optional_reference_image",
            "raw": {"video": meta},
        }

    first_shape = (frames[0].shape[0], frames[0].shape[1])
    reference = read_reference_image(media.image_path, resize_width=resize_width, shape=first_shape)
    motion = analyze_motion(frames, sample.get("prompt_family"))
    if motion.get("status") != "ok":
        return {
            "status": "error",
            "reason": motion.get("status"),
            "input_modality": "video_plus_optional_reference_image",
            "raw": {"video": meta},
        }

    anchor = analyze_anchor(frames, reference)
    score, flags = combine_scores(motion, anchor)
    reliability = reliability_level(flags, int(meta.get("sampled_frames") or 0), reference is not None)
    return {
        "status": "ok",
        "input_modality": "video_plus_optional_reference_image",
        "scope_note": (
            "Auxiliary VT2 low-level scene-motion proxy. It checks sampled-frame motion activation, "
            "local/residual motion versus camera-dominant motion, repeated/static frames, and simple "
            "reference/anchor preservation. It does not verify semantic action correctness, object "
            "identity, or whether the requested route/background transition happened."
        ),
        "model": {
            "toolkit": "opencv+skimage",
            "algorithm": "sampled optical-flow residual motion plus reference-anchor proxy",
        },
        "config": {
            "sample_frames": sample_frames,
            "resize_width": resize_width,
            "family_motion_thresholds": FAMILY_MOTION_THRESHOLDS,
        },
        "raw": {
            "video": meta,
            "motion": motion,
            "anchor": anchor,
            "has_reference_image": reference is not None,
        },
        "normalized_100": {
            "vt2_scene_motion_proxy_100": score,
            "motion_activation_score_100": motion["motion_activation_score_100"],
            "non_static_score_100": motion["non_static_score_100"],
            "intra_video_anchor_score_100": anchor.get("intra_video_anchor_score_100"),
            "reference_anchor_score_100": anchor.get("reference_anchor_score_100"),
        },
        "diagnostics": {
            "flags": flags,
            "flag_count": len(flags),
            "prompt_family": sample.get("prompt_family"),
            "sampled_frame_indices": meta.get("sampled_frame_indices", []),
        },
        "calibration": {
            "metric_role": "auxiliary_lowlevel_proxy_not_final_vt2_score",
            "reliability_level": reliability,
            "recommended_use": "use_as_auxiliary_screen",
            "known_limitations": [
                "does_not_verify_semantic_action_or_route_correctness",
                "camera_motion_compensation_is_approximate",
                "subtle intended motion can look low under optical flow",
                "reference_anchor_similarity is color/layout based, not identity-aware",
            ],
        },
        "paper_report": {
            "vt2_scene_motion_proxy_100": score,
            "vt2_scene_motion_proxy_flags": flags,
            "vt2_scene_motion_proxy_reliability": reliability,
            "vt2_scene_motion_proxy_recommended_use": "auxiliary_only",
        },
    }
