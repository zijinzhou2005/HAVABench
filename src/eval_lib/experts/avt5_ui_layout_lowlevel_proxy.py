from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval_lib.video_io import PreparedMedia


DEFAULT_SAMPLE_FRAMES = 32
DEFAULT_RESIZE_WIDTH = 320


FAMILY_HINTS: dict[str, dict[str, float]] = {
    "game_hud": {"text": 0.018, "rect": 0.022, "zones": 4},
    "live_stream_overlay": {"text": 0.020, "rect": 0.016, "zones": 3},
    "phone_app_interface": {"text": 0.018, "rect": 0.024, "zones": 4},
    "video_player_or_presentation": {"text": 0.015, "rect": 0.020, "zones": 3},
    "coding_ide_terminal": {"text": 0.026, "rect": 0.018, "zones": 4},
    "dashboard_chart_screen": {"text": 0.020, "rect": 0.028, "zones": 4},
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


def score_ratio(value: float | None, target: float) -> float:
    if value is None or target <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * float(value) / target))


def coefficient_of_variation(values: list[float]) -> float | None:
    if not values:
        return None
    mean = float(np.mean(values))
    if mean <= 1e-8:
        return None
    return float(np.std(values) / mean)


def edge_map(gray: np.ndarray) -> np.ndarray:
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.Canny(gray, 60, 160)


def textlike_mask(gray: np.ndarray) -> np.ndarray:
    # High-frequency small components are a weak OCR-free proxy for labels,
    # terminal text, HUD numbers, and screen captions.
    tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_kernel)
    _, mask = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2)))
    return mask


def component_stats(mask: np.ndarray) -> dict[str, Any]:
    height, width = mask.shape[:2]
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small_text_components = 0
    text_area = 0
    for idx in range(1, num_labels):
        x, y, w, h, area = stats[idx]
        if area < 4 or area > max(2000, 0.04 * width * height):
            continue
        aspect = w / max(1, h)
        if 2 <= h <= max(14, int(height * 0.055)) and 2 <= w <= max(80, int(width * 0.45)) and 0.15 <= aspect <= 18:
            small_text_components += 1
            text_area += int(area)
    return {
        "text_component_count": small_text_components,
        "text_component_area_ratio": text_area / float(width * height),
    }


def rectangle_stats(edges: np.ndarray) -> dict[str, Any]:
    height, width = edges.shape[:2]
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rect_count = 0
    rect_area = 0.0
    long_line_count = 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < 20:
            continue
        aspect = w / max(1, h)
        if (w >= width * 0.18 and h <= height * 0.08) or (h >= height * 0.18 and w <= width * 0.08):
            long_line_count += 1
        if area >= 0.002 * width * height and 0.18 <= aspect <= 8.0:
            approx = cv2.approxPolyDP(contour, 0.035 * cv2.arcLength(contour, True), True)
            if len(approx) >= 4:
                rect_count += 1
                rect_area += area
    return {
        "rectangular_component_count": rect_count,
        "rectangular_component_area_ratio": rect_area / float(width * height),
        "long_line_count": long_line_count,
    }


def zone_activity(values: np.ndarray, rows: int = 3, cols: int = 3) -> tuple[int, list[float]]:
    height, width = values.shape[:2]
    activity: list[float] = []
    for row in range(rows):
        y0 = int(round(row * height / rows))
        y1 = int(round((row + 1) * height / rows))
        for col in range(cols):
            x0 = int(round(col * width / cols))
            x1 = int(round((col + 1) * width / cols))
            activity.append(float(np.mean(values[y0:y1, x0:x1] > 0)))
    active = sum(1 for value in activity if value >= 0.015)
    return active, activity


def adjacent_iou(binary_maps: list[np.ndarray]) -> list[float]:
    values: list[float] = []
    for prev, curr in zip(binary_maps, binary_maps[1:]):
        prev_bool = prev > 0
        curr_bool = curr > 0
        union = np.logical_or(prev_bool, curr_bool).sum()
        if union == 0:
            continue
        values.append(float(np.logical_and(prev_bool, curr_bool).sum() / union))
    return values


def analyze_ui(frames: list[np.ndarray], prompt_family: str) -> dict[str, Any]:
    if len(frames) < 2:
        return {"status": "not_enough_frames"}

    hints = FAMILY_HINTS.get(prompt_family, {"text": 0.018, "rect": 0.020, "zones": 3})
    edge_densities: list[float] = []
    text_area_ratios: list[float] = []
    text_counts: list[float] = []
    rect_area_ratios: list[float] = []
    rect_counts: list[float] = []
    long_line_counts: list[float] = []
    active_zones: list[float] = []
    edge_maps: list[np.ndarray] = []
    text_masks: list[np.ndarray] = []

    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        edges = edge_map(gray)
        text_mask = textlike_mask(gray)
        edge_maps.append(edges)
        text_masks.append(text_mask)
        edge_densities.append(float(np.mean(edges > 0)))
        text_stats = component_stats(text_mask)
        rect_stats = rectangle_stats(edges)
        zone_count, _ = zone_activity(np.maximum(edges, text_mask))
        text_area_ratios.append(float(text_stats["text_component_area_ratio"]))
        text_counts.append(float(text_stats["text_component_count"]))
        rect_area_ratios.append(float(rect_stats["rectangular_component_area_ratio"]))
        rect_counts.append(float(rect_stats["rectangular_component_count"]))
        long_line_counts.append(float(rect_stats["long_line_count"]))
        active_zones.append(float(zone_count))

    edge_iou = adjacent_iou(edge_maps)
    text_iou = adjacent_iou(text_masks)
    text_density = float(np.median(text_area_ratios))
    rect_density = float(np.median(rect_area_ratios))
    zone_mean = float(np.mean(active_zones))
    edge_mean = float(np.mean(edge_densities))
    text_cv = coefficient_of_variation(text_counts)
    rect_cv = coefficient_of_variation(rect_counts)
    edge_cv = coefficient_of_variation(edge_densities)
    edge_iou_mean = float(np.mean(edge_iou)) if edge_iou else None
    text_iou_mean = float(np.mean(text_iou)) if text_iou else None

    text_score = 0.65 * score_ratio(text_density, hints["text"]) + 0.35 * score_ratio(float(np.median(text_counts)), 18)
    structure_score = (
        0.50 * score_ratio(rect_density, hints["rect"])
        + 0.25 * score_ratio(float(np.median(rect_counts)), 8)
        + 0.25 * score_ratio(float(np.median(long_line_counts)), 4)
    )
    zone_score = score_ratio(zone_mean, hints["zones"])

    stability_penalty = 0.0
    if edge_cv is not None:
        stability_penalty += min(30.0, 75.0 * edge_cv)
    if text_cv is not None:
        stability_penalty += min(25.0, 35.0 * text_cv)
    if rect_cv is not None:
        stability_penalty += min(25.0, 35.0 * rect_cv)
    if edge_iou_mean is not None and edge_iou_mean < 0.16:
        stability_penalty += 15.0
    if text_iou_mean is not None and text_iou_mean < 0.08:
        stability_penalty += 10.0
    stability_score = max(0.0, min(100.0, 100.0 - stability_penalty))

    lowlevel_score = (
        0.30 * text_score
        + 0.30 * structure_score
        + 0.20 * zone_score
        + 0.20 * stability_score
    )
    lowlevel_score = max(0.0, min(100.0, lowlevel_score))

    flags: list[str] = []
    if text_score < 35:
        flags.append("weak_textlike_or_label_evidence")
    if structure_score < 35:
        flags.append("weak_panel_or_control_structure")
    if zone_score < 35:
        flags.append("localized_or_missing_ui_layer")
    if stability_score < 55:
        flags.append("unstable_ui_lowlevel_features")
    if edge_mean < 0.025 and text_density < 0.006 and rect_density < 0.006:
        flags.append("ordinary_scene_no_ui_evidence")

    return {
        "status": "ok",
        "family": prompt_family,
        "ui_lowlevel_proxy_100": round(lowlevel_score, 4),
        "textlike_score_100": round(text_score, 4),
        "structure_score_100": round(structure_score, 4),
        "zone_coverage_score_100": round(zone_score, 4),
        "layout_stability_score_100": round(stability_score, 4),
        "flags": flags,
        "metrics": {
            "edge_density_mean": finite_round(edge_mean),
            "edge_density_cv": finite_round(edge_cv),
            "text_component_area_ratio_median": finite_round(text_density),
            "text_component_count_median": finite_round(float(np.median(text_counts))),
            "text_component_count_cv": finite_round(text_cv),
            "rectangular_component_area_ratio_median": finite_round(rect_density),
            "rectangular_component_count_median": finite_round(float(np.median(rect_counts))),
            "rectangular_component_count_cv": finite_round(rect_cv),
            "long_line_count_median": finite_round(float(np.median(long_line_counts))),
            "active_zone_count_mean": finite_round(zone_mean),
            "edge_adjacent_iou_mean": finite_round(edge_iou_mean),
            "text_adjacent_iou_mean": finite_round(text_iou_mean),
        },
        "thresholds": {
            "target_text_area_ratio": hints["text"],
            "target_rect_area_ratio": hints["rect"],
            "target_active_zones": hints["zones"],
        },
    }


def reliability_level(flags: list[str], sampled_frames: int) -> str:
    if sampled_frames < 8:
        return "low"
    if len(flags) >= 3:
        return "medium"
    return "high"


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.video_path is None:
        raise RuntimeError("AVT5 UI layout low-level proxy requires video input.")

    config = runtime.get("avt5_ui_layout") if isinstance(runtime.get("avt5_ui_layout"), dict) else {}
    if not bool(config.get("enabled", True)):
        return {
            "status": "skipped_disabled",
            "input_modality": "video_only",
            "scope_note": "AVT5 low-level UI-layout proxy is disabled by runtime config.",
        }
    sample_frames = int(config.get("sample_frames") or DEFAULT_SAMPLE_FRAMES)
    resize_width = int(config.get("resize_width") or DEFAULT_RESIZE_WIDTH)

    frames, meta = read_sampled_frames(media.video_path, sample_frames=sample_frames, resize_width=resize_width)
    analysis = analyze_ui(frames, str(sample.get("prompt_family") or ""))
    if analysis.get("status") != "ok":
        return {
            "status": "error",
            "reason": analysis.get("status"),
            "input_modality": "video_only",
            "scope_note": "AVT5 low-level UI-layout proxy could not decode enough frames.",
            "raw": {"video": meta},
        }

    flags = list(analysis["flags"])
    score = float(analysis["ui_lowlevel_proxy_100"])
    reliability = reliability_level(flags, int(meta.get("sampled_frames") or 0))
    return {
        "status": "ok",
        "input_modality": "video_only",
        "scope_note": (
            "Auxiliary AVT5 low-level UI-layout proxy. It screens for UI-like text regions, "
            "rectangular panels/controls, multi-zone screen activity, and temporal stability. "
            "It does not OCR exact labels, identify semantic UI type robustly, or judge audio/action integration."
        ),
        "model": {
            "toolkit": "opencv",
            "algorithm": "sampled-frame textlike/rectangle/zone/stability proxy",
        },
        "config": {
            "sample_frames": sample_frames,
            "resize_width": resize_width,
            "family_hints": FAMILY_HINTS.get(str(sample.get("prompt_family") or ""), {}),
        },
        "raw": {
            "video": meta,
            "analysis": {
                "metrics": analysis["metrics"],
                "thresholds": analysis["thresholds"],
                "prompt_family": sample.get("prompt_family"),
            },
        },
        "normalized_100": {
            "ui_lowlevel_proxy_100": round(score, 4),
            "textlike_score_100": analysis["textlike_score_100"],
            "structure_score_100": analysis["structure_score_100"],
            "zone_coverage_score_100": analysis["zone_coverage_score_100"],
            "layout_stability_score_100": analysis["layout_stability_score_100"],
        },
        "diagnostics": {
            "flags": flags,
            "flag_count": len(flags),
            "prompt_family": sample.get("prompt_family"),
            "sampled_frame_indices": meta.get("sampled_frame_indices", []),
        },
        "calibration": {
            "metric_role": "auxiliary_lowlevel_proxy_not_final_avt5_score",
            "reliability_level": reliability,
            "recommended_use": "use_as_auxiliary_screen",
            "known_limitations": [
                "does_not_perform_ocr_or_exact_label_matching",
                "does_not_verify_ui_family_semantics_robustly",
                "does_not_judge_audio_action_ui_integration",
                "high_texture_backgrounds_can_look_ui_like",
            ],
        },
        "paper_report": {
            "avt5_ui_layout_lowlevel_proxy_100": round(score, 4),
            "avt5_ui_layout_lowlevel_textlike_100": analysis["textlike_score_100"],
            "avt5_ui_layout_lowlevel_structure_100": analysis["structure_score_100"],
            "avt5_ui_layout_lowlevel_stability_100": analysis["layout_stability_score_100"],
            "avt5_ui_layout_lowlevel_flags": flags,
            "avt5_ui_layout_lowlevel_reliability": reliability,
            "avt5_ui_layout_lowlevel_recommended_use": "auxiliary_only",
        },
    }
