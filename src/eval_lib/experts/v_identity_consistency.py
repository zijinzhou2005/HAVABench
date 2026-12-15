from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from eval_lib.experts.insightface_runtime import load_face_analysis, require_local_model_pack
from eval_lib.scoring import linear_scale_to_percent_100, weighted_average_100
from eval_lib.video_io import PreparedMedia


IDENTITY_WEIGHTS = {
    "reference_mean_100": 0.50,
    "reference_p10_100": 0.20,
    "adjacent_mean_100": 0.20,
    "coverage_100": 0.10,
}

REFERENCE_MEAN_RANGE = (0.25, 0.60)
REFERENCE_P10_RANGE = (0.15, 0.55)
ADJACENT_MEAN_RANGE = (0.30, 0.70)


@dataclass(frozen=True)
class FaceTrackObservation:
    frame_index: int
    timestamp_sec: float
    bbox: tuple[float, float, float, float]
    det_score: float
    center_score: float
    area_ratio: float
    quality_score: float
    embedding: tuple[float, ...]


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.video_path is None:
        raise RuntimeError("V1_Visual_Temporal_Consistency requires video input.")

    config = runtime.get("insightface") or {}
    root_dir = Path(config["root_dir"])
    require_local_model_pack(root_dir=root_dir, model_pack=str(config["model_pack"]))
    analysis_app = load_face_analysis(
        root_dir=str(root_dir),
        model_pack=str(config["model_pack"]),
        det_size=int(config["det_size"]),
        det_thresh=float(config["det_thresh"]),
        providers=tuple(config.get("providers") or ("CPUExecutionProvider",)),
    )

    track = collect_primary_face_track(
        video_path=media.video_path,
        analysis_app=analysis_app,
        max_sampled_frames=int(config["max_sampled_frames"]),
    )
    sampled_frames = track["sampled_frames"]
    observations = track["observations"]
    min_valid_frames = int(config["min_valid_frames"])

    if sampled_frames == 0:
        return {
            "status": "error",
            "reason": "no_decodable_frames",
            "input_modality": "video_only",
            "diagnostics": build_track_diagnostics(track, observations),
        }

    if len(observations) < min_valid_frames:
        return {
            "status": "unjudgeable_no_eligible_face_track",
            "reason": "insufficient_valid_face_track",
            "input_modality": "video_only",
            "diagnostics": build_track_diagnostics(track, observations),
        }

    reference_embedding = build_reference_embedding(observations)
    reference_cosines = [cosine_similarity(reference_embedding, observation.embedding) for observation in observations]
    adjacent_cosines = [
        cosine_similarity(observations[idx - 1].embedding, observations[idx].embedding)
        for idx in range(1, len(observations))
    ]

    reference_mean = average(reference_cosines)
    reference_p10 = percentile(reference_cosines, 10.0)
    adjacent_mean = average(adjacent_cosines) if adjacent_cosines else reference_mean
    coverage = len(observations) / sampled_frames

    reference_mean_100 = linear_scale_to_percent_100(reference_mean, *REFERENCE_MEAN_RANGE)
    reference_p10_100 = linear_scale_to_percent_100(reference_p10, *REFERENCE_P10_RANGE)
    adjacent_mean_100 = linear_scale_to_percent_100(adjacent_mean, *ADJACENT_MEAN_RANGE)
    coverage_100 = coverage * 100.0
    final_score_100 = weighted_average_100(
        {
            "reference_mean_100": reference_mean_100,
            "reference_p10_100": reference_p10_100,
            "adjacent_mean_100": adjacent_mean_100,
            "coverage_100": coverage_100,
        },
        IDENTITY_WEIGHTS,
    )
    calibration = build_calibration_metadata(
        sample=sample,
        final_score_100=final_score_100,
        sampled_frames=sampled_frames,
        valid_track_frames=len(observations),
        coverage=coverage,
        reference_mean=reference_mean,
        reference_p10=reference_p10,
        adjacent_mean=adjacent_mean,
    )

    return {
        "status": "ok",
        "input_modality": "video_only",
        "model": {
            "toolkit": "insightface",
            "recognition_family": "arcface",
            "model_pack": config["model_pack"],
        },
        "weights": IDENTITY_WEIGHTS,
        "normalization_ranges": {
            "reference_mean": list(REFERENCE_MEAN_RANGE),
            "reference_p10": list(REFERENCE_P10_RANGE),
            "adjacent_mean": list(ADJACENT_MEAN_RANGE),
        },
        "raw": {
            "sampled_frames": sampled_frames,
            "valid_track_frames": len(observations),
            "coverage": coverage,
            "reference_mean_cosine": reference_mean,
            "reference_p10_cosine": reference_p10,
            "reference_min_cosine": min(reference_cosines),
            "adjacent_mean_cosine": adjacent_mean,
            "reference_cosines": reference_cosines,
            "adjacent_cosines": adjacent_cosines,
        },
        "normalized_100": {
            "reference_mean_100": reference_mean_100,
            "reference_p10_100": reference_p10_100,
            "adjacent_mean_100": adjacent_mean_100,
            "coverage_100": coverage_100,
            "final_score_100": final_score_100,
        },
        "calibration": calibration,
        "paper_report": {
            "v_visual_temporal_face_consistency_100": final_score_100,
            "v_visual_temporal_face_consistency_proxy_100": final_score_100,
            "v_visual_temporal_face_consistency_proxy_reliability": calibration["reliability_level"],
            "v_visual_temporal_face_consistency_proxy_recommended_use": calibration["recommended_use"],
        },
        "diagnostics": {
            "sampled_frame_indices": track["frame_indices"],
            "valid_track_frame_indices": [observation.frame_index for observation in observations],
            "dropped_frame_indices": track["dropped_frame_indices"],
        },
    }



def build_calibration_metadata(
    *,
    sample: dict,
    final_score_100: float,
    sampled_frames: int,
    valid_track_frames: int,
    coverage: float,
    reference_mean: float,
    reference_p10: float,
    adjacent_mean: float,
) -> dict:
    prompt_family = str(sample.get("prompt_family") or "")
    flags: list[str] = []
    if coverage < 0.50:
        flags.append("low_face_track_coverage")
    elif coverage < 0.75:
        flags.append("moderate_face_track_coverage")
    if valid_track_frames < 8:
        flags.append("few_valid_face_frames")
    if reference_mean - reference_p10 > 0.35:
        flags.append("large_reference_tail_drop")
    if reference_p10 < 0.15:
        flags.append("very_low_worst_case_similarity")
    if prompt_family in {"occlusion_reappearance_consistency", "viewpoint_reappearance_consistency"}:
        flags.append("pose_or_occlusion_sensitive_family")

    needs_confirmation = bool(
        flags
        and (
            final_score_100 < 75.0
            or "low_face_track_coverage" in flags
            or "pose_or_occlusion_sensitive_family" in flags
        )
    )
    if coverage < 0.50 or valid_track_frames < 8:
        reliability_level = "low"
    elif needs_confirmation:
        reliability_level = "medium"
    else:
        reliability_level = "high"

    if reliability_level == "high":
        recommended_use = "use_as_auxiliary"
    else:
        recommended_use = "requires_visual_confirmation"

    return {
        "metric_role": "auxiliary_face_track_proxy_not_final_metric_score",
        "recommended_use": recommended_use,
        "reliability_level": reliability_level,
        "calibration_flags": flags,
        "prompt_family": prompt_family,
        "sampled_frames": sampled_frames,
        "valid_track_frames": valid_track_frames,
        "coverage": coverage,
        "reference_mean_cosine": reference_mean,
        "reference_p10_cosine": reference_p10,
        "adjacent_mean_cosine": adjacent_mean,
        "final_score_100": final_score_100,
        "interpretation": (
            "Low or medium reliability cases should be checked with a visual/Gemini audit before treating "
            "the face-track score as evidence of V1 identity drift, especially for viewpoint or occlusion prompts."
        ),
    }

def collect_primary_face_track(video_path: Path, analysis_app, max_sampled_frames: int) -> dict:
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_indices = sample_frame_indices(total_frames, max_sampled_frames)
    observations: list[FaceTrackObservation] = []
    dropped_frame_indices: list[int] = []
    previous_observation: FaceTrackObservation | None = None

    for frame_index in frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None:
            dropped_frame_indices.append(frame_index)
            continue

        faces = analysis_app.get(frame)
        if not faces:
            dropped_frame_indices.append(frame_index)
            continue

        selected = select_primary_face(
            faces=faces,
            frame_width=int(frame.shape[1]),
            frame_height=int(frame.shape[0]),
            previous_observation=previous_observation,
        )
        if selected is None:
            dropped_frame_indices.append(frame_index)
            continue

        timestamp_sec = (frame_index / fps) if fps > 0 else float(frame_index)
        observation = FaceTrackObservation(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            bbox=selected["bbox"],
            det_score=selected["det_score"],
            center_score=selected["center_score"],
            area_ratio=selected["area_ratio"],
            quality_score=selected["quality_score"],
            embedding=tuple(np.asarray(selected["embedding"], dtype=np.float32).tolist()),
        )
        observations.append(observation)
        previous_observation = observation

    capture.release()
    return {
        "video_path": str(video_path),
        "sampled_frames": len(frame_indices),
        "frame_indices": frame_indices,
        "fps": fps,
        "observations": observations,
        "dropped_frame_indices": dropped_frame_indices,
    }


def build_track_diagnostics(track: dict, observations: list[FaceTrackObservation]) -> dict:
    return {
        "video_path": track["video_path"],
        "sampled_frames": track["sampled_frames"],
        "sampled_frame_indices": track["frame_indices"],
        "fps": track["fps"],
        "dropped_frame_indices": track["dropped_frame_indices"],
        "valid_track_frame_indices": [observation.frame_index for observation in observations],
    }


def sample_frame_indices(total_frames: int, max_sampled_frames: int) -> list[int]:
    if total_frames <= 0:
        return []
    if total_frames <= max_sampled_frames:
        return list(range(total_frames))
    if max_sampled_frames <= 1:
        return [0]
    return sorted(
        {
            round(index * (total_frames - 1) / (max_sampled_frames - 1))
            for index in range(max_sampled_frames)
        }
    )


def select_primary_face(
    faces: list,
    frame_width: int,
    frame_height: int,
    previous_observation: FaceTrackObservation | None,
) -> dict | None:
    import numpy as np

    best_candidate: dict | None = None
    best_score = -1.0

    for face in faces:
        bbox_values = np.asarray(face.bbox, dtype=np.float32).reshape(-1)
        if bbox_values.shape[0] < 4:
            continue
        bbox = tuple(float(value) for value in bbox_values[:4])
        embedding = normalize_embedding(np.asarray(face.embedding, dtype=np.float32))
        det_score = float(face.det_score)
        area_ratio = compute_area_ratio(bbox, frame_width, frame_height)
        center_score = compute_center_score(bbox, frame_width, frame_height)
        quality_score = (0.50 * det_score) + (0.30 * min(1.0, area_ratio / 0.08)) + (0.20 * center_score)

        if previous_observation is None:
            track_score = quality_score
        else:
            embedding_similarity = cosine_similarity(previous_observation.embedding, embedding)
            iou = bbox_iou(previous_observation.bbox, bbox)
            track_score = (
                (0.65 * max(0.0, embedding_similarity))
                + (0.20 * iou)
                + (0.10 * center_score)
                + (0.05 * det_score)
            )

        candidate = {
            "bbox": bbox,
            "embedding": embedding,
            "det_score": det_score,
            "center_score": center_score,
            "area_ratio": area_ratio,
            "quality_score": quality_score,
        }
        if track_score > best_score:
            best_score = track_score
            best_candidate = candidate

    return best_candidate


def build_reference_embedding(observations: list[FaceTrackObservation]) -> tuple[float, ...]:
    import numpy as np

    top_k = min(5, len(observations))
    selected = sorted(observations, key=lambda item: item.quality_score, reverse=True)[:top_k]
    stacked = np.stack([np.asarray(observation.embedding, dtype=np.float32) for observation in selected], axis=0)
    averaged = stacked.mean(axis=0)
    normalized = normalize_embedding(averaged)
    return tuple(float(value) for value in normalized)


def normalize_embedding(embedding) -> tuple[float, ...]:
    import numpy as np

    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 0:
        raise ValueError("Encountered zero-norm face embedding.")
    return tuple((vector / norm).tolist())


def cosine_similarity(left_embedding, right_embedding) -> float:
    import numpy as np

    left = np.asarray(left_embedding, dtype=np.float32).reshape(-1)
    right = np.asarray(right_embedding, dtype=np.float32).reshape(-1)
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def compute_area_ratio(bbox: tuple[float, float, float, float], frame_width: int, frame_height: int) -> float:
    x1, y1, x2, y2 = bbox
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    if frame_width <= 0 or frame_height <= 0:
        return 0.0
    return float((width * height) / float(frame_width * frame_height))


def compute_center_score(bbox: tuple[float, float, float, float], frame_width: int, frame_height: int) -> float:
    x1, y1, x2, y2 = bbox
    if frame_width <= 0 or frame_height <= 0:
        return 0.0
    center_x = ((x1 + x2) / 2.0) / frame_width
    center_y = ((y1 + y2) / 2.0) / frame_height
    distance = math.sqrt(((center_x - 0.5) ** 2) + ((center_y - 0.5) ** 2))
    max_distance = math.sqrt((0.5**2) + (0.5**2))
    return max(0.0, 1.0 - (distance / max_distance))


def bbox_iou(
    left_bbox: tuple[float, float, float, float],
    right_bbox: tuple[float, float, float, float],
) -> float:
    left_x1, left_y1, left_x2, left_y2 = left_bbox
    right_x1, right_y1, right_x2, right_y2 = right_bbox
    inter_x1 = max(left_x1, right_x1)
    inter_y1 = max(left_y1, right_y1)
    inter_x2 = min(left_x2, right_x2)
    inter_y2 = min(left_y2, right_y2)
    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    intersection = inter_width * inter_height
    left_area = max(0.0, left_x2 - left_x1) * max(0.0, left_y2 - left_y1)
    right_area = max(0.0, right_x2 - right_x1) * max(0.0, right_y2 - right_y1)
    union = left_area + right_area - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def average(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def percentile(values: list[float], q: float) -> float | None:
    import numpy as np

    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float32), q))
