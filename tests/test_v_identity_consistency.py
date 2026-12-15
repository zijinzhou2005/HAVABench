from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from eval_lib.experts.v_identity_consistency import FaceTrackObservation, evaluate


def _observation(frame_index: int) -> FaceTrackObservation:
    return FaceTrackObservation(
        frame_index=frame_index,
        timestamp_sec=float(frame_index),
        bbox=(0.0, 0.0, 10.0, 10.0),
        det_score=0.9,
        center_score=0.9,
        area_ratio=0.2,
        quality_score=0.8,
        embedding=(1.0, 0.0),
    )


def test_insufficient_face_track_is_unjudgeable_not_process_error() -> None:
    runtime = {
        "insightface": {
            "root_dir": "/unused",
            "model_pack": "buffalo_l",
            "det_size": 640,
            "det_thresh": 0.5,
            "providers": ["CPUExecutionProvider"],
            "max_sampled_frames": 24,
            "min_valid_frames": 3,
        }
    }
    media = SimpleNamespace(video_path=Path("/unused/video.mp4"))
    track = {
        "sampled_frames": 24,
        "observations": [_observation(0), _observation(1)],
        "frame_indices": list(range(24)),
        "dropped_frame_indices": list(range(2, 24)),
        "fps": 24.0,
        "video_path": str(media.video_path),
    }

    with (
        patch(
            "eval_lib.experts.v_identity_consistency.require_local_model_pack"
        ),
        patch(
            "eval_lib.experts.v_identity_consistency.load_face_analysis",
            return_value=object(),
        ),
        patch(
            "eval_lib.experts.v_identity_consistency.collect_primary_face_track",
            return_value=track,
        ),
    ):
        result = evaluate({}, media, runtime)

    assert result["status"] == "unjudgeable_no_eligible_face_track"
    assert result["reason"] == "insufficient_valid_face_track"
