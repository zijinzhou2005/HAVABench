from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from eval_lib.experts.text_matching import (
    character_error_rate,
    extract_visible_text_target,
    normalize_text,
)
from eval_lib.video_io import PreparedMedia


@lru_cache(maxsize=2)
def load_paddleocr(lang: str, use_gpu: bool):
    from paddleocr import PaddleOCR

    try:
        return PaddleOCR(use_angle_cls=True, lang=lang, use_gpu=use_gpu, show_log=False)
    except TypeError:
        # Newer PaddleOCR releases occasionally change constructor flags.
        return PaddleOCR(use_angle_cls=True, lang=lang, use_gpu=use_gpu)


def get_ocr_config(runtime: dict) -> dict:
    config = dict(runtime.get("ocr") or {})
    config.setdefault("backend", os.getenv("HAVA_OCR_BACKEND", "paddleocr"))
    config.setdefault("lang", os.getenv("HAVA_OCR_LANG", "ch"))
    config.setdefault("use_gpu", os.getenv("HAVA_OCR_GPU", "1") != "0")
    config.setdefault("max_frames", int(os.getenv("HAVA_OCR_MAX_FRAMES", "12")))
    config.setdefault("min_confidence", float(os.getenv("HAVA_OCR_MIN_CONF", "0.35")))
    return config


def sample_frame_indices(total_frames: int, max_frames: int) -> list[int]:
    if total_frames <= 0:
        return []
    if total_frames <= max_frames:
        return list(range(total_frames))
    if max_frames <= 1:
        return [0]
    return sorted(
        {
            round(index * (total_frames - 1) / (max_frames - 1))
            for index in range(max_frames)
        }
    )


def flatten_paddleocr_result(raw_result) -> list[dict]:
    flattened: list[dict] = []

    def visit(node):
        if not node:
            return
        if (
            isinstance(node, (list, tuple))
            and len(node) >= 2
            and isinstance(node[1], (list, tuple))
            and len(node[1]) >= 2
            and isinstance(node[1][0], str)
        ):
            text = node[1][0]
            try:
                confidence = float(node[1][1])
            except (TypeError, ValueError):
                confidence = None
            flattened.append(
                {
                    "text": text,
                    "confidence": confidence,
                    "box": node[0],
                }
            )
            return
        if isinstance(node, (list, tuple)):
            for child in node:
                visit(child)

    visit(raw_result)
    return flattened


def run_ocr_on_video(video_path: Path, runtime: dict) -> dict:
    import cv2

    config = get_ocr_config(runtime)
    if str(config["backend"]) != "paddleocr":
        raise RuntimeError(f"Unsupported OCR backend: {config['backend']}")

    ocr = load_paddleocr(str(config["lang"]), bool(config["use_gpu"]))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    frame_indices = sample_frame_indices(total_frames, int(config["max_frames"]))
    frame_results: list[dict] = []
    for frame_index in frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None:
            frame_results.append({"frame_index": frame_index, "status": "decode_error", "texts": []})
            continue
        try:
            raw = ocr.ocr(frame, cls=True)
        except TypeError:
            raw = ocr.ocr(frame)
        texts = [
            item
            for item in flatten_paddleocr_result(raw)
            if item.get("confidence") is None or item["confidence"] >= float(config["min_confidence"])
        ]
        frame_results.append({"frame_index": frame_index, "status": "ok", "texts": texts})

    capture.release()
    return {
        "backend": "paddleocr",
        "lang": config["lang"],
        "use_gpu": config["use_gpu"],
        "sampled_frames": frame_indices,
        "frames": frame_results,
    }


def score_visible_text(sample: dict, ocr_result: dict) -> dict:
    target = extract_visible_text_target(sample.get("prompt"))
    all_texts: list[str] = []
    matched_frames = 0
    readable_frames = 0
    for frame in ocr_result.get("frames", []):
        texts = [entry.get("text", "") for entry in frame.get("texts", []) if entry.get("text")]
        if texts:
            readable_frames += 1
        joined = " ".join(texts)
        all_texts.append(joined)
        if target and normalize_text(target) and normalize_text(target) in normalize_text(joined):
            matched_frames += 1

    sampled = max(1, len(ocr_result.get("frames", [])))
    coverage_100 = 100.0 * readable_frames / sampled
    match_coverage_100 = 100.0 * matched_frames / sampled
    best_similarity_100 = None
    if target:
        similarities = [
            character_error_rate(target, text).get("similarity_100")
            for text in all_texts
            if text.strip()
        ]
        if similarities:
            best_similarity_100 = max(similarities)

    if target:
        final_score_100 = max(match_coverage_100, best_similarity_100 or 0.0)
    else:
        final_score_100 = coverage_100

    return {
        "target_text": target,
        "readable_frame_count": readable_frames,
        "matched_frame_count": matched_frames,
        "sampled_frame_count": sampled,
        "readable_coverage_100": coverage_100,
        "exact_match_coverage_100": match_coverage_100,
        "best_text_similarity_100": best_similarity_100,
        "final_score_100": final_score_100,
        "recognized_texts": [text for text in all_texts if text.strip()][:40],
    }


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.video_path is None:
        return {
            "status": "skipped_invalid_modality",
            "reason": "OCR requires video input.",
            "input_modality": media.modality,
        }
    try:
        ocr_result = run_ocr_on_video(media.video_path, runtime)
    except Exception as exc:
        return {
            "status": "error",
            "input_modality": "video",
            "error": f"{type(exc).__name__}: {exc}",
        }
    scoring = score_visible_text(sample, ocr_result)
    return {
        "status": "ok",
        "input_modality": "video",
        "scope_note": (
            "OCR is an auxiliary visible-text diagnostic. It checks readable text, "
            "exact text matching, and temporal coverage; semantic integration still "
            "requires MLLM judgment."
        ),
        "ocr": ocr_result,
        "scoring": scoring,
        "normalized_100": {
            "ocr_visible_text_100": scoring.get("final_score_100"),
            "ocr_readable_coverage_100": scoring.get("readable_coverage_100"),
            "ocr_exact_match_coverage_100": scoring.get("exact_match_coverage_100"),
        },
        "paper_report": {
            "ocr_visible_text_100": scoring.get("final_score_100"),
        },
    }
