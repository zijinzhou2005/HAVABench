from __future__ import annotations

import math
import importlib.util
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval_lib.video_io import PreparedMedia
from eval_lib.visible_text_judge import (
    extract_required_text,
    normalize_visible_text,
    score_visible_text_extraction,
)


DEFAULT_SAMPLE_FRAMES = 16
DEFAULT_RESIZE_WIDTH = 960
DEFAULT_LANGS = "eng+chi_sim"
DEFAULT_PSM = "6"
DEFAULT_TIMEOUT_SEC = 20
SUPPORTED_ENGINES = {"auto", "tesseract", "pytesseract", "easyocr", "paddleocr"}
AUTO_ENGINE_ORDER = ("tesseract", "pytesseract", "easyocr", "paddleocr")


def frame_indices(total_frames: int, requested: int) -> list[int]:
    if total_frames <= 0:
        return []
    count = min(total_frames, max(1, requested))
    return sorted({int(round(value)) for value in np.linspace(0, total_frames - 1, count)})


def resize_frame(frame: np.ndarray, resize_width: int) -> np.ndarray:
    if resize_width <= 0 or frame.shape[1] <= resize_width:
        return frame
    scale = resize_width / frame.shape[1]
    height = max(1, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, (resize_width, height), interpolation=cv2.INTER_CUBIC)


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
    kept_indices: list[int] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frames.append(resize_frame(frame, resize_width))
        kept_indices.append(idx)
    cap.release()
    return frames, {
        "fps": round(fps, 4),
        "reported_frame_count": total_frames,
        "width": width,
        "height": height,
        "duration_sec": round(total_frames / fps, 4) if fps > 0 else None,
        "sampled_frames": len(frames),
        "sampled_frame_indices": kept_indices,
    }


def preprocess_for_ocr(frame_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=7)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )


def clean_ocr_text(text: str) -> str:
    return " ".join(text.replace("\x0c", " ").split())


def find_tesseract_binary(config: dict[str, Any]) -> str | None:
    explicit = str(config.get("bin") or "").strip()
    if explicit:
        return explicit if Path(explicit).exists() else shutil.which(explicit)
    return shutil.which("tesseract")


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def ocr_backend_probe(config: dict[str, Any]) -> dict[str, Any]:
    binary = find_tesseract_binary(config)
    pytesseract_installed = module_available("pytesseract")
    easyocr_installed = module_available("easyocr")
    paddleocr_installed = module_available("paddleocr")
    backends = [
        {
            "engine": "tesseract",
            "ready": bool(binary),
            "package_available": True,
            "binary": binary,
            "missing": None if binary else "tesseract binary not found",
            "note": "CLI tesseract OCR; requires language packs for requested langs.",
        },
        {
            "engine": "pytesseract",
            "ready": bool(pytesseract_installed and binary),
            "package_available": pytesseract_installed,
            "binary": binary,
            "missing": (
                None
                if pytesseract_installed and binary
                else "pytesseract package and tesseract binary are both required"
            ),
            "note": "Python wrapper over local tesseract; does not remove the binary/language-pack requirement.",
        },
        {
            "engine": "easyocr",
            "ready": easyocr_installed,
            "package_available": easyocr_installed,
            "binary": None,
            "missing": None if easyocr_installed else "easyocr package not installed",
            "note": "Optional EasyOCR backend; model files must already exist because runtime downloads are disabled.",
        },
        {
            "engine": "paddleocr",
            "ready": paddleocr_installed,
            "package_available": paddleocr_installed,
            "binary": None,
            "missing": None if paddleocr_installed else "paddleocr package not installed",
            "note": "Optional PaddleOCR backend; local model availability is checked at runtime by PaddleOCR.",
        },
    ]
    return {
        "supported_engines": sorted(SUPPORTED_ENGINES),
        "auto_engine_order": list(AUTO_ENGINE_ORDER),
        "backends": backends,
    }


def select_ocr_engine(requested_engine: str, probe: dict[str, Any]) -> str | None:
    ready = {
        str(row.get("engine")): bool(row.get("ready"))
        for row in probe.get("backends", [])
        if isinstance(row, dict)
    }
    if requested_engine == "auto":
        for engine in AUTO_ENGINE_ORDER:
            if ready.get(engine):
                return engine
        return None
    return requested_engine if ready.get(requested_engine) else None


def run_tesseract(
    *,
    frames: list[np.ndarray],
    binary: str,
    langs: str,
    psm: str,
    timeout_sec: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="hava_avt_ocr_") as tmp:
        tmp_dir = Path(tmp)
        for idx, frame in enumerate(frames):
            image = preprocess_for_ocr(frame)
            frame_path = tmp_dir / f"frame_{idx:03d}.png"
            cv2.imwrite(str(frame_path), image)
            cmd = [binary, str(frame_path), "stdout", "-l", langs, "--psm", psm]
            try:
                proc = subprocess.run(
                    cmd,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
            except subprocess.TimeoutExpired:
                errors.append(f"frame_{idx}: tesseract_timeout")
                continue
            text = clean_ocr_text(proc.stdout or "")
            if proc.returncode != 0:
                err = clean_ocr_text(proc.stderr or "")
                errors.append(f"frame_{idx}: returncode={proc.returncode} {err[:160]}")
            if text:
                rows.append({"frame_index": idx, "text": text})
    return rows, errors


def run_pytesseract(
    *,
    frames: list[np.ndarray],
    binary: str | None,
    langs: str,
    psm: str,
    timeout_sec: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        import pytesseract
    except Exception as exc:  # pragma: no cover - optional dependency
        return [], [f"pytesseract_import_error: {exc}"]

    if binary:
        pytesseract.pytesseract.tesseract_cmd = binary
    config = f"--psm {psm}"
    for idx, frame in enumerate(frames):
        image = preprocess_for_ocr(frame)
        try:
            try:
                text = pytesseract.image_to_string(image, lang=langs, config=config, timeout=timeout_sec)
            except TypeError:
                text = pytesseract.image_to_string(image, lang=langs, config=config)
        except Exception as exc:  # pragma: no cover - depends on optional runtime
            errors.append(f"frame_{idx}: pytesseract_error={str(exc)[:160]}")
            continue
        text = clean_ocr_text(text or "")
        if text:
            rows.append({"frame_index": idx, "text": text, "backend": "pytesseract"})
    return rows, errors


def easyocr_langs(langs: str) -> list[str]:
    mapping = {
        "eng": "en",
        "en": "en",
        "chi_sim": "ch_sim",
        "ch_sim": "ch_sim",
        "chi_tra": "ch_tra",
        "ch_tra": "ch_tra",
        "jpn": "ja",
        "ja": "ja",
        "kor": "ko",
        "ko": "ko",
    }
    out: list[str] = []
    for raw in langs.replace(",", "+").split("+"):
        value = raw.strip().lower()
        mapped = mapping.get(value)
        if mapped and mapped not in out:
            out.append(mapped)
    return out or ["en"]


def run_easyocr(
    *,
    frames: list[np.ndarray],
    langs: str,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        import easyocr
    except Exception as exc:  # pragma: no cover - optional dependency
        return [], [f"easyocr_import_error: {exc}"]

    reader_kwargs: dict[str, Any] = {
        "gpu": bool(config.get("easyocr_gpu", False)),
        "download_enabled": False,
        "verbose": False,
    }
    model_dir = str(config.get("easyocr_model_storage_dir") or "").strip()
    if model_dir:
        reader_kwargs["model_storage_directory"] = model_dir
    try:
        reader = easyocr.Reader(easyocr_langs(langs), **reader_kwargs)
    except Exception as exc:  # pragma: no cover - depends on optional runtime assets
        return [], [f"easyocr_reader_error: {str(exc)[:240]}"]

    for idx, frame in enumerate(frames):
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detected = reader.readtext(rgb, detail=0, paragraph=True)
        except Exception as exc:  # pragma: no cover - depends on optional runtime
            errors.append(f"frame_{idx}: easyocr_error={str(exc)[:160]}")
            continue
        text = clean_ocr_text(" ".join(str(item) for item in detected if str(item).strip()))
        if text:
            rows.append({"frame_index": idx, "text": text, "backend": "easyocr"})
    return rows, errors


def paddleocr_lang(langs: str) -> str:
    normalized = langs.lower()
    if "chi" in normalized or "ch_" in normalized:
        return "ch"
    if "jpn" in normalized or "ja" in normalized:
        return "japan"
    if "kor" in normalized or "ko" in normalized:
        return "korean"
    return "en"


def flatten_paddle_text(result: Any) -> list[str]:
    texts: list[str] = []
    if result is None:
        return texts
    if isinstance(result, tuple) and len(result) >= 1:
        return flatten_paddle_text(result[0])
    if isinstance(result, list):
        for item in result:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, tuple) and len(item) >= 1 and isinstance(item[0], str):
                texts.append(item[0])
            elif isinstance(item, (list, tuple)):
                if len(item) >= 2 and isinstance(item[1], tuple) and item[1] and isinstance(item[1][0], str):
                    texts.append(item[1][0])
                else:
                    texts.extend(flatten_paddle_text(item))
            elif isinstance(item, dict):
                for key in ("text", "rec_text", "transcription"):
                    value = item.get(key)
                    if isinstance(value, str):
                        texts.append(value)
    elif isinstance(result, dict):
        for key in ("text", "rec_texts", "texts"):
            value = result.get(key)
            if isinstance(value, str):
                texts.append(value)
            elif isinstance(value, list):
                texts.extend(str(item) for item in value if str(item).strip())
    return texts


def run_paddleocr(
    *,
    frames: list[np.ndarray],
    langs: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        from paddleocr import PaddleOCR
    except Exception as exc:  # pragma: no cover - optional dependency
        return [], [f"paddleocr_import_error: {exc}"]

    try:
        try:
            ocr = PaddleOCR(use_angle_cls=True, lang=paddleocr_lang(langs), show_log=False)
        except TypeError:
            ocr = PaddleOCR(use_textline_orientation=True, lang=paddleocr_lang(langs))
    except Exception as exc:  # pragma: no cover - depends on optional runtime assets
        return [], [f"paddleocr_init_error: {str(exc)[:240]}"]

    for idx, frame in enumerate(frames):
        try:
            try:
                result = ocr.ocr(frame, cls=True)
            except TypeError:
                result = ocr.ocr(frame)
        except Exception as exc:  # pragma: no cover - depends on optional runtime
            errors.append(f"frame_{idx}: paddleocr_error={str(exc)[:160]}")
            continue
        text = clean_ocr_text(" ".join(flatten_paddle_text(result)))
        if text:
            rows.append({"frame_index": idx, "text": text, "backend": "paddleocr"})
    return rows, errors


def best_candidate(rows: list[dict[str, Any]], required_text: str) -> tuple[str | None, str]:
    if not rows:
        return None, "absent"
    required_norm = normalize_visible_text(required_text)
    for row in rows:
        text = str(row.get("text") or "")
        text_norm = normalize_visible_text(text)
        # OCR returns all text in a sampled frame. Other labels around the
        # required string do not make an otherwise exact occurrence partial.
        if required_norm and required_norm in text_norm:
            return text, "exact"
        if ordered_latin_tokens_present(text, required_text):
            return text, "exact"
    for row in rows:
        text = str(row.get("text") or "")
        text_norm = normalize_visible_text(text)
        if (
            text_norm
            and text_norm in required_norm
            and len(text_norm) >= max(2, math.ceil(len(required_norm) * 0.5))
        ):
            return text, "partial"
    return max((str(row.get("text") or "") for row in rows), key=len), "wrong"


def ordered_latin_tokens_present(candidate: str, required_text: str) -> bool:
    """Accept layout-separated target tokens in one frame despite OCR noise."""

    required_tokens = re.findall(r"[a-z0-9]+", required_text.casefold())
    if len(required_tokens) < 2:
        return False
    candidate_norm = re.sub(r"[^a-z0-9]+", " ", candidate.casefold())
    cursor = 0
    for token in required_tokens:
        match = re.search(rf"\b{re.escape(token)}\b", candidate_norm[cursor:])
        if match is None:
            return False
        cursor += match.end()
    return True


def reliability_level(score_status: str, sampled_frames: int, error_count: int) -> str:
    if sampled_frames < 4 or error_count >= max(2, math.ceil(sampled_frames * 0.5)):
        return "low"
    if score_status in {"exact", "partial"}:
        return "medium"
    return "low"


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.video_path is None:
        raise RuntimeError("AVT visible-text OCR expert requires video input.")

    config = runtime.get("visible_text_ocr") if isinstance(runtime.get("visible_text_ocr"), dict) else {}
    if not bool(config.get("enabled", True)):
        return {
            "status": "skipped_disabled",
            "input_modality": "video_only",
            "scope_note": "AVT visible-text OCR expert is disabled by runtime config.",
        }

    prompt = str(sample.get("prompt") or "")
    required_text = extract_required_text(prompt)
    if not required_text:
        return {
            "status": "skipped_missing_required_text",
            "input_modality": "video_only",
            "scope_note": "No exact visible text requirement could be extracted from the prompt.",
            "paper_report": {
                "avt_visible_text_ocr_status": "skipped_missing_required_text",
                "avt_visible_text_ocr_recommended_use": "not_applicable",
            },
        }

    sample_frames = int(config.get("sample_frames") or DEFAULT_SAMPLE_FRAMES)
    resize_width = int(config.get("resize_width") or DEFAULT_RESIZE_WIDTH)
    langs = str(config.get("langs") or DEFAULT_LANGS)
    psm = str(config.get("psm") or DEFAULT_PSM)
    timeout_sec = int(config.get("timeout_sec") or DEFAULT_TIMEOUT_SEC)
    engine = str(config.get("engine") or "auto").strip().lower()
    probe = ocr_backend_probe(config)
    if engine not in SUPPORTED_ENGINES:
        return {
            "status": "skipped_unsupported_ocr_engine",
            "reason": f"Unsupported OCR engine: {engine}",
            "input_modality": "video_only",
            "diagnostics": {"ocr_backend_probe": probe},
            "paper_report": {
                "avt_visible_text_ocr_status": "skipped_unsupported_ocr_engine",
                "avt_visible_text_ocr_recommended_use": "install_supported_ocr_engine",
            },
        }

    selected_engine = select_ocr_engine(engine, probe)
    if not selected_engine:
        return {
            "status": "skipped_missing_ocr_engine",
            "input_modality": "video_only",
            "scope_note": (
                "AVT visible-text OCR route is registered but no supported OCR backend is ready. "
                "Install/provide Tesseract, PyTesseract plus Tesseract, EasyOCR, or PaddleOCR with needed local assets; "
                "otherwise keep Qwen/Gemini as the visible-text judge."
            ),
            "config": {
                "engine": engine,
                "langs": langs,
                "psm": psm,
                "sample_frames": sample_frames,
                "resize_width": resize_width,
            },
            "diagnostics": {"ocr_backend_probe": probe},
            "paper_report": {
                "avt_visible_text_ocr_status": "skipped_missing_ocr_engine",
                "avt_visible_text_ocr_recommended_use": "install_ocr_backend_or_use_qwen_gemini",
            },
        }

    frames, meta = read_sampled_frames(media.video_path, sample_frames=sample_frames, resize_width=resize_width)
    if not frames:
        return {
            "status": "error",
            "reason": "no_decodable_frames",
            "input_modality": "video_only",
            "raw": {"video": meta},
        }

    binary = find_tesseract_binary(config)
    if selected_engine == "tesseract":
        if not binary:
            raise RuntimeError("selected tesseract OCR backend without tesseract binary")
        ocr_rows, errors = run_tesseract(
            frames=frames,
            binary=binary,
            langs=langs,
            psm=psm,
            timeout_sec=timeout_sec,
        )
    elif selected_engine == "pytesseract":
        ocr_rows, errors = run_pytesseract(
            frames=frames,
            binary=binary,
            langs=langs,
            psm=psm,
            timeout_sec=timeout_sec,
        )
    elif selected_engine == "easyocr":
        ocr_rows, errors = run_easyocr(frames=frames, langs=langs, config=config)
    elif selected_engine == "paddleocr":
        ocr_rows, errors = run_paddleocr(frames=frames, langs=langs)
    else:
        raise RuntimeError(f"Unsupported selected OCR engine: {selected_engine}")

    fatal_backend_error = any(
        token in error
        for error in errors
        for token in (
            "_import_error",
            "_reader_error",
            "_init_error",
            "Error opening data file",
            "Failed loading language",
        )
    )
    if not ocr_rows and errors and (fatal_backend_error or len(errors) >= max(1, math.ceil(len(frames) * 0.5))):
        return {
            "status": "skipped_ocr_backend_runtime_error",
            "input_modality": "video_only",
            "scope_note": (
                "The OCR backend was selected but could not run reliably on sampled frames. "
                "This usually means missing OCR model files or language packs; no visible-text score is fabricated."
            ),
            "model": {
                "engine": selected_engine,
                "binary": binary,
            },
            "config": {
                "requested_engine": engine,
                "langs": langs,
                "psm": psm,
                "sample_frames": sample_frames,
                "resize_width": resize_width,
                "timeout_sec": timeout_sec,
            },
            "raw": {
                "video": meta,
                "required_text": required_text,
                "ocr_rows": ocr_rows,
                "errors": errors,
            },
            "diagnostics": {
                "error_count": len(errors),
                "ocr_backend_probe": probe,
            },
            "paper_report": {
                "avt_visible_text_ocr_status": "skipped_ocr_backend_runtime_error",
                "avt_visible_text_ocr_required_text": required_text,
                "avt_visible_text_ocr_recommended_use": "fix_ocr_backend_or_use_qwen_gemini",
            },
        }

    candidate, candidate_status = best_candidate(ocr_rows, required_text)
    parsed = {
        "visible_text_evidence": [{"text": row["text"], "where": "sampled_frame"} for row in ocr_rows],
        "best_visible_text": candidate,
        "exact_required_text_visible": candidate_status == "exact",
        "status": candidate_status,
    }
    score = score_visible_text_extraction(parsed, required_text)
    reliability = reliability_level(score.status, int(meta.get("sampled_frames") or 0), len(errors))
    percentage = score.percentage

    return {
        "status": "ok" if score.score is not None else score.status,
        "input_modality": "video_only",
        "scope_note": (
            "OCR exact visible-text expert. It checks whether the required text string can be "
            "read from sampled video frames. Use it as primary exact-text evidence when the OCR "
            "engine and language packs are installed; keep Qwen/Gemini for semantic/layout evidence."
        ),
        "model": {
            "engine": selected_engine,
            "binary": binary,
        },
        "config": {
            "requested_engine": engine,
            "langs": langs,
            "psm": psm,
            "sample_frames": sample_frames,
            "resize_width": resize_width,
            "timeout_sec": timeout_sec,
        },
        "raw": {
            "video": meta,
            "required_text": required_text,
            "ocr_rows": ocr_rows,
            "errors": errors,
        },
        "normalized_100": {
            "visible_text_ocr_100": round(float(percentage), 4) if percentage is not None else None,
        },
        "diagnostics": {
            "text_status": score.status,
            "text_candidate": score.exact_candidate,
            "ocr_candidate": candidate,
            "ocr_candidate_status": candidate_status,
            "error_count": len(errors),
            "ocr_backend_probe": probe,
        },
        "calibration": {
            "metric_role": "primary_exact_text_ocr_when_engine_available",
            "reliability_level": reliability,
            "recommended_use": "primary_exact_text_evidence_if_ocr_engine_available",
            "known_limitations": [
                "ocr_quality_depends_on_language_packs_and_video_resolution",
                "does_not_judge_ui_family_or_audio_video_semantics",
                "qwen_or_gemini_is_still_needed_for_non_text_semantic_consistency",
            ],
        },
        "paper_report": {
            "avt_visible_text_ocr_100": round(float(percentage), 4) if percentage is not None else None,
            "avt_visible_text_ocr_status": score.status,
            "avt_visible_text_ocr_candidate": score.exact_candidate or candidate,
            "avt_visible_text_ocr_required_text": required_text,
            "avt_visible_text_ocr_reliability": reliability,
            "avt_visible_text_ocr_recommended_use": "primary_exact_text_if_available",
        },
    }
