from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from eval_lib.video_io import PreparedMedia


TEXT_PATTERNS = (
    re.compile(r'target_spoken_text["\']?\s*[:=]\s*["\']([^"\']+)["\']', re.IGNORECASE),
    re.compile(r'The speaker says\s+"([^"]+)"', re.IGNORECASE),
    re.compile(r'speaker says\s+"([^"]+)"', re.IGNORECASE),
)

LANGUAGE_CODE_BY_NAME = {
    "english": "en",
    "french": "fr",
    "german": "de",
    "japanese": "ja",
    "korean": "ko",
    "mandarin chinese": "zh",
    "mandarin with sichuan accent": "zh",
    "spanish": "es",
    "zh": "zh",
    "en": "en",
    # The local Whisper CLI can advertise yue/Cantonese while the installed
    # tokenizer rejects forced yue. Leave Cantonese/code-switch unforced.
    "cantonese": None,
    "english-mandarin code-switching": None,
}


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def extract_target_text(sample: dict[str, Any]) -> str:
    tags = sample.get("tags")
    if isinstance(tags, dict):
        target = tags.get("target_spoken_text") or tags.get("spoken_text")
        if isinstance(target, str) and target.strip():
            return clean_text(target)
    for key in ("prompt_magi", "prompt_ovi", "prompt_ltx", "prompt_mova", "prompt"):
        text = sample.get(key)
        if not isinstance(text, str):
            continue
        for pattern in TEXT_PATTERNS:
            match = pattern.search(text)
            if match:
                return clean_text(match.group(1))
    return ""


def language_code(sample: dict[str, Any]) -> str | None:
    language = str(sample.get("language") or "").strip().lower()
    if "code-switch" in language or "code switching" in language:
        return None
    return LANGUAGE_CODE_BY_NAME.get(language)


def condition_note(sample: dict[str, Any]) -> str:
    language = str(sample.get("language") or "")
    family = str(sample.get("prompt_family") or "")
    notes = []
    if "accent" in language.lower() or "accent" in family.lower():
        notes.append("accent_or_dialect")
    if "code-switch" in language.lower() or "code_switch" in family.lower():
        notes.append("code_switch")
    if "tempo" in family.lower() or "emotion" in family.lower():
        notes.append("tempo_or_emotion")
    return ",".join(notes) or "plain_language"


def normalize_for_cer(text: str) -> str:
    lowered = text.lower()
    return "".join(ch for ch in lowered if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())


def contains_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def text_metrics(reference: str, transcript: str) -> dict[str, Any]:
    ref_chars = normalize_for_cer(reference)
    hyp_chars = normalize_for_cer(transcript)
    ref_words = normalize_words(reference)
    hyp_words = normalize_words(transcript)
    cer_distance = edit_distance(ref_chars, hyp_chars) if ref_chars else None
    wer_distance = edit_distance(ref_words, hyp_words) if ref_words else None
    cer = (cer_distance / len(ref_chars)) if ref_chars else None
    wer = (wer_distance / len(ref_words)) if ref_words else None
    primary_error = cer if contains_cjk(reference) else wer
    if primary_error is None:
        primary_error = cer
    score = None if primary_error is None else max(0.0, 100.0 * (1.0 - min(1.0, primary_error)))
    return {
        "reference_chars": len(ref_chars),
        "transcript_chars": len(hyp_chars),
        "cer_distance": cer_distance,
        "cer": round(cer, 6) if cer is not None else None,
        "reference_words": len(ref_words),
        "transcript_words": len(hyp_words),
        "wer_distance": wer_distance,
        "wer": round(wer, 6) if wer is not None else None,
        "asr_text_match_score_100": round(score, 4) if score is not None else None,
    }


def asr_bucket(score: float | None) -> str | None:
    if score is None:
        return None
    if score >= 85:
        return "A"
    if score >= 50:
        return "B"
    return "C"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_whisper_bin(config: dict[str, Any]) -> str | None:
    raw = config.get("bin")
    if raw:
        path = Path(str(raw)).expanduser()
        if path.is_file():
            return str(path)
    return shutil.which("whisper")


def run_whisper_cli(
    *,
    whisper_bin: str,
    audio_path: Path,
    output_dir: Path,
    model: str,
    model_dir: Path,
    device: str,
    language: str | None,
    overwrite: bool,
    timeout_sec: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{audio_path.stem}.json"
    if json_path.is_file() and not overwrite:
        return load_json(json_path)
    cmd = [
        whisper_bin,
        str(audio_path),
        "--model",
        model,
        "--model_dir",
        str(model_dir),
        "--device",
        device,
        "--output_dir",
        str(output_dir),
        "--output_format",
        "json",
        "--task",
        "transcribe",
        "--temperature",
        "0",
        "--condition_on_previous_text",
        "False",
        "--verbose",
        "False",
    ]
    if language:
        cmd.extend(["--language", language])
    model_dir.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        check=True,
        timeout=max(1, int(timeout_sec)),
    )
    if not json_path.is_file():
        raise RuntimeError(
            f"Whisper completed but did not create {json_path}. "
            f"stdout={completed.stdout[-500:]} stderr={completed.stderr[-500:]}"
        )
    return load_json(json_path)


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.audio_path is None:
        raise RuntimeError("AT2 Whisper ASR evaluation requires an extracted audio path.")

    config = runtime.get("whisper_asr") if isinstance(runtime.get("whisper_asr"), dict) else {}
    if not config.get("enabled", True):
        return {
            "status": "skipped_disabled",
            "input_modality": "audio_only",
            "scope_note": "Whisper ASR expert is disabled by runtime config.",
        }

    target_text = extract_target_text(sample)
    if not target_text:
        return {
            "status": "skipped_no_target_text",
            "input_modality": "audio_only",
            "scope_note": "No target spoken text could be extracted from prompt/tags.",
        }

    whisper_bin = resolve_whisper_bin(config)
    if not whisper_bin:
        return {
            "status": "skipped_missing_binary",
            "input_modality": "audio_only",
            "scope_note": "Whisper CLI was not found. Set --whisper-bin or install whisper in PATH.",
        }

    result_dir = Path(runtime["result_dir"])
    output_dir = result_dir / "_tmp_whisper_asr" / f"{sample['metric']}_{sample['id']}"
    model_dir = Path(config.get("model_dir") or Path(runtime["expert_asset_dir"]) / "whisper")
    model = str(config.get("model") or "tiny")
    device = str(config.get("device") or "cpu")
    overwrite = bool(config.get("overwrite", False))
    timeout_sec = int(config.get("timeout_sec") or 300)
    language = language_code(sample)

    payload = run_whisper_cli(
        whisper_bin=whisper_bin,
        audio_path=media.audio_path,
        output_dir=output_dir,
        model=model,
        model_dir=model_dir,
        device=device,
        language=language,
        overwrite=overwrite,
        timeout_sec=timeout_sec,
    )
    transcript = clean_text(str(payload.get("text") or ""))
    metrics = text_metrics(target_text, transcript)
    score = metrics.get("asr_text_match_score_100")
    bucket = asr_bucket(float(score)) if score is not None else None

    return {
        "status": "ok",
        "input_modality": "audio_only",
        "scope_note": (
            "Whisper ASR checks whether the target utterance is recoverable from audio. "
            "It is useful for AT2 intelligibility and language/text correctness, but it "
            "does not by itself verify accent authenticity, dialect quality, emotional "
            "delivery, or speaker-video binding."
        ),
        "target_text": target_text,
        "transcript": transcript,
        "language": sample.get("language"),
        "prompt_family": sample.get("prompt_family"),
        "condition_note": condition_note(sample),
        "whisper_language": language,
        "whisper_model": model,
        "whisper_device": device,
        "whisper_output_dir": str(output_dir),
        "raw_whisper": {
            "text": payload.get("text"),
            "language": payload.get("language"),
            "segments": payload.get("segments", []),
        },
        "raw": metrics,
        "normalized_100": {
            "asr_text_match_score_100": score,
            "asr_intelligibility_bucket": bucket,
            "cer_100": round(100.0 * (1.0 - min(1.0, metrics["cer"])), 4)
            if metrics.get("cer") is not None
            else None,
            "wer_100": round(100.0 * (1.0 - min(1.0, metrics["wer"])), 4)
            if metrics.get("wer") is not None
            else None,
        },
        "paper_report": {
            "at2_asr_text_match_100": score,
            "at2_asr_intelligibility_bucket": bucket,
        },
    }
