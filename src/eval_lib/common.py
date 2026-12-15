from __future__ import annotations

import json
import re
from pathlib import Path


SUPPORTED_DIMENSIONS = ("A", "V", "AV", "AT", "VT", "AVT")
DEFAULT_PROMPT_ROOT = Path("data/prompts")
DEFAULT_VIDEO_ROOT = Path("data/videos")
DEFAULT_IMAGE_ROOT = Path("data/image")
DEFAULT_OUTPUT_ROOT = Path("outputs")
DEFAULT_EXPERT_CACHE_DIR = Path("models/expert_model")
DEFAULT_VIDEO_MODEL_NAME = "seed"
DEFAULT_MLLM_MODEL = "qwen3-omni-30b-a3b-instruct"
QUESTION_KEY_RE = re.compile(r"^Q(\d+)$")


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, default=_json_default)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_target(token: str) -> str:
    return token.strip().lstrip("-")


def build_run_label(target_tokens: list[str]) -> str:
    normalized = [normalize_target(token) for token in target_tokens if normalize_target(token)]
    if not normalized:
        return "all"
    return "__".join(normalized)


def build_sample_key(metric: str, sample_id: object) -> str:
    return f"{metric}_{sample_id}"


def sanitize_name(value: str) -> str:
    lowered = value.strip().lower()
    sanitized = re.sub(r"[^a-z0-9]+", "_", lowered)
    return sanitized.strip("_") or "unnamed"


def _json_default(value: object):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")
