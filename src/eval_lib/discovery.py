from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from eval_lib.common import QUESTION_KEY_RE, SUPPORTED_DIMENSIONS, load_json, normalize_target


@dataclass(frozen=True)
class PromptSpec:
    dimension: str
    metric: str
    path: Path


def discover_prompt_specs(prompt_root: Path) -> list[PromptSpec]:
    specs: list[PromptSpec] = []
    for dimension in SUPPORTED_DIMENSIONS:
        dimension_dir = prompt_root / dimension
        if not dimension_dir.is_dir():
            continue
        for path in sorted(dimension_dir.glob("*.json")):
            specs.append(PromptSpec(dimension=dimension, metric=path.stem, path=path))
    return specs


def resolve_selected_specs(prompt_specs: list[PromptSpec], target_tokens: list[str]) -> list[PromptSpec]:
    if not prompt_specs:
        raise ValueError("No prompt files were discovered under the prompt root.")

    by_metric = {spec.metric: spec for spec in prompt_specs}
    by_dimension: dict[str, list[PromptSpec]] = {dimension: [] for dimension in SUPPORTED_DIMENSIONS}
    for spec in prompt_specs:
        by_dimension.setdefault(spec.dimension, []).append(spec)

    selected: list[PromptSpec] = []
    seen_metrics: set[str] = set()

    def add_spec(spec: PromptSpec) -> None:
        if spec.metric in seen_metrics:
            return
        seen_metrics.add(spec.metric)
        selected.append(spec)

    for raw_token in target_tokens:
        token = normalize_target(raw_token)
        if not token:
            continue

        if token.lower() == "all":
            for spec in prompt_specs:
                add_spec(spec)
            continue

        if token in SUPPORTED_DIMENSIONS:
            for spec in by_dimension.get(token, []):
                add_spec(spec)
            continue

        metric_spec = by_metric.get(token)
        if metric_spec is not None:
            add_spec(metric_spec)
            continue

        available = sorted(by_metric)
        raise ValueError(
            f"Unknown selector '{raw_token}'. Use all, one of {SUPPORTED_DIMENSIONS}, "
            f"or one of the discovered metrics: {available}"
        )

    if not selected:
        raise ValueError("No metrics were selected for evaluation.")

    return selected


def extract_questions(item: dict) -> list[dict[str, str]]:
    structured_questions = item.get("mllm_questions")
    if isinstance(structured_questions, list):
        normalized: list[dict[str, str]] = []
        for index, question in enumerate(structured_questions, start=1):
            if not isinstance(question, dict):
                continue
            question_id = question.get("id")
            question_text = question.get("text")
            if not isinstance(question_text, str) or not question_text.strip():
                continue
            if not isinstance(question_id, str) or not question_id.strip():
                question_id = f"Q{index}"
            normalized.append({"id": question_id, "text": question_text})
        if normalized:
            return normalized

    questions: list[tuple[int, str, str]] = []
    for key, value in item.items():
        if not isinstance(value, str):
            continue
        match = QUESTION_KEY_RE.match(key)
        if match is None:
            continue
        questions.append((int(match.group(1)), key, value))

    questions.sort(key=lambda entry: entry[0])
    return [{"id": key, "text": text} for _, key, text in questions]


def load_samples(prompt_specs: list[PromptSpec]) -> list[dict]:
    samples: list[dict] = []
    for spec in prompt_specs:
        data = load_json(spec.path)
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get("samples")
            if not isinstance(items, list):
                raise ValueError(f"{spec.path} must contain a JSON list or an object with a `samples` list.")
        else:
            raise ValueError(f"{spec.path} must contain a JSON list or an object root.")

        for index, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Item {index} in {spec.path} must be a JSON object.")

            sample_id = item.get("id")
            if sample_id in (None, ""):
                sample_id = index

            sample = {
                "id": sample_id,
                "sample_id": item.get("sample_id"),
                "dimension": spec.dimension,
                "metric": spec.metric,
                "prompt_file": str(spec.path),
                "prompt_family": item.get("prompt_family"),
                "language": item.get("language"),
                "prompt": item.get("prompt"),
                "prompt_family": item.get("prompt_family"),
                "prompt_variant": item.get("prompt_variant"),
                "language": item.get("language"),
                "video_path": item.get("video_path"),
                "video_name": item.get("video_name") or f"{spec.metric}_{sample_id}.mp4",
                "questions": extract_questions(item),
                "judge_input_modality": get_judge_input_modality(spec.dimension),
                "generation_mode": item.get("generation_mode"),
                "image_path": item.get("image_path"),
                "image_prompt": item.get("image_prompt"),
                "shared_media_id": item.get("shared_media_id"),
                "reusable_by_metrics": item.get("reusable_by_metrics"),
                "tags": item.get("tags"),
            }
            samples.append(sample)

    return samples


def get_judge_input_modality(dimension: str) -> str:
    if dimension == "A":
        return "audio"
    if dimension == "V":
        return "video"
    if dimension == "AV":
        return "audio_video"
    if dimension == "AT":
        return "audio_prompt_text"
    if dimension == "VT":
        return "video_prompt_text"
    if dimension == "AVT":
        return "audio_video_prompt_text"
    return "unknown"
