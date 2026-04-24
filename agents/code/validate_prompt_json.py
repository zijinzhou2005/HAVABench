"""Validate one HAVABench prompt JSON file and print a compact summary.

Why this script exists:
- agents need a fast schema check before handing results to the user
- prompt files should stay flat and predictable across metrics
- repetitive checks such as `id`, `video_name`, `Q1..Qn`, and count balance
  should not be redone manually each time

What it checks:
- root is a list or an object with a `samples` list
- prompt exists
- `id` is sequential
- `video_name` matches `{metric_code}_{index:03d}.mp4`
- `video_path` matches `{metric_name}/{metric_code}_{index:03d}.mp4`
- `image_path` is null unless `image_prompt` exists; then it matches `{metric_name}/{metric_code}_{index:03d}.png`
- question keys are contiguous `Q1..Qn`
- question count stays inside the allowed range
- duplicate prompt text warning
- rough Chinese / English split summary

What it does not check:
- whether prompts are semantically good
- whether MLLM questions are truly discriminative
- whether category coverage is sufficient for the metric
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


ZH_RE = re.compile(r"[\u4e00-\u9fff]")
Q_RE = re.compile(r"^Q(\d+)$")
METRIC_CODE_RE = re.compile(r"^([A-Z]+[0-9]+)_")


def infer_metric_name(path: Path) -> str:
    """Infer the metric name from the JSON filename."""
    return path.stem


def infer_metric_code(metric_name: str) -> str:
    """Infer compact metric code, e.g. A1 from A1_SpeechNaturalness."""
    match = METRIC_CODE_RE.match(metric_name)
    if match is None:
        return metric_name
    return match.group(1)


def load_json(path: Path):
    """Load JSON using UTF-8."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate HAVABench prompt JSON structure and summarize coverage."
    )
    parser.add_argument("json_path", type=Path, help="Path to the prompt JSON file.")
    parser.add_argument("--metric-name", type=str, default=None)
    parser.add_argument("--expect-count", type=int, default=None)
    parser.add_argument("--min-questions", type=int, default=3)
    parser.add_argument("--max-questions", type=int, default=5)
    args = parser.parse_args()

    path = args.json_path
    metric_name = args.metric_name or infer_metric_name(path)
    metric_code = infer_metric_code(metric_name)
    data = load_json(path)

    errors: list[str] = []
    warnings: list[str] = []

    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = data.get("samples")
        if not isinstance(items, list):
            raise SystemExit("Object root must contain a `samples` list.")
    else:
        raise SystemExit("Root JSON value must be a list or an object with `samples`.")

    if args.expect_count is not None and len(items) != args.expect_count:
        errors.append(f"Expected {args.expect_count} entries, found {len(items)}.")

    qcount_counter: Counter[int] = Counter()
    prompt_counter: Counter[str] = Counter()
    zh_count = 0
    en_count = 0

    # Validate each sample object against the current minimal prompt-file schema.
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            errors.append(f"Entry {idx} is not an object.")
            continue

        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            errors.append(f"Entry {idx} has missing or empty prompt.")
        else:
            prompt_counter[prompt.strip()] += 1
            if ZH_RE.search(prompt):
                zh_count += 1
            else:
                en_count += 1

        item_id = item.get("id")
        if item_id != idx:
            errors.append(f"Entry {idx} has id={item_id!r}, expected {idx}.")

        expected_video_name = f"{metric_code}_{idx:03d}.mp4"
        if item.get("video_name") != expected_video_name:
            errors.append(
                f"Entry {idx} has video_name={item.get('video_name')!r}, expected {expected_video_name!r}."
            )

        expected_video_path = f"{metric_name}/{metric_code}_{idx:03d}.mp4"
        if item.get("video_path") != expected_video_path:
            errors.append(
                f"Entry {idx} has video_path={item.get('video_path')!r}, expected {expected_video_path!r}."
            )

        expected_image_path = f"{metric_name}/{metric_code}_{idx:03d}.png"
        if item.get("image_prompt"):
            if item.get("image_path") != expected_image_path:
                errors.append(
                    f"Entry {idx} has image_path={item.get('image_path')!r}, expected {expected_image_path!r}."
                )
        elif item.get("image_path") is not None:
            errors.append(f"Entry {idx} has image_path={item.get('image_path')!r}, expected null.")

        q_keys = sorted(
            (k for k in item.keys() if Q_RE.match(k)),
            key=lambda k: int(Q_RE.match(k).group(1)),
        )
        qcount = len(q_keys)
        qcount_counter[qcount] += 1

        if not (args.min_questions <= qcount <= args.max_questions):
            errors.append(
                f"Entry {idx} has {qcount} questions, expected between {args.min_questions} and {args.max_questions}."
            )

        expected_q_keys = [f"Q{i}" for i in range(1, qcount + 1)]
        if q_keys != expected_q_keys:
            errors.append(f"Entry {idx} has non-contiguous question keys: {q_keys}.")

        for q_key in q_keys:
            value = item.get(q_key)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"Entry {idx} has missing or empty {q_key}.")

    duplicate_prompts = [text for text, count in prompt_counter.items() if count > 1]
    if duplicate_prompts:
        warnings.append(f"Found {len(duplicate_prompts)} duplicate prompt text entries.")

    print(f"metric={metric_name}")
    print(f"count={len(items)}")
    print(f"zh={zh_count}")
    print(f"en={en_count}")
    print(f"qcounts={dict(sorted(qcount_counter.items()))}")

    if warnings:
        for warning in warnings:
            print(f"WARNING: {warning}")

    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1

    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
