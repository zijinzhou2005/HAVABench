"""Assign sequential `id` and `video_name` fields to one prompt JSON file.

Why this script exists:
- prompt writing should focus on prompt content and MLLM questions
- repetitive numbering and file-name stamping are easy to do wrong by hand
- new agents should be able to repair numbering after reordering entries

What it expects:
- one JSON file whose root value is either a list
- or an object with a `samples` list
- each sample entry is a JSON object representing one prompt sample

What it writes:
- `id`: local sequential index starting from 1
- `video_name`: `{metric_code}_{index:03d}.mp4`
- `video_path`: `{metric_name}/{metric_code}_{index:03d}.mp4`
- `image_path`: `{metric_name}/{metric_code}_{index:03d}.png` for TI2V/reference-image samples

What it does not do:
- it does not validate question content quality
- it does not balance languages or categories
- it does not generate prompts
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Assign sequential id and video_name fields to a prompt JSON file."
    )
    parser.add_argument("json_path", type=Path, help="Path to the prompt JSON file.")
    parser.add_argument(
        "--metric-name",
        type=str,
        default=None,
        help="Metric name to use in video_name. Defaults to the JSON file stem.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path. Defaults to overwriting the input file.",
    )
    args = parser.parse_args()

    json_path = args.json_path
    metric_name = args.metric_name or infer_metric_name(json_path)
    metric_code = infer_metric_code(metric_name)
    output_path = args.output or json_path

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        items = data
        root_obj = None
    elif isinstance(data, dict):
        items = data.get("samples")
        if not isinstance(items, list):
            raise SystemExit("Object root must contain a `samples` list.")
        root_obj = dict(data)
    else:
        raise SystemExit("Root JSON value must be a list or an object with `samples`.")

    # Number entries in their current order. This is intended for finalization
    # after prompt content is already written or reordered.
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise SystemExit(f"Entry {index} is not an object.")
        item["id"] = index
        item["video_name"] = f"{metric_code}_{index:03d}.mp4"
        item["video_path"] = f"{metric_name}/{metric_code}_{index:03d}.mp4"
        item["image_path"] = (
            f"{metric_name}/{metric_code}_{index:03d}.png"
            if item.get("image_prompt")
            else None
        )

    output_data = items
    if root_obj is not None:
        root_obj["samples"] = items
        output_data = root_obj

    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"Updated {len(items)} entries in {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
