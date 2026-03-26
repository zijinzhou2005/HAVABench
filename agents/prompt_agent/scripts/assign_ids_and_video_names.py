"""Assign sequential `id` and `video_name` fields to one prompt JSON file.

Why this script exists:
- prompt writing should focus on prompt content and MLLM questions
- repetitive numbering and file-name stamping are easy to do wrong by hand
- new agents should be able to repair numbering after reordering entries

What it expects:
- one JSON file whose root value is a list
- each list entry is a JSON object representing one prompt sample

What it writes:
- `id`: local sequential index starting from 1
- `video_name`: `{metric_name}_{index}.mp4`

What it does not do:
- it does not validate question content quality
- it does not balance languages or categories
- it does not generate prompts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def infer_metric_name(path: Path) -> str:
    """Infer the metric name from the JSON filename."""
    return path.stem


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
    output_path = args.output or json_path

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise SystemExit("Root JSON value must be a list.")

    # Number entries in their current order. This is intended for finalization
    # after prompt content is already written or reordered.
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise SystemExit(f"Entry {index} is not an object.")
        item["id"] = index
        item["video_name"] = f"{metric_name}_{index}.mp4"

    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"Updated {len(data)} entries in {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
