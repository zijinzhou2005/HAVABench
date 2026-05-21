from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROMPT_ROOT = ROOT / "data" / "prompts"
METRIC_CODE_RE = re.compile(r"^([A-Z]+[0-9]+)_")


def metric_code(metric_id: str) -> str:
    match = METRIC_CODE_RE.match(metric_id)
    if match is None:
        raise ValueError(f"Cannot infer metric code from metric id: {metric_id}")
    return match.group(1)


def load_prompt_items(data: Any, path: Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if isinstance(data, list):
        return data, None
    if isinstance(data, dict):
        items = data.get("samples")
        if not isinstance(items, list):
            raise ValueError(f"{path} must contain a JSON list or an object with a `samples` list.")
        return items, data
    raise ValueError(f"{path} must contain a JSON list or an object root.")


def ensure_required_field(root_obj: dict[str, Any], field_name: str, after: str | None = None) -> None:
    sample_contract = root_obj.get("sample_contract")
    if not isinstance(sample_contract, dict):
        return
    required = sample_contract.setdefault("required_fields", [])
    if not isinstance(required, list) or field_name in required:
        return
    if after in required:
        required.insert(required.index(after) + 1, field_name)
    else:
        required.append(field_name)


def update_file(path: Path) -> None:
    metric_id = path.stem
    code = metric_code(metric_id)
    data = json.loads(path.read_text(encoding="utf-8"))
    items, root_obj = load_prompt_items(data, path)
    dimension = root_obj.get("dimension") if root_obj is not None else path.parent.name
    if not isinstance(dimension, str) or not dimension:
        dimension = path.parent.name

    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Item {index} in {path} must be a JSON object.")
        item["id"] = index
        item["video_name"] = f"{code}_{index:03d}.mp4"
        item["video_path"] = f"{dimension}/{metric_id}/{code}_{index:03d}.mp4"

        if item.get("image_prompt"):
            item["image_path"] = f"{dimension}/{metric_id}/{code}_{index:03d}.png"
        else:
            item["image_path"] = None

    if root_obj is not None:
        ensure_required_field(root_obj, "video_path", after="video_name")
        ensure_required_field(root_obj, "image_path", after="image_prompt")

        media_policy = root_obj.setdefault("media_path_policy", {})
        if isinstance(media_policy, dict):
            media_policy["video_path_field"] = "video_path"
            media_policy["image_path_field"] = "image_path"
            media_policy["path_type"] = "relative_to_model_media_dir"
            media_policy["video_path_pattern"] = "<dimension>/<metric_id>/<metric_code>_<sample_index:03d>.mp4"
            media_policy["image_path_pattern"] = "<dimension>/<metric_id>/<metric_code>_<sample_index:03d>.png"
            media_policy["video_example"] = f"{dimension}/{metric_id}/{code}_001.mp4"
            media_policy["image_example"] = f"{dimension}/{metric_id}/{code}_001.png"

    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"updated {path.relative_to(ROOT)}")


def main() -> None:
    for path in sorted(PROMPT_ROOT.glob("*/*.json")):
        update_file(path)


if __name__ == "__main__":
    main()
