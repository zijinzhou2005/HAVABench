from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "data" / "prompt_tag.json"


def build_group_intro(group_name: str, spec: dict) -> dict:
    intro = {
        "zh": spec.get("zh", group_name),
        "description": spec.get("description", ""),
    }
    if "values" in spec:
        intro["structure"] = "values"
        intro["leaf_tag_count"] = len(spec["values"])
    elif "subgroups" in spec:
        subgroup_sizes = {
            subgroup_name: len(items)
            for subgroup_name, items in spec["subgroups"].items()
        }
        intro["structure"] = "subgroups"
        intro["subgroup_count"] = len(subgroup_sizes)
        intro["leaf_tag_count"] = sum(subgroup_sizes.values())
        intro["subgroup_leaf_counts"] = subgroup_sizes
    else:
        intro["structure"] = "unknown"
        intro["leaf_tag_count"] = 0
    return intro


def build_group_statistics(group_name: str, spec: dict) -> tuple[dict, int, int]:
    stats = {
        "zh": spec.get("zh", group_name),
    }
    subgroup_total = 0
    if "values" in spec:
        stats["structure"] = "values"
        stats["leaf_tag_count"] = len(spec["values"])
    elif "subgroups" in spec:
        subgroup_sizes = {
            subgroup_name: len(items)
            for subgroup_name, items in spec["subgroups"].items()
        }
        subgroup_total = len(subgroup_sizes)
        stats["structure"] = "subgroups"
        stats["subgroup_count"] = subgroup_total
        stats["leaf_tag_count"] = sum(subgroup_sizes.values())
        stats["subgroup_leaf_counts"] = subgroup_sizes
    else:
        stats["structure"] = "unknown"
        stats["leaf_tag_count"] = 0
    return stats, stats["leaf_tag_count"], subgroup_total


def main() -> None:
    data = json.loads(TARGET.read_text(encoding="utf-8"))
    tags = data["tags"]

    group_intro: dict[str, dict] = {}
    group_stats: dict[str, dict] = {}
    flat_tag_groups = 0
    nested_tag_groups = 0
    total_leaf_tags = 0
    total_subgroups = 0

    for group_name, spec in tags.items():
        group_intro[group_name] = build_group_intro(group_name, spec)
        stats, leaf_count, subgroup_count = build_group_statistics(group_name, spec)
        group_stats[group_name] = stats
        total_leaf_tags += leaf_count
        total_subgroups += subgroup_count
        if stats["structure"] == "subgroups":
            nested_tag_groups += 1
        else:
            flat_tag_groups += 1

    data.setdefault("taxonomy_overview", {})
    data["taxonomy_overview"]["tag_group_intro"] = group_intro

    data["tag_statistics"] = {
        "tags": group_stats,
        "summary": {
            "tag_groups": len(tags),
            "flat_tag_groups": flat_tag_groups,
            "nested_tag_groups": nested_tag_groups,
            "subgroup_collections": total_subgroups,
            "leaf_tag_count": total_leaf_tags,
        },
    }

    TARGET.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Updated {TARGET}")


if __name__ == "__main__":
    main()
