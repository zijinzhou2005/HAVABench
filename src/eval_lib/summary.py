from __future__ import annotations

from collections import Counter, defaultdict


def summarize_results(all_results: list[dict], prompt_specs: list) -> dict:
    summary = {
        "num_metrics": len(prompt_specs),
        "metrics": [spec.metric for spec in prompt_specs],
        "dimensions": sorted({spec.dimension for spec in prompt_specs}),
        "num_samples": len(all_results),
        "num_completed": sum(1 for item in all_results if item.get("status") == "ok"),
        "num_missing_videos": sum(1 for item in all_results if item.get("status") == "missing_video"),
        "missing_videos": [
            item["expected_video_path"]
            for item in all_results
            if item.get("status") == "missing_video"
        ],
        "expert_numeric_mean": {},
        "mllm_choice_counts": {},
        "per_metric": {},
    }

    expert_values: dict[str, list[float]] = defaultdict(list)
    mllm_counts: dict[str, Counter] = defaultdict(Counter)
    per_metric_samples: dict[str, list[dict]] = defaultdict(list)

    for item in all_results:
        per_metric_samples[item["metric"]].append(item)

        expert_results = item.get("expert", {}).get("results", {})
        for path, value in flatten_numeric_values(expert_results):
            expert_values[path].append(value)

        for answer in item.get("mllm", {}).get("questions", []):
            qid = answer.get("id", "unknown")
            choice = answer.get("choice") or "UNPARSED"
            mllm_counts[qid][choice] += 1

    summary["expert_numeric_mean"] = {
        path: sum(values) / len(values)
        for path, values in sorted(expert_values.items())
        if values
    }
    summary["mllm_choice_counts"] = counter_map_to_plain_dict(mllm_counts)

    for spec in prompt_specs:
        metric_results = per_metric_samples.get(spec.metric, [])
        metric_expert_values: dict[str, list[float]] = defaultdict(list)
        metric_mllm_counts: dict[str, Counter] = defaultdict(Counter)
        for item in metric_results:
            for path, value in flatten_numeric_values(item.get("expert", {}).get("results", {})):
                metric_expert_values[path].append(value)
            for answer in item.get("mllm", {}).get("questions", []):
                qid = answer.get("id", "unknown")
                choice = answer.get("choice") or "UNPARSED"
                metric_mllm_counts[qid][choice] += 1

        summary["per_metric"][spec.metric] = {
            "dimension": spec.dimension,
            "num_samples": len(metric_results),
            "num_completed": sum(1 for item in metric_results if item.get("status") == "ok"),
            "num_missing_videos": sum(1 for item in metric_results if item.get("status") == "missing_video"),
            "expert_numeric_mean": {
                path: sum(values) / len(values)
                for path, values in sorted(metric_expert_values.items())
                if values
            },
            "mllm_choice_counts": counter_map_to_plain_dict(metric_mllm_counts),
        }

    return summary


def flatten_numeric_values(obj: object, prefix: str = "") -> list[tuple[str, float]]:
    flattened: list[tuple[str, float]] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            flattened.extend(flatten_numeric_values(value, next_prefix))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        flattened.append((prefix, float(obj)))
    return flattened


def counter_map_to_plain_dict(counter_map: dict[str, Counter]) -> dict[str, dict[str, int]]:
    return {
        key: dict(sorted(counter.items()))
        for key, counter in sorted(counter_map.items())
    }
