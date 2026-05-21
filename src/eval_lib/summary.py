from __future__ import annotations

from collections import Counter, defaultdict


CHOICE_TO_SCORE = {
    "A": 2,
    "B": 1,
    "C": 0,
}


def summarize_results(all_results: list[dict], prompt_specs: list) -> dict:
    summary = {
        "num_metrics": len(prompt_specs),
        "metrics": [spec.metric for spec in prompt_specs],
        "dimensions": sorted({spec.dimension for spec in prompt_specs}),
        "score_headline": {},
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
        "mllm_score_summary": empty_score_summary(),
        "per_metric": {},
    }

    expert_values: dict[str, list[float]] = defaultdict(list)
    mllm_counts: dict[str, Counter] = defaultdict(Counter)
    mllm_scores: list[tuple[str, int | None]] = []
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
            mllm_scores.append((qid, score_choice(choice)))

    summary["expert_numeric_mean"] = {
        path: sum(values) / len(values)
        for path, values in sorted(expert_values.items())
        if values
    }
    summary["mllm_choice_counts"] = counter_map_to_plain_dict(mllm_counts)
    summary["mllm_score_summary"] = build_score_summary(mllm_scores)
    summary["score_headline"] = build_score_headline(summary["mllm_score_summary"])

    for spec in prompt_specs:
        metric_results = per_metric_samples.get(spec.metric, [])
        metric_expert_values: dict[str, list[float]] = defaultdict(list)
        metric_mllm_counts: dict[str, Counter] = defaultdict(Counter)
        metric_mllm_scores: list[tuple[str, int | None]] = []
        for item in metric_results:
            for path, value in flatten_numeric_values(item.get("expert", {}).get("results", {})):
                metric_expert_values[path].append(value)
            for answer in item.get("mllm", {}).get("questions", []):
                qid = answer.get("id", "unknown")
                choice = answer.get("choice") or "UNPARSED"
                metric_mllm_counts[qid][choice] += 1
                metric_mllm_scores.append((qid, score_choice(choice)))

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
            "mllm_score_summary": build_score_summary(metric_mllm_scores),
        }
        summary["per_metric"][spec.metric]["score_headline"] = build_score_headline(
            summary["per_metric"][spec.metric]["mllm_score_summary"]
        )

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


def score_choice(choice: object) -> int | None:
    if not isinstance(choice, str):
        return None
    return CHOICE_TO_SCORE.get(choice.strip().upper())


def empty_score_summary() -> dict:
    return {
        "score_mapping": {
            "A": 2,
            "B": 1,
            "C": 0,
        },
        "num_scored_questions": 0,
        "num_unparsed_questions": 0,
        "score_counts": {
            "0": 0,
            "1": 0,
            "2": 0,
        },
        "total_score": 0,
        "max_score": 0,
        "percentage_of_full_score": None,
        "per_question": {},
    }


def build_score_summary(scored_answers: list[tuple[str, int | None]]) -> dict:
    summary = empty_score_summary()
    score_counts: Counter = Counter()
    per_question_values: dict[str, list[int | None]] = defaultdict(list)

    for question_id, score in scored_answers:
        qid = str(question_id or "unknown")
        per_question_values[qid].append(score)
        if score is None:
            summary["num_unparsed_questions"] += 1
            continue
        score_counts[str(score)] += 1
        summary["num_scored_questions"] += 1
        summary["total_score"] += score

    summary["score_counts"] = {str(score): score_counts.get(str(score), 0) for score in (0, 1, 2)}
    summary["max_score"] = len(scored_answers) * 2
    summary["max_score_note"] = "Full denominator: every expected question counts; unparsed/missing answers score 0."
    if summary["max_score"] > 0:
        summary["percentage_of_full_score"] = (summary["total_score"] / summary["max_score"]) * 100.0

    per_question = {}
    for qid, values in sorted(per_question_values.items()):
        numeric_scores = [score for score in values if score is not None]
        q_score_counts = Counter(str(score) for score in numeric_scores)
        total_score = sum(numeric_scores)
        max_score = len(values) * 2
        per_question[qid] = {
            "num_scored_questions": len(numeric_scores),
            "num_unparsed_questions": len(values) - len(numeric_scores),
            "score_counts": {str(score): q_score_counts.get(str(score), 0) for score in (0, 1, 2)},
            "total_score": total_score,
            "max_score": max_score,
            "max_score_note": "Full denominator: every expected question counts; unparsed/missing answers score 0.",
            "percentage_of_full_score": (total_score / max_score) * 100.0 if max_score > 0 else None,
        }
    summary["per_question"] = per_question
    return summary


def build_score_headline(score_summary: dict) -> dict:
    return {
        "total_score": score_summary.get("total_score", 0),
        "max_score": score_summary.get("max_score", 0),
        "percentage_of_full_score": score_summary.get("percentage_of_full_score"),
        "num_scored_questions": score_summary.get("num_scored_questions", 0),
        "num_unparsed_questions": score_summary.get("num_unparsed_questions", 0),
        "score_mapping": score_summary.get("score_mapping", CHOICE_TO_SCORE),
    }
