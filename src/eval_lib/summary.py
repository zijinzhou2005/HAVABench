from __future__ import annotations

from collections import Counter, defaultdict

from eval_lib.metric_route_executor import load_route_config
from eval_lib.route_result import summarize_metric_route_results


CHOICE_TO_SCORE = {
    "A": 2,
    "B": 1,
    "C": 0,
}

HUMAN_AUDIT_RECALIBRATION_REQUIRED = {
    "A2_Timbre_Correctness",
    "V1_Visual_Temporal_Consistency",
    "V2_Structural_Integrity_Artifacts",
    "V3_Motion_Continuity",
    "AV1_Lip_Sync",
    "AV2_Speaker_Attribution_Turn_Taking",
    "AV3_Action_Sync",
    "AT2_Language_Intelligibility",
    "AT3_Contextual_Speech_Appropriateness",
    "VT1_Subject_Scene_Grounding",
    "VT2_Scene_Motion_Ability_TI2V",
    "AVT4_Dense_Prompt_Compliance",
    "AVT5_UI_Screen_Layout_Reconstruction",
}

# These policies are the frozen validation candidates from the 2026-07-24
# evaluator audit. They govern only MLLM question aggregation. Expert outputs
# remain separate evidence and are never averaged into these scores.
METRIC_SCORING_POLICIES = {
    "A1_Speech_Naturalness": {
        "route_class": "scope_gated_qwen_plus_expert",
        "score_source": "mllm_questions",
        "aggregation": "exclude_hard_gate",
        "gate_questions": ("Q1",),
        "scored_questions": ("Q2", "Q3", "Q4"),
    },
    "A2_Timbre_Correctness": {
        "route_class": "scope_gated_qwen_plus_expert",
        "score_source": "mllm_questions",
        "aggregation": "exclude_hard_gate",
        "gate_questions": ("Q1",),
        "scored_questions": ("Q2", "Q3", "Q4"),
    },
    "AT1_Text_Recall": {
        "route_class": "specialist_primary_qwen_diagnostic",
        "score_source": "specialist_required",
        "aggregation": "withheld",
        "gate_questions": ("Q4",),
        "scored_questions": ("Q1", "Q2", "Q3"),
    },
    "AT2_Language_Intelligibility": {
        "route_class": "scope_gated_qwen_plus_expert",
        "score_source": "mllm_questions",
        "aggregation": "cap_followups_by_gate",
        "gate_questions": ("Q1",),
        "scored_questions": None,
    },
    "AT3_Contextual_Speech_Appropriateness": {
        "route_class": "qwen_primary",
        "score_source": "mllm_questions",
        "aggregation": "mean",
        "gate_questions": (),
        "scored_questions": None,
    },
    "AV1_Lip_Sync": {
        "route_class": "specialist_primary_qwen_diagnostic",
        "score_source": "specialist_required",
        "aggregation": "withheld",
        "gate_questions": ("Q1",),
        "scored_questions": (),
    },
    "AV2_Speaker_Attribution_Turn_Taking": {
        "route_class": "structured_evidence_bundle_mandatory_human_gate",
        "score_source": "structured_evidence_bundle",
        "aggregation": "withheld",
        "gate_questions": ("Q2",),
        "scored_questions": (),
    },
    "AV3_Action_Sync": {
        "route_class": "scope_gated_qwen_plus_expert",
        "score_source": "mllm_questions",
        "aggregation": "cap_followups_by_gate",
        "gate_questions": ("Q1",),
        "scored_questions": None,
    },
    "AVT1_In_Video_Text_Consistency": {
        "route_class": "structured_ocr_mllm_conflict_gate",
        "score_source": "structured_evidence_bundle",
        "aggregation": "withheld",
        "gate_questions": ("Q1",),
        "scored_questions": (),
    },
    "AVT2_Format_Fidelity": {
        "route_class": "qwen_two_stage_primary",
        "score_source": "mllm_questions",
        "aggregation": "cap_followups_by_gate",
        "gate_questions": ("Q1", "Q2"),
        "scored_questions": None,
    },
    "AVT3_Fictional_Rare_Scene_Coherence": {
        "route_class": "qwen_two_stage_primary",
        "score_source": "mllm_questions",
        "aggregation": "cap_followups_by_gate",
        "gate_questions": ("Q1",),
        "scored_questions": None,
    },
    "AVT4_Dense_Prompt_Compliance": {
        "route_class": "qwen_atomic_checklist_primary",
        "score_source": "mllm_questions",
        "aggregation": "atomic_mean_with_critical_failure_flag",
        "gate_questions": (),
        "critical_questions": ("Q1", "Q2", "Q3", "Q4"),
        "scored_questions": None,
    },
    "AVT5_UI_Screen_Layout_Reconstruction": {
        "route_class": "structured_qwen_primary_ocr_aux",
        "score_source": "mllm_questions",
        "aggregation": "cap_followups_by_gate",
        "gate_questions": ("Q1",),
        "scored_questions": None,
    },
    "V1_Visual_Temporal_Consistency": {
        "route_class": "scope_gated_qwen_plus_expert",
        "score_source": "mllm_questions",
        "aggregation": "mean",
        "gate_questions": (),
        "scored_questions": None,
    },
    "V2_Structural_Integrity_Artifacts": {
        "route_class": "qwen_two_stage_primary",
        "score_source": "mllm_questions",
        "aggregation": "mean",
        "gate_questions": (),
        "scored_questions": None,
    },
    "V3_Motion_Continuity": {
        "route_class": "qwen_two_stage_primary",
        "score_source": "specialized_required",
        "aggregation": "withheld",
        "gate_questions": ("Q1",),
        "scored_questions": (),
    },
    "VT1_Subject_Scene_Grounding": {
        "route_class": "qwen_visible_evidence_primary",
        "score_source": "mllm_questions",
        "aggregation": "cap_followups_by_gate",
        "gate_questions": ("Q1", "Q2"),
        "scored_questions": None,
    },
    "VT2_Scene_Motion_Ability_TI2V": {
        "route_class": "qwen_two_stage_primary",
        "score_source": "mllm_questions",
        "aggregation": "cap_followups_by_gate",
        "gate_questions": ("Q1", "Q2"),
        "scored_questions": None,
    },
    "VT3_Prompt_Following": {
        "route_class": "qwen_atomic_checklist_primary",
        "score_source": "mllm_questions",
        "aggregation": "atomic_mean_with_critical_failure_flag",
        "gate_questions": (),
        "critical_questions": ("Q1", "Q2", "Q3", "Q4"),
        "scored_questions": None,
    },
    "VT4_Camera_Control": {
        "route_class": "qwen_primary_expert_aux",
        "score_source": "mllm_questions",
        "aggregation": "mean",
        "gate_questions": (),
        "scored_questions": None,
    },
}


def summarize_results(all_results: list[dict], prompt_specs: list) -> dict:
    summary = {
        "num_metrics": len(prompt_specs),
        "metrics": [spec.metric for spec in prompt_specs],
        "dimensions": sorted({spec.dimension for spec in prompt_specs}),
        "score_headline": {
            "status": "not_reportable_cross_metric",
            "reason": "Metric scores use different scoped routes and are not averaged across metrics.",
        },
        "expert_fusion_policy": "Expert and MLLM scores are reported separately; no unconditional scalar averaging.",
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
        "mllm_timing_summary": empty_timing_summary(),
        "per_metric": {},
    }

    expert_values: dict[str, list[float]] = defaultdict(list)
    mllm_counts: dict[str, Counter] = defaultdict(Counter)
    mllm_scores: list[tuple[str, int | None]] = []
    mllm_timings: list[float] = []
    per_metric_samples: dict[str, list[dict]] = defaultdict(list)

    for item in all_results:
        per_metric_samples[item["metric"]].append(item)

        expert_results = item.get("expert", {}).get("results", {})
        for path, value in flatten_numeric_values(expert_results):
            expert_values[path].append(value)

        mllm_result = item.get("mllm", {})
        timing = mllm_result.get("timing", {})
        elapsed = timing.get("elapsed_seconds")
        if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
            mllm_timings.append(float(elapsed))
        for answer in mllm_result.get("questions", []):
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
    summary["mllm_timing_summary"] = build_timing_summary(mllm_timings)
    summary["mllm_score_summary"]["status"] = "legacy_equal_weight_diagnostic_only"

    for spec in prompt_specs:
        metric_results = per_metric_samples.get(spec.metric, [])
        metric_expert_values: dict[str, list[float]] = defaultdict(list)
        metric_mllm_counts: dict[str, Counter] = defaultdict(Counter)
        metric_mllm_scores: list[tuple[str, int | None]] = []
        metric_mllm_timings: list[float] = []
        for item in metric_results:
            for path, value in flatten_numeric_values(item.get("expert", {}).get("results", {})):
                metric_expert_values[path].append(value)
            mllm_result = item.get("mllm", {})
            timing = mllm_result.get("timing", {})
            elapsed = timing.get("elapsed_seconds")
            if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
                metric_mllm_timings.append(float(elapsed))
            for answer in mllm_result.get("questions", []):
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
            "mllm_timing_summary": build_timing_summary(metric_mllm_timings),
            "metric_score_summary": build_metric_score_summary(spec.metric, metric_results),
        }
        summary["per_metric"][spec.metric]["mllm_score_summary"][
            "status"
        ] = "legacy_equal_weight_diagnostic_only"
        summary["per_metric"][spec.metric]["score_headline"] = build_metric_score_headline(
            summary["per_metric"][spec.metric]["metric_score_summary"]
        )

    return summary


def build_metric_score_summary(metric: str, results: list[dict]) -> dict:
    route = load_route_config()["routes"].get(metric)
    if route is None:
        return {
            "status": "withheld_missing_metric_policy",
            "metric": metric,
            "expert_fusion_policy": "separate_evidence_only",
        }

    route_results = [
        item["metric_route_result"]
        for item in results
        if isinstance(item.get("metric_route_result"), dict)
    ]
    route_summary = summarize_metric_route_results(
        metric,
        route_results,
        expected_samples=len(results),
    )
    route_summary["policy"] = {
        "policy_function": route["policy_function"],
        "input": route["input"],
        "primary": route["primary"],
        "specialists": list(route["specialists"]),
        "decision": route["decision"],
        "hard_gates": list(route["hard_gates"]),
        "mllm_role": route["mllm_role"],
        "status": route["status"],
    }
    route_summary["expert_fusion_policy"] = (
        "metric-specific route decision; no unconditional scalar averaging"
    )
    return route_summary


def build_legacy_metric_question_score_summary(metric: str, results: list[dict]) -> dict:
    """Retain the pre-route question aggregation for diagnostics only."""
    policy = METRIC_SCORING_POLICIES.get(metric)
    if policy is None:
        return {
            "status": "withheld_missing_metric_policy",
            "metric": metric,
            "expert_fusion_policy": "separate_evidence_only",
        }

    policy_view = {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in policy.items()
    }
    summary = {
        "status": "candidate_pending_human_validation",
        "metric": metric,
        "policy": policy_view,
        "expert_fusion_policy": "separate_evidence_only",
        "num_samples": len(results),
        "num_scored_samples": 0,
        "num_gate_failures": 0,
        "num_critical_failures": 0,
        "total_score": 0,
        "max_score": 0,
        "percentage_of_full_score": None,
        "samples": [],
    }
    if policy["aggregation"] == "withheld":
        summary["status"] = {
            "specialist_required": "withheld_specialist_score_required",
            "specialized_required": "withheld_specialized_score_required",
            "structured_evidence_bundle": "withheld_no_validated_automatic_scalar",
            "pending_human_route_selection": "withheld_pending_human_route_selection",
        }.get(policy["score_source"], "withheld_by_policy")
        return summary

    for item in results:
        sample_summary = score_metric_sample(item, policy)
        summary["samples"].append(sample_summary)
        summary["num_scored_samples"] += int(sample_summary["max_score"] > 0)
        summary["num_gate_failures"] += int(sample_summary["gate_failed"])
        summary["num_critical_failures"] += int(sample_summary["critical_failure"])
        summary["total_score"] += sample_summary["total_score"]
        summary["max_score"] += sample_summary["max_score"]

    if summary["max_score"] > 0:
        summary["percentage_of_full_score"] = (
            summary["total_score"] / summary["max_score"]
        ) * 100.0
    if metric in HUMAN_AUDIT_RECALIBRATION_REQUIRED:
        summary["status"] = "recalibration_required_after_human_audit"
    return summary


def score_metric_sample(item: dict, policy: dict) -> dict:
    answers = {
        str(answer.get("id") or "unknown"): score_choice(answer.get("choice"))
        for answer in item.get("mllm", {}).get("questions", [])
    }
    expected_qids = [
        str(question.get("id") or "unknown")
        for question in item.get("questions", [])
        if isinstance(question, dict)
    ]
    if not expected_qids:
        expected_qids = sorted(answers)
    configured_scored = policy.get("scored_questions")
    scored_qids = list(configured_scored) if configured_scored is not None else expected_qids
    gate_qids = list(policy.get("gate_questions") or ())
    raw_scores = {qid: answers.get(qid) for qid in scored_qids}
    numeric_scores = {qid: (score if score is not None else 0) for qid, score in raw_scores.items()}
    gate_scores = {
        qid: answers.get(qid) if answers.get(qid) is not None else 0
        for qid in gate_qids
    }
    weakest_gate = min(gate_scores.values()) if gate_scores else 2
    gate_failed = bool(gate_scores) and weakest_gate == 0

    aggregation = policy["aggregation"]
    if aggregation == "exclude_hard_gate" and gate_failed:
        effective_scores = {qid: 0 for qid in scored_qids}
    elif aggregation == "cap_followups_by_gate":
        effective_scores = {
            qid: score if qid in gate_qids else min(score, weakest_gate)
            for qid, score in numeric_scores.items()
        }
    else:
        effective_scores = numeric_scores

    critical_qids = list(policy.get("critical_questions") or ())
    critical_failure = any(
        (answers.get(qid) if answers.get(qid) is not None else 0) == 0
        for qid in critical_qids
    )
    total_score = sum(effective_scores.values())
    max_score = len(scored_qids) * 2
    return {
        "sample_id": item.get("sample_id"),
        "status": item.get("status"),
        "gate_scores": gate_scores,
        "gate_failed": gate_failed,
        "critical_failure": critical_failure,
        "raw_scores": raw_scores,
        "effective_scores": effective_scores,
        "num_unparsed_questions": sum(score is None for score in raw_scores.values()),
        "total_score": total_score,
        "max_score": max_score,
        "percentage_of_full_score": (total_score / max_score) * 100.0 if max_score else None,
    }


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


def empty_timing_summary() -> dict:
    return {
        "num_timed_requests": 0,
        "total_elapsed_seconds": 0.0,
        "mean_elapsed_seconds": None,
        "min_elapsed_seconds": None,
        "max_elapsed_seconds": None,
    }


def build_timing_summary(values: list[float]) -> dict:
    summary = empty_timing_summary()
    if not values:
        return summary
    total = sum(values)
    summary.update(
        {
            "num_timed_requests": len(values),
            "total_elapsed_seconds": total,
            "mean_elapsed_seconds": total / len(values),
            "min_elapsed_seconds": min(values),
            "max_elapsed_seconds": max(values),
        }
    )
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


def build_metric_score_headline(metric_score_summary: dict) -> dict:
    return {
        "status": metric_score_summary.get("status"),
        "route_class": metric_score_summary.get("policy", {}).get("route_class"),
        "score_source": metric_score_summary.get("policy", {}).get("score_source"),
        "total_score": metric_score_summary.get("total_score"),
        "max_score": metric_score_summary.get("max_score"),
        "percentage_of_full_score": metric_score_summary.get("percentage_of_full_score"),
        "num_scored_samples": metric_score_summary.get("num_scored_samples", 0),
        "num_gate_failures": metric_score_summary.get("num_gate_failures", 0),
        "num_critical_failures": metric_score_summary.get("num_critical_failures", 0),
        "expert_fusion_policy": metric_score_summary.get("expert_fusion_policy"),
    }
