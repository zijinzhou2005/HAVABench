from types import SimpleNamespace

from eval_lib.route_result import build_metric_route_result
from eval_lib.summary import (
    build_legacy_metric_question_score_summary,
    build_metric_score_summary,
    summarize_results,
)


def result(metric: str, choices: dict[str, str]) -> dict:
    questions = [{"id": qid, "text": qid} for qid in choices]
    return {
        "metric": metric,
        "dimension": metric.split("_", 1)[0],
        "sample_id": f"{metric}_sample",
        "status": "ok",
        "questions": questions,
        "mllm": {
            "questions": [
                {"id": qid, "choice": choice}
                for qid, choice in choices.items()
            ]
        },
    }


def test_a1_gate_is_excluded_from_score() -> None:
    summary = build_legacy_metric_question_score_summary(
        "A1_Speech_Naturalness",
        [result("A1_Speech_Naturalness", {"Q1": "A", "Q2": "A", "Q3": "B", "Q4": "C"})],
    )

    assert summary["total_score"] == 3
    assert summary["max_score"] == 6
    assert summary["percentage_of_full_score"] == 50.0


def test_a1_hard_gate_failure_zeros_scored_questions() -> None:
    summary = build_legacy_metric_question_score_summary(
        "A1_Speech_Naturalness",
        [result("A1_Speech_Naturalness", {"Q1": "C", "Q2": "A", "Q3": "A", "Q4": "A"})],
    )

    assert summary["num_gate_failures"] == 1
    assert summary["total_score"] == 0
    assert summary["max_score"] == 6


def test_av3_weak_gate_caps_followup_questions() -> None:
    summary = build_legacy_metric_question_score_summary(
        "AV3_Action_Sync",
        [result("AV3_Action_Sync", {"Q1": "B", "Q2": "A", "Q3": "A", "Q4": "C"})],
    )

    sample = summary["samples"][0]
    assert sample["effective_scores"] == {"Q1": 1, "Q2": 1, "Q3": 1, "Q4": 0}
    assert summary["total_score"] == 3
    assert summary["max_score"] == 8
    assert summary["status"] == "recalibration_required_after_human_audit"


def test_av2_scalar_is_withheld() -> None:
    summary = build_legacy_metric_question_score_summary(
        "AV2_Speaker_Attribution_Turn_Taking",
        [result("AV2_Speaker_Attribution_Turn_Taking", {"Q1": "A", "Q2": "A"})],
    )

    assert summary["status"] == "withheld_no_validated_automatic_scalar"
    assert summary["percentage_of_full_score"] is None
    assert summary["expert_fusion_policy"] == "separate_evidence_only"


def test_avt1_qwen_only_scalar_is_withheld() -> None:
    summary = build_legacy_metric_question_score_summary(
        "AVT1_In_Video_Text_Consistency",
        [
            result(
                "AVT1_In_Video_Text_Consistency",
                {"Q1": "A", "Q2": "A", "Q3": "A", "Q4": "A"},
            )
        ],
    )

    assert summary["status"] == "withheld_no_validated_automatic_scalar"
    assert summary["percentage_of_full_score"] is None
    assert summary["policy"]["route_class"] == "structured_ocr_mllm_conflict_gate"


def test_v3_direct_scalar_is_withheld_for_two_stage_route() -> None:
    summary = build_legacy_metric_question_score_summary(
        "V3_Motion_Continuity",
        [result("V3_Motion_Continuity", {"Q1": "A", "Q2": "A", "Q3": "A", "Q4": "A"})],
    )

    assert summary["status"] == "withheld_specialized_score_required"
    assert summary["percentage_of_full_score"] is None


def test_vt1_weak_visible_evidence_caps_followups() -> None:
    summary = build_legacy_metric_question_score_summary(
        "VT1_Subject_Scene_Grounding",
        [
            result(
                "VT1_Subject_Scene_Grounding",
                {"Q1": "B", "Q2": "B", "Q3": "A", "Q4": "A"},
            )
        ],
    )

    sample = summary["samples"][0]
    assert sample["effective_scores"] == {"Q1": 1, "Q2": 1, "Q3": 1, "Q4": 1}
    assert summary["percentage_of_full_score"] == 50.0


def test_cross_metric_headline_is_not_averaged() -> None:
    metric = "AT3_Contextual_Speech_Appropriateness"
    summary = summarize_results(
        [result(metric, {"Q1": "A", "Q2": "A", "Q3": "A", "Q4": "A", "Q5": "A"})],
        [SimpleNamespace(metric=metric, dimension="AT")],
    )

    assert summary["score_headline"]["status"] == "not_reportable_cross_metric"
    assert summary["mllm_score_summary"]["status"] == "legacy_equal_weight_diagnostic_only"
    assert (
        summary["per_metric"][metric]["score_headline"]["status"]
        == "withheld_no_normalized_route_results"
    )


def test_final_metric_score_requires_normalized_route_result() -> None:
    metric = "AT1_Text_Recall"
    item = result(metric, {"Q1": "A"})
    item["metric_route_result"] = build_metric_route_result(
        metric=metric,
        sample_id=item["sample_id"],
        status="ok",
        label="B",
        decision_source="dual_asr_deterministic",
        hard_gates=[
            {
                "name": "required_tokens_present",
                "status": "partial",
                "evidence": "One low-risk token was missed.",
            }
        ],
    )

    summary = build_metric_score_summary(metric, [item])

    assert summary["status"] == "reportable"
    assert summary["label_counts"] == {"A": 0, "B": 1, "C": 0}
    assert summary["percentage_of_full_score"] == 50.0
    assert summary["policy"]["policy_function"].endswith(
        "score_text_recall_evidence"
    )
    assert summary["policy"]["primary"].startswith("dual multilingual ASR")
