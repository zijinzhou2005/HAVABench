from __future__ import annotations

from collections import Counter
from typing import Any


ROUTE_RESULT_SCHEMA = "havabench_metric_route_result_v1"
LABEL_TO_SCORE = {"A": 2, "B": 1, "C": 0}
VALID_STATUSES = {"ok", "withheld", "excluded", "error"}
VALID_GATE_STATUSES = {"pass", "partial", "fail", "not_applicable"}


def build_metric_route_result(
    *,
    metric: str,
    sample_id: str,
    status: str,
    label: str | None = None,
    decision_source: str | None = None,
    route_version: str = "v1",
    hard_gates: list[dict[str, Any]] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    media: dict[str, Any] | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    normalized_label = label.strip().upper() if isinstance(label, str) else None
    result = {
        "schema": ROUTE_RESULT_SCHEMA,
        "route_version": route_version,
        "metric": metric,
        "sample_id": sample_id,
        "status": status,
        "label": normalized_label,
        "score_0_2": LABEL_TO_SCORE.get(normalized_label),
        "score_0_1": (
            LABEL_TO_SCORE[normalized_label] / 2.0
            if normalized_label in LABEL_TO_SCORE
            else None
        ),
        "decision_source": decision_source,
        "hard_gates": list(hard_gates or []),
        "evidence": list(evidence or []),
        "media": dict(media or {}),
        "reason": reason,
    }
    validate_metric_route_result(result)
    return result


def build_route_result_from_policy(
    *,
    metric: str,
    sample_id: str,
    policy_result: dict[str, Any],
    decision_source: str,
    hard_gates: list[dict[str, Any]] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    media: dict[str, Any] | None = None,
    route_version: str = "v1",
) -> dict[str, Any]:
    label = policy_result.get("label")
    policy_status = str(policy_result.get("status") or "").strip().lower()
    if policy_status == "exclude_corrupt_media":
        status = "excluded"
        label = None
        reason = "corrupt_or_unreadable_media"
    elif isinstance(label, str) and label.strip().upper() in LABEL_TO_SCORE:
        status = "ok"
        reason = None
    elif policy_status in {"error", "failed"}:
        status = "error"
        label = None
        reason = str(policy_result.get("error") or policy_status)
    else:
        status = "withheld"
        label = None
        reason = str(
            policy_result.get("reason")
            or policy_result.get("hard_gate")
            or policy_status
            or "policy_produced_no_label"
        )

    normalized_gates = list(hard_gates or [])
    policy_gate = policy_result.get("hard_gate")
    if policy_gate and policy_gate != "none":
        normalized_gates.append(
            {
                "name": str(policy_gate),
                "status": "fail",
                "evidence": str(
                    policy_result.get("evidence")
                    or policy_result.get("reason")
                    or ""
                ),
                "source": decision_source,
            }
        )
    return build_metric_route_result(
        metric=metric,
        sample_id=sample_id,
        status=status,
        label=label,
        decision_source=decision_source,
        route_version=route_version,
        hard_gates=normalized_gates,
        evidence=evidence,
        media=media,
        reason=reason,
    )


def validate_metric_route_result(result: dict[str, Any]) -> None:
    if result.get("schema") != ROUTE_RESULT_SCHEMA:
        raise ValueError(f"Unsupported route result schema: {result.get('schema')!r}")
    for key in ("metric", "sample_id", "route_version"):
        if not isinstance(result.get(key), str) or not result[key].strip():
            raise ValueError(f"Route result field {key!r} must be a non-empty string.")

    status = result.get("status")
    if status not in VALID_STATUSES:
        raise ValueError(f"Unsupported route result status: {status!r}")

    label = result.get("label")
    if status == "ok" and label not in LABEL_TO_SCORE:
        raise ValueError("An ok route result must have label A, B, or C.")
    if status != "ok" and label is not None:
        raise ValueError(f"A {status} route result must not carry a score label.")

    expected_score = LABEL_TO_SCORE.get(label)
    if result.get("score_0_2") != expected_score:
        raise ValueError("score_0_2 does not match label.")
    expected_normalized = expected_score / 2.0 if expected_score is not None else None
    if result.get("score_0_1") != expected_normalized:
        raise ValueError("score_0_1 does not match label.")

    gates = result.get("hard_gates")
    if not isinstance(gates, list):
        raise ValueError("hard_gates must be a list.")
    for gate in gates:
        if not isinstance(gate, dict):
            raise ValueError("Every hard gate must be an object.")
        if gate.get("status") not in VALID_GATE_STATUSES:
            raise ValueError(f"Unsupported hard gate status: {gate.get('status')!r}")
        if not isinstance(gate.get("name"), str) or not gate["name"].strip():
            raise ValueError("Every hard gate must have a non-empty name.")

    if not isinstance(result.get("evidence"), list):
        raise ValueError("evidence must be a list.")
    if not isinstance(result.get("media"), dict):
        raise ValueError("media must be an object.")


def summarize_metric_route_results(
    metric: str,
    results: list[dict[str, Any]],
    *,
    expected_samples: int,
) -> dict[str, Any]:
    for result in results:
        validate_metric_route_result(result)
        if result["metric"] != metric:
            raise ValueError(
                f"Route result metric mismatch: expected {metric}, got {result['metric']}"
            )

    ok_results = [result for result in results if result["status"] == "ok"]
    status_counts = Counter(result["status"] for result in results)
    label_counts = Counter(result["label"] for result in ok_results)
    total_score = sum(int(result["score_0_2"]) for result in ok_results)
    max_score = len(ok_results) * 2

    if not results:
        status = "withheld_no_normalized_route_results"
    elif len(results) != expected_samples:
        status = "withheld_incomplete_normalized_route_results"
    elif status_counts.get("error", 0):
        status = "withheld_route_errors"
    elif status_counts.get("withheld", 0):
        status = "withheld_by_metric_route"
    else:
        status = "reportable"

    return {
        "status": status,
        "metric": metric,
        "schema": ROUTE_RESULT_SCHEMA,
        "num_expected_samples": expected_samples,
        "num_route_results": len(results),
        "num_scored_samples": len(ok_results),
        "num_excluded_samples": status_counts.get("excluded", 0),
        "num_withheld_samples": status_counts.get("withheld", 0),
        "num_error_samples": status_counts.get("error", 0),
        "label_counts": {
            label: label_counts.get(label, 0)
            for label in ("A", "B", "C")
        },
        "total_score": total_score,
        "max_score": max_score,
        "percentage_of_full_score": (
            total_score / max_score * 100.0 if max_score else None
        ),
        "samples": results,
    }
