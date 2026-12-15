from __future__ import annotations

import importlib
import inspect
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from eval_lib.route_result import (
    build_metric_route_result,
    build_route_result_from_policy,
)
from video_generation.generation_receipt import verify_generation_receipt


DEFAULT_ROUTE_CONFIG = Path(__file__).resolve().parents[2] / "data/evaluator_routes_v1.json"


@lru_cache(maxsize=4)
def load_route_config(path: str = str(DEFAULT_ROUTE_CONFIG)) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "havabench_metric_evaluator_routes_v1":
        raise ValueError(f"Unsupported evaluator route schema in {path}.")
    routes = payload.get("routes")
    if not isinstance(routes, dict) or len(routes) != 20:
        raise ValueError("Frozen evaluator route config must contain exactly 20 metrics.")
    return payload


def resolve_policy_function(
    metric: str,
    *,
    config_path: Path = DEFAULT_ROUTE_CONFIG,
) -> tuple[Any, dict[str, Any]]:
    config = load_route_config(str(config_path.resolve()))
    route = config["routes"].get(metric)
    if not isinstance(route, dict):
        raise KeyError(f"No frozen evaluator route for {metric}.")
    module_name, function_name = str(route["policy_function"]).rsplit(".", 1)
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise TypeError(f"Configured policy is not callable: {route['policy_function']}")
    return function, route


def validate_policy_evidence(function: Any, evidence: dict[str, Any]) -> None:
    signature = inspect.signature(function)
    accepted = set(signature.parameters)
    unknown = sorted(set(evidence) - accepted)
    missing = sorted(
        name
        for name, parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty and name not in evidence
    )
    if unknown or missing:
        details = []
        if missing:
            details.append(f"missing={missing}")
        if unknown:
            details.append(f"unknown={unknown}")
        raise ValueError("Invalid metric-route evidence: " + ", ".join(details))


def execute_metric_route(
    *,
    metric: str,
    sample_id: str,
    evidence: dict[str, Any],
    config_path: Path = DEFAULT_ROUTE_CONFIG,
    route_version: str = "v1-frozen-20260728",
    media_gate: dict[str, Any] | None = None,
    evidence_sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    function, route = resolve_policy_function(metric, config_path=config_path)

    if media_gate is not None and not media_gate.get("verified"):
        return build_metric_route_result(
            metric=metric,
            sample_id=sample_id,
            status="withheld",
            decision_source=str(route["policy_function"]),
            route_version=route_version,
            evidence=list(evidence_sources or []),
            media=media_gate,
            reason="formal_media_receipt_gate_failed:"
            + ",".join(media_gate.get("errors") or ["unknown"]),
        )

    validate_policy_evidence(function, evidence)
    policy_result = function(**evidence)
    if not isinstance(policy_result, dict):
        raise TypeError(f"{route['policy_function']} did not return an object.")

    policy_evidence = {
        "type": "metric_policy_inputs",
        "policy_function": route["policy_function"],
        "inputs": evidence,
        "policy_output": policy_result,
    }
    return build_route_result_from_policy(
        metric=metric,
        sample_id=sample_id,
        policy_result=policy_result,
        decision_source=str(route["policy_function"]),
        evidence=[*(evidence_sources or []), policy_evidence],
        media=media_gate or {},
        route_version=route_version,
    )


def build_formal_media_gate(
    *,
    media_path: Path,
    sample_id: str,
    model: str,
    prompt: str,
    reference_image_path: Path | None = None,
    allow_legacy_no_receipt: bool = False,
) -> dict[str, Any]:
    result = verify_generation_receipt(
        media_path=media_path,
        sample_id=sample_id,
        model=model,
        prompt=prompt,
        reference_image_path=reference_image_path,
    )
    if allow_legacy_no_receipt and result["errors"] == ["receipt_missing"]:
        result.update(
            {
                "status": "verified_legacy_attestation",
                "verified": True,
                "errors": [],
                "warnings": ["legacy_media_has_no_generation_receipt"],
                "provenance": "frozen_pre_receipt_media",
            }
        )
    result["formal"] = True
    result.pop("receipt", None)
    return result
