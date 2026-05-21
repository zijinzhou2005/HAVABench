from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from eval_lib.experts.a_speech_naturalness_artifact import evaluate as evaluate_a_speech_naturalness_artifact
from eval_lib.experts.v_identity_consistency import evaluate as evaluate_v_identity_consistency
from eval_lib.video_io import PreparedMedia


ExpertRunner = Callable[[dict, PreparedMedia, dict], dict]


@dataclass(frozen=True)
class ExpertRegistration:
    name: str
    runner: ExpertRunner


DEFAULT_EXPERT_REGISTRY: dict[str, tuple[ExpertRegistration, ...]] = {
    "A1_Speech_Naturalness": (
        ExpertRegistration(
            name="a1_speech_quality_dnsmos",
            runner=evaluate_a_speech_naturalness_artifact,
        ),
    ),
    "V1_Visual_Temporal_Consistency": (
        ExpertRegistration(
            name="insightface_face_consistency",
            runner=evaluate_v_identity_consistency,
        ),
    ),
}


def build_expert_registry() -> dict[str, tuple[ExpertRegistration, ...]]:
    return DEFAULT_EXPERT_REGISTRY


def run_registered_experts(
    sample: dict,
    media: PreparedMedia,
    runtime: dict,
    registry: dict[str, tuple[ExpertRegistration, ...]],
) -> dict:
    registrations = registry.get(sample["metric"], ())
    result = {
        "status": "ok",
        "registered": [registration.name for registration in registrations],
        "runner_status": {},
        "results": {},
        "errors": {},
    }

    if not registrations:
        result["status"] = "skipped_no_registered_expert"
        return result

    for registration in registrations:
        try:
            runner_result = registration.runner(sample, media, runtime)
            result["results"][registration.name] = runner_result
            if isinstance(runner_result, dict):
                result["runner_status"][registration.name] = runner_result.get("status", "ok")
            else:
                result["runner_status"][registration.name] = "ok"
        except Exception as exc:
            result["runner_status"][registration.name] = "error"
            result["errors"][registration.name] = f"{type(exc).__name__}: {exc}"

    if result["errors"] and not result["results"]:
        result["status"] = "error"
    elif result["errors"] or any(
        status not in (None, "ok")
        for status in result["runner_status"].values()
    ):
        result["status"] = "partial_error"

    return result
