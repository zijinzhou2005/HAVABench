from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from eval_lib.experts.a_speech_naturalness_artifact import evaluate as evaluate_a_speech_naturalness_artifact
from eval_lib.experts.dnsmos import evaluate as evaluate_dnsmos
from eval_lib.experts.v_identity_consistency import evaluate as evaluate_v_identity_consistency
from eval_lib.video_io import PreparedMedia


ExpertRunner = Callable[[dict, PreparedMedia, dict], dict]


@dataclass(frozen=True)
class ExpertRegistration:
    name: str
    runner: ExpertRunner


DEFAULT_EXPERT_REGISTRY: dict[str, tuple[ExpertRegistration, ...]] = {
    "A_Special_Audio": (ExpertRegistration(name="dnsmos", runner=evaluate_dnsmos),),
    "A_Speech_Naturalness_Artifact": (
        ExpertRegistration(
            name="a_speech_naturalness_artifact_pipeline",
            runner=evaluate_a_speech_naturalness_artifact,
        ),
    ),
    "A_Timbre_Correctness": (ExpertRegistration(name="dnsmos", runner=evaluate_dnsmos),),
    "V_Identity_Consistency": (
        ExpertRegistration(
            name="insightface_identity_consistency",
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
        "results": {},
        "errors": {},
    }

    if not registrations:
        result["status"] = "skipped_no_registered_expert"
        return result

    for registration in registrations:
        try:
            result["results"][registration.name] = registration.runner(sample, media, runtime)
        except Exception as exc:
            result["errors"][registration.name] = f"{type(exc).__name__}: {exc}"

    if result["errors"] and not result["results"]:
        result["status"] = "error"
    elif result["errors"]:
        result["status"] = "partial_error"

    return result
