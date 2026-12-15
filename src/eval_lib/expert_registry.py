from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Callable

from eval_lib.video_io import PreparedMedia


ExpertRunner = Callable[[dict, PreparedMedia, dict], dict]


@dataclass(frozen=True)
class ExpertRegistration:
    name: str
    runner: ExpertRunner


def lazy_runner(module_name: str) -> ExpertRunner:
    def run(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
        return import_module(module_name).evaluate(sample, media, runtime)

    return run


DEFAULT_EXPERT_REGISTRY: dict[str, tuple[ExpertRegistration, ...]] = {
    "A1_Speech_Naturalness": (
        ExpertRegistration(
            name="a1_speech_quality_dnsmos",
            runner=lazy_runner("eval_lib.experts.a_speech_naturalness_artifact"),
        ),
    ),
    "A2_Timbre_Correctness": (
        ExpertRegistration(
            name="a2_timbre_acoustic_proxy",
            runner=lazy_runner("eval_lib.experts.a2_timbre_acoustic_proxy"),
        ),
        ExpertRegistration(
            name="a2_timbre_semantic_clap",
            runner=lazy_runner("eval_lib.experts.a2_timbre_semantic_clap"),
        ),
    ),
    "AT1_Text_Recall": (
        ExpertRegistration(
            name="at1_whisper_asr_exact_recall",
            runner=lazy_runner("eval_lib.experts.at1_text_recall_asr"),
        ),
    ),
    "AT2_Language_Intelligibility": (
        ExpertRegistration(
            name="at2_whisper_asr_intelligibility",
            runner=lazy_runner("eval_lib.experts.at2_language_intelligibility_asr"),
        ),
    ),
    "AV1_Lip_Sync": (
        ExpertRegistration(
            name="av1_lipsync_proxy",
            runner=lazy_runner("eval_lib.experts.av1_lipsync_proxy"),
        ),
        ExpertRegistration(
            name="av1_lipsync_external",
            runner=lazy_runner("eval_lib.experts.av1_lipsync_external"),
        ),
    ),
    "AV2_Speaker_Attribution_Turn_Taking": (
        ExpertRegistration(
            name="av2_active_speaker_proxy",
            runner=lazy_runner("eval_lib.experts.av2_active_speaker_proxy"),
        ),
        ExpertRegistration(
            name="av2_active_speaker_external",
            runner=lazy_runner("eval_lib.experts.av2_active_speaker_external"),
        ),
        ExpertRegistration(
            name="av2_diarization_optional",
            runner=lazy_runner("eval_lib.experts.av2_diarization_optional"),
        ),
        ExpertRegistration(
            name="av2_dialogue_asr_proxy",
            runner=lazy_runner("eval_lib.experts.av2_dialogue_asr_proxy"),
        ),
        ExpertRegistration(
            name="av2_voice_binding_external",
            runner=lazy_runner("eval_lib.experts.av2_voice_binding_external"),
        ),
    ),
    "AV3_Action_Sync": (
        ExpertRegistration(
            name="av3_action_sync_proxy",
            runner=lazy_runner("eval_lib.experts.av3_action_sync_proxy"),
        ),
        ExpertRegistration(
            name="av3_event_semantic_clap",
            runner=lazy_runner("eval_lib.experts.av3_event_semantic_clap"),
        ),
    ),
    "AVT1_In_Video_Text_Consistency": (
        ExpertRegistration(
            name="avt_visible_text_ocr",
            runner=lazy_runner("eval_lib.experts.avt_visible_text_ocr"),
        ),
    ),
    "AVT2_Format_Fidelity": (
        ExpertRegistration(
            name="avt_visible_text_ocr",
            runner=lazy_runner("eval_lib.experts.avt_visible_text_ocr"),
        ),
    ),
    "AVT4_Dense_Prompt_Compliance": (
        ExpertRegistration(
            name="avt_visible_text_ocr",
            runner=lazy_runner("eval_lib.experts.avt_visible_text_ocr"),
        ),
    ),
    "V1_Visual_Temporal_Consistency": (
        ExpertRegistration(
            name="insightface_face_consistency",
            runner=lazy_runner("eval_lib.experts.v_identity_consistency"),
        ),
    ),
    "V2_Structural_Integrity_Artifacts": (
        ExpertRegistration(
            name="v2_lowlevel_visual_artifact_proxy",
            runner=lazy_runner("eval_lib.experts.v2_lowlevel_visual_artifacts"),
        ),
    ),
    "V3_Motion_Continuity": (
        ExpertRegistration(
            name="v3_motion_continuity_proxy",
            runner=lazy_runner("eval_lib.experts.v3_motion_continuity_proxy"),
        ),
    ),
    "VT2_Scene_Motion_Ability_TI2V": (
        ExpertRegistration(
            name="vt2_scene_motion_proxy",
            runner=lazy_runner("eval_lib.experts.vt2_scene_motion_proxy"),
        ),
    ),
    "AVT5_UI_Screen_Layout_Reconstruction": (
        ExpertRegistration(
            name="avt_visible_text_ocr",
            runner=lazy_runner("eval_lib.experts.avt_visible_text_ocr"),
        ),
        ExpertRegistration(
            name="avt5_ui_layout_lowlevel_proxy",
            runner=lazy_runner("eval_lib.experts.avt5_ui_layout_lowlevel_proxy"),
        ),
        ExpertRegistration(
            name="avt5_ui_semantic_external",
            runner=lazy_runner("eval_lib.experts.avt5_ui_semantic_external"),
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
