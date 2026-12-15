#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from eval_lib.action_sync_judge import build_action_sync_extraction_prompt, score_action_sync_extraction  # noqa: E402
from eval_lib.audio_timbre_judge import build_audio_timbre_extraction_prompt, score_audio_timbre_extraction  # noqa: E402
from eval_lib.camera_control_judge import (  # noqa: E402
    build_camera_control_extraction_prompt,
    score_camera_control_extraction,
)
from eval_lib.lip_sync_judge import build_lip_sync_extraction_prompt, score_lip_sync_extraction  # noqa: E402
from eval_lib.motion_continuity_judge import (  # noqa: E402
    build_motion_continuity_extraction_prompt,
    score_motion_continuity_extraction,
)
from eval_lib.prompt_following_judge import (  # noqa: E402
    build_prompt_following_extraction_prompt,
    score_prompt_following_extraction,
)
from eval_lib.scene_motion_judge import build_scene_motion_extraction_prompt, score_scene_motion_extraction  # noqa: E402
from eval_lib.speaker_attribution_judge import (  # noqa: E402
    build_speaker_attribution_extraction_prompt,
    score_speaker_attribution_extraction,
)
from eval_lib.structural_artifact_judge import (  # noqa: E402
    build_structural_artifact_extraction_prompt,
    score_structural_artifact_extraction,
)
from eval_lib.subject_scene_grounding_judge import (  # noqa: E402
    build_subject_scene_grounding_extraction_prompt,
    score_subject_scene_grounding_extraction,
)
from eval_lib.video_io import guess_mime_type, prepare_sample_media, read_file_base64  # noqa: E402
from eval_lib.visual_temporal_consistency_judge import (  # noqa: E402
    build_visual_temporal_extraction_prompt,
    score_visual_temporal_extraction,
)


DEFAULT_MODEL = os.getenv(
    "QWEN_MODEL",
    os.getenv("MLLM_MODEL", "qwen3-omni-30b-a3b-instruct"),
)
DEFAULT_BASE_URLS = os.getenv(
    "QWEN_BASE_URLS",
    os.getenv("MLLM_BASE_URLS", "http://127.0.0.1:8901"),
)
DEFAULT_OUTPUT_DIR = Path("outputs/qwen_specialized_probe/specialized_metric_two_stage")
CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE | re.MULTILINE)


PromptBuilder = Callable[[dict[str, Any], bool], str]
Scorer = Callable[[dict[str, Any] | None], dict[str, Any]]


@dataclass(frozen=True)
class MetricConfig:
    short: str
    metric_id: str
    dimension: str
    prompt_json: Path
    required_keys: tuple[str, ...]
    include_audio: bool
    system_prompt: str
    builder: PromptBuilder
    scorer: Scorer
    qwen_instruction: str
    include_image: bool = True
    include_video: bool = True


def _v1_builder(sample: dict[str, Any], has_reference_image: bool) -> str:
    del has_reference_image
    return build_visual_temporal_extraction_prompt(sample)


def _a2_builder(sample: dict[str, Any], has_reference_image: bool) -> str:
    del has_reference_image
    return build_audio_timbre_extraction_prompt(sample)


def _v3_builder(sample: dict[str, Any], has_reference_image: bool) -> str:
    return build_motion_continuity_extraction_prompt(sample, has_reference_image=has_reference_image)


def _v2_builder(sample: dict[str, Any], has_reference_image: bool) -> str:
    return build_structural_artifact_extraction_prompt(sample, has_reference_image=has_reference_image)


def _av3_builder(sample: dict[str, Any], has_reference_image: bool) -> str:
    del has_reference_image
    return build_action_sync_extraction_prompt(sample)


def _av2_builder(sample: dict[str, Any], has_reference_image: bool) -> str:
    del has_reference_image
    return build_speaker_attribution_extraction_prompt(sample)


def _vt1_builder(sample: dict[str, Any], has_reference_image: bool) -> str:
    del has_reference_image
    return build_subject_scene_grounding_extraction_prompt(sample)


def _vt2_builder(sample: dict[str, Any], has_reference_image: bool) -> str:
    del has_reference_image
    return build_scene_motion_extraction_prompt(sample)


def _vt3_builder(sample: dict[str, Any], has_reference_image: bool) -> str:
    del has_reference_image
    return build_prompt_following_extraction_prompt(sample)


def _vt4_builder(sample: dict[str, Any], has_reference_image: bool) -> str:
    del has_reference_image
    return build_camera_control_extraction_prompt(sample)


METRICS: dict[str, MetricConfig] = {
    "A2": MetricConfig(
        short="A2",
        metric_id="A2_Timbre_Correctness",
        dimension="A",
        prompt_json=REPO_ROOT / "data/prompts/A/A2_Timbre_Correctness.json",
        required_keys=(
            "target_source_presence",
            "timbre_identity_match",
            "timbre_stability_dominance",
            "realism_artifact_control",
            "non_target_leakage_control",
        ),
        include_audio=True,
        system_prompt=(
            "You are a strict HAVABench audio timbre correctness auditor. "
            "Return valid JSON only and avoid prompt-based assumptions."
        ),
        builder=_a2_builder,
        scorer=score_audio_timbre_extraction,
        qwen_instruction=(
            "Qwen-specific instruction: return only the final JSON object; do not output "
            "<think> blocks, Markdown, or extra notes. Judge the attached audio only. "
            "Do not use the video, image, or visible source to infer timbre success."
        ),
        include_image=False,
        include_video=False,
    ),
    "AV1": MetricConfig(
        short="AV1",
        metric_id="AV1_Lip_Sync",
        dimension="AV",
        prompt_json=REPO_ROOT / "data/prompts/AV/AV1_Lip_Sync.json",
        required_keys=(
            "mouth_face_visibility",
            "foreground_speech_or_singing",
            "global_start_end_alignment",
            "local_syllable_mouth_alignment",
            "pause_silence_or_sustained_shape_behavior",
            "speaker_binding",
        ),
        include_audio=True,
        system_prompt=(
            "You are a strict HAVABench lip synchronization auditor. "
            "Return valid JSON only and avoid prompt-based assumptions."
        ),
        builder=lambda sample, has_reference_image: build_lip_sync_extraction_prompt(sample),
        scorer=score_lip_sync_extraction,
        qwen_instruction=(
            "Qwen-specific instruction: return only the final JSON object; do not output "
            "<think> blocks, Markdown, or extra notes. Inspect the video frames and the "
            "attached audio together. Do not reward a clip where speech exists but the "
            "mouth is hidden, a visible mouth moves without matching audio, or the voice "
            "is bound to the wrong speaker/source."
        ),
    ),
    "V1": MetricConfig(
        short="V1",
        metric_id="V1_Visual_Temporal_Consistency",
        dimension="V",
        prompt_json=REPO_ROOT / "data/prompts/V/V1_Visual_Temporal_Consistency.json",
        required_keys=(
            "temporal_trace",
            "subject_identity_consistency",
            "clothing_body_consistency",
            "scene_anchor_consistency",
            "prop_object_persistence",
            "reappearance_long_range_consistency",
        ),
        include_audio=False,
        system_prompt=(
            "You are a strict HAVABench visual temporal consistency auditor. "
            "Return valid JSON only and avoid prompt-based assumptions."
        ),
        builder=_v1_builder,
        scorer=score_visual_temporal_extraction,
        qwen_instruction=(
            "Qwen-specific instruction: return only the final JSON object; do not output "
            "<think> blocks, Markdown, or extra notes. Score the muted generated video only. "
            "Inspect start, middle, and end frames. Mark a detail stable only when it is "
            "actually visible over time; do not reward a generic person or scene just because "
            "the prompt names one."
        ),
    ),
    "VT1": MetricConfig(
        short="VT1",
        metric_id="VT1_Subject_Scene_Grounding",
        dimension="VT",
        prompt_json=REPO_ROOT / "data/prompts/VT/VT1_Subject_Scene_Grounding.json",
        required_keys=(
            "subject_role_identity",
            "outfit_and_key_prop",
            "scene_background_anchors",
            "pose_framing_behavior",
            "subject_scene_coherence",
            "specificity_non_generic",
        ),
        include_audio=False,
        system_prompt=(
            "You are a strict HAVABench subject-scene grounding auditor. "
            "Return valid JSON only and avoid prompt-based assumptions."
        ),
        builder=_vt1_builder,
        scorer=score_subject_scene_grounding_extraction,
        qwen_instruction=(
            "Qwen-specific instruction: return only the final JSON object; do not output "
            "<think> blocks, Markdown, or extra notes. Use visible evidence only. Do not "
            "reward a generic person/background when the requested role, outfit, prop, "
            "scene anchor, or format cue is missing."
        ),
    ),
    "VT2": MetricConfig(
        short="VT2",
        metric_id="VT2_Scene_Motion_Ability_TI2V",
        dimension="VT",
        prompt_json=REPO_ROOT / "data/prompts/VT/VT2_Scene_Motion_Ability_TI2V.json",
        required_keys=(
            "reference_start_preservation",
            "motion_trace",
            "motion_activation",
            "requested_motion_match",
            "motion_quality",
            "anchor_stability",
        ),
        include_audio=False,
        system_prompt=(
            "You are a strict HAVABench TI2V scene-motion auditor. "
            "Return valid JSON only and avoid prompt-based assumptions."
        ),
        builder=_vt2_builder,
        scorer=score_scene_motion_extraction,
        qwen_instruction=(
            "Qwen-specific instruction: return only the final JSON object; do not output "
            "<think> blocks, Markdown, or extra notes. Compare the reference image and "
            "generated video. Do not count a static image, camera-only zoom/pan, flicker, "
            "fade, hard cut, or teleporting scene swap as real requested subject/object/"
            "background motion."
        ),
    ),
    "VT3": MetricConfig(
        short="VT3",
        metric_id="VT3_Prompt_Following",
        dimension="VT",
        prompt_json=REPO_ROOT / "data/prompts/VT/VT3_Prompt_Following.json",
        required_keys=(
            "prompt_trace",
            "scene_subject_grounding",
            "key_element_following",
            "action_or_order_following",
            "layout_or_style_following",
            "generic_substitution_absence",
        ),
        include_audio=False,
        system_prompt=(
            "You are a strict HAVABench prompt-following auditor. "
            "Return valid JSON only and avoid prompt-based assumptions."
        ),
        builder=_vt3_builder,
        scorer=score_prompt_following_extraction,
        qwen_instruction=(
            "Qwen-specific instruction: return only the final JSON object; do not output "
            "<think> blocks, Markdown, or extra notes. Use visual evidence from the full "
            "muted clip. Extract what is actually visible before judging scene, role, "
            "outfit, props, action/order, layout/style, and non-generic constraints."
        ),
    ),
    "VT4": MetricConfig(
        short="VT4",
        metric_id="VT4_Camera_Control",
        dimension="VT",
        prompt_json=REPO_ROOT / "data/prompts/VT/VT4_Camera_Control.json",
        required_keys=(
            "camera_trace",
            "requested_operation",
            "transition_quality",
            "framing_readability",
            "post_camera_consistency",
            "spatial_action_visibility",
        ),
        include_audio=False,
        system_prompt=(
            "You are a strict HAVABench camera-control auditor. "
            "Return valid JSON only and avoid prompt-based assumptions."
        ),
        builder=_vt4_builder,
        scorer=score_camera_control_extraction,
        qwen_instruction=(
            "Qwen-specific instruction: return only the final JSON object; do not output "
            "<think> blocks, Markdown, or extra notes. Use visual evidence from the full "
            "muted clip. Describe the actual camera/framing sequence before scoring the "
            "requested operation, direction, target, order, and subject-vs-camera motion."
        ),
    ),
    "V3": MetricConfig(
        short="V3",
        metric_id="V3_Motion_Continuity",
        dimension="V",
        prompt_json=REPO_ROOT / "data/prompts/V/V3_Motion_Continuity.json",
        required_keys=(
            "motion_trace",
            "checkpoint_completion",
            "motion_activation",
            "temporal_continuity",
            "physical_plausibility",
            "contact_spatial_stability",
        ),
        include_audio=False,
        system_prompt=(
            "You are a strict HAVABench motion continuity auditor. "
            "Return valid JSON only and avoid prompt-based assumptions."
        ),
        builder=_v3_builder,
        scorer=score_motion_continuity_extraction,
        qwen_instruction=(
            "Qwen-specific instruction: return only the final JSON object; do not output "
            "<think> blocks, Markdown, or extra notes. Score the muted generated video only. "
            "Track concrete visible motion events before scoring. Static frames, pure camera "
            "zoom/pan, looping, flicker, or prompt text do not count as requested motion."
        ),
    ),
    "V2": MetricConfig(
        short="V2",
        metric_id="V2_Structural_Integrity_Artifacts",
        dimension="V",
        prompt_json=REPO_ROOT / "data/prompts/V/V2_Structural_Integrity_Artifacts.json",
        required_keys=(
            "structural_trace",
            "target_region_visibility",
            "human_anatomy_integrity",
            "object_background_integrity",
            "contact_occlusion_plausibility",
            "local_artifact_absence",
        ),
        include_audio=False,
        system_prompt=(
            "You are a strict HAVABench structural integrity and visual artifact auditor. "
            "Return valid JSON only and avoid prompt-based assumptions."
        ),
        builder=_v2_builder,
        scorer=score_structural_artifact_extraction,
        qwen_instruction=(
            "Qwen-specific instruction: return only the final JSON object; do not output "
            "<think> blocks, Markdown, or extra notes. Score the muted generated video only. "
            "Inspect face, mouth, hands, fingers, limbs, object boundaries, contact regions, "
            "and local artifacts across start, middle, and end frames. Do not reward a clip "
            "when the target region is hidden or too small to judge."
        ),
    ),
    "AV3": MetricConfig(
        short="AV3",
        metric_id="AV3_Action_Sync",
        dimension="AV",
        prompt_json=REPO_ROOT / "data/prompts/AV/AV3_Action_Sync.json",
        required_keys=(
            "visible_event_extraction",
            "audio_event_extraction",
            "onset_alignment",
            "rhythm_duration",
            "source_binding_wrong_sound",
            "order_or_reaction_logic",
        ),
        include_audio=True,
        system_prompt=(
            "You are a strict HAVABench action-sound synchronization auditor. "
            "Return valid JSON only and avoid prompt-based assumptions."
        ),
        builder=_av3_builder,
        scorer=score_action_sync_extraction,
        qwen_instruction=(
            "Qwen-specific instruction: return only the final JSON object; do not output "
            "<think> blocks, Markdown, or extra notes. Inspect both visible motion and the "
            "attached audio. Do not reward a different generated action just because it has "
            "internally synchronized sound; missing requested visible or audible events should "
            "drive downstream synchronization fields to failed or unjudgeable."
        ),
    ),
    "AV2": MetricConfig(
        short="AV2",
        metric_id="AV2_Speaker_Attribution_Turn_Taking",
        dimension="AV",
        prompt_json=REPO_ROOT
        / "data/prompts/AV/AV2_Speaker_Attribution_Turn_Taking.json",
        required_keys=(
            "dialogue_trace",
            "active_speaker_localization",
            "voice_person_binding",
            "turn_order_boundaries",
            "silent_listener_control",
            "offscreen_visible_policy",
        ),
        include_audio=True,
        system_prompt=(
            "You are a strict HAVABench speaker attribution and turn-taking auditor. "
            "Return valid JSON only and avoid prompt-based assumptions."
        ),
        builder=_av2_builder,
        scorer=score_speaker_attribution_extraction,
        qwen_instruction=(
            "Qwen-specific instruction: return only the final JSON object; do not output "
            "<think> blocks, Markdown, or extra notes. Inspect video and audio together. "
            "Trace each audible turn before judging. Do not reward dialogue merely because "
            "speech exists; visible/offscreen source, voice-person binding, turn order, "
            "boundaries, and silent listeners must match the sample-specific request."
        ),
    ),
}


def split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_ids(value: str | None) -> set[int] | None:
    if not value:
        return None
    ids: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            ids.update(range(int(start), int(end) + 1))
        else:
            ids.add(int(part))
    return ids


def parse_chat_template_kwargs(raw_value: str | None) -> dict[str, Any] | None:
    if raw_value is None or not raw_value.strip():
        return None
    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--chat-template-kwargs must be a JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--chat-template-kwargs must parse to a JSON object.")
    return parsed


def load_prompt_package(path: Path) -> dict[str, Any]:
    package = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(package, dict) or not isinstance(package.get("samples"), list):
        raise ValueError(f"Invalid prompt package: {path}")
    return package


def build_lookup(package: dict[str, Any]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for sample in package["samples"]:
        sample_id = str(sample.get("sample_id") or "")
        numeric_id = str(sample.get("id") or "")
        if sample_id:
            lookup[sample_id] = sample
        if numeric_id:
            lookup[numeric_id] = sample
    return lookup


def rows_from_package(
    config: MetricConfig,
    package: dict[str, Any],
    *,
    video_models: list[str],
    ids: set[int] | None,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for sample in package["samples"]:
        sample_id = int(sample["id"])
        if ids is not None and sample_id not in ids:
            continue
        for video_model in video_models:
            rows.append(
                {
                    "metric_short": config.short,
                    "metric": config.metric_id,
                    "sample_id": str(sample.get("sample_id") or f"{config.metric_id}_{sample_id:03d}"),
                    "id": str(sample_id),
                    "video_model": video_model,
                }
            )
    return rows


def data_url(path: Path) -> str:
    return f"data:{guess_mime_type(path)};base64,{read_file_base64(path)}"


def endpoint_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def build_content(
    *,
    config: MetricConfig,
    sample: dict[str, Any],
    media: Any,
    num_frames: int,
) -> list[dict[str, Any]]:
    has_reference_image = media.image_path is not None
    prompt = "/no_think\n" + config.builder(sample, has_reference_image)
    prompt += "\n\n" + config.qwen_instruction
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if config.include_image and media.image_path is not None:
        content.append({"type": "image_url", "image_url": {"url": data_url(media.image_path)}})
    if config.include_video and media.video_path is not None:
        content.append(
            {
                "type": "video_url",
                "video_url": {"url": data_url(media.video_path), "num_frames": num_frames},
            }
        )
    if config.include_audio and media.audio_path is not None:
        content.append({"type": "audio_url", "audio_url": {"url": data_url(media.audio_path)}})
    return content


def post_openai_chat(
    *,
    base_url: str,
    model: str,
    content: list[dict[str, Any]],
    system_prompt: str,
    timeout_sec: int,
    max_tokens: int,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], float, int, int]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        endpoint_url(base_url),
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            response_body = response.read()
            parsed = json.loads(response_body.decode("utf-8"))
            return parsed, time.perf_counter() - started, len(body), len(response_body)
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {error_body}") from exc


def extract_message_text(payload: dict[str, Any]) -> str:
    texts: list[str] = []
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
    return "\n\n".join(texts).strip()


def parse_jsonish(text: str, required_keys: tuple[str, ...]) -> dict[str, Any] | None:
    if not text:
        return None
    cleaned = CODE_FENCE_RE.sub("", text.strip()).strip()
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            candidates.append(parsed)
    for candidate in candidates:
        if all(key in candidate for key in required_keys):
            return candidate
    return candidates[0] if candidates else None


def enrich_sample(config: MetricConfig, package: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    enriched = dict(sample)
    enriched.setdefault("metric", package.get("metric_id") or config.metric_id)
    enriched.setdefault("dimension", package.get("dimension") or config.dimension)
    return enriched


def run_row(
    *,
    index: int,
    row: dict[str, str],
    packages: dict[str, dict[str, Any]],
    lookups: dict[str, dict[str, dict[str, Any]]],
    args: argparse.Namespace,
    base_urls: list[str],
) -> dict[str, Any]:
    config = METRICS[row["metric_short"]]
    package = packages[config.short]
    lookup = lookups[config.short]
    raw_sample = lookup.get(row.get("sample_id") or "") or lookup.get(str(row.get("id") or ""))
    if raw_sample is None:
        return {"status": "missing_sample", **row}

    sample = enrich_sample(config, package, raw_sample)
    video_model = row["video_model"]
    video_path = args.video_root / video_model / str(sample.get("video_path") or "")
    result: dict[str, Any] = {
        "status": "ok",
        "metric_short": config.short,
        "metric": config.metric_id,
        "dimension": config.dimension,
        "sample_id": sample.get("sample_id"),
        "id": sample.get("id"),
        "prompt_family": sample.get("prompt_family"),
        "language": sample.get("language"),
        "generation_mode": sample.get("generation_mode"),
        "video_model": video_model,
        "video_path": str(video_path),
    }
    if not video_path.exists():
        result["status"] = "missing_video"
        return result

    base_url = base_urls[index % len(base_urls)]
    try:
        media = prepare_sample_media(sample, video_path, tmp_audio_dir=args.tmp_audio_dir, image_root=args.image_root)
        content = build_content(config=config, sample=sample, media=media, num_frames=args.num_frames)
        response, elapsed, request_bytes, response_bytes = post_openai_chat(
            base_url=base_url,
            model=args.model,
            content=content,
            system_prompt=config.system_prompt,
            timeout_sec=args.timeout_sec,
            max_tokens=args.max_tokens,
            chat_template_kwargs=args.chat_template_kwargs,
        )
        raw_text = extract_message_text(response)
        parsed = parse_jsonish(raw_text, config.required_keys)
        score = config.scorer(parsed)
        result.update(
            {
                "endpoint": base_url,
                "raw_text": raw_text,
                "parsed_payload": parsed,
                "timing": {
                    "elapsed_seconds": elapsed,
                    "request_bytes": request_bytes,
                    "response_bytes": response_bytes,
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                **score,
            }
        )
        if score.get("score") is None:
            result["status"] = "unparsed"
    except Exception as exc:  # noqa: BLE001
        result.update({"status": "error", "error_type": type(exc).__name__, "error": str(exc)})
    return result


def stringify(value: Any) -> Any:
    if isinstance(value, list):
        return ";".join(json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else str(item) for item in value)
    return value


def compact_sample_row(row: dict[str, Any]) -> dict[str, Any]:
    timing = row.get("timing") if isinstance(row.get("timing"), dict) else {}
    compact = {
        "metric": row.get("metric"),
        "metric_short": row.get("metric_short"),
        "video_model": row.get("video_model"),
        "sample_id": row.get("sample_id"),
        "id": row.get("id"),
        "prompt_family": row.get("prompt_family"),
        "language": row.get("language"),
        "generation_mode": row.get("generation_mode"),
        "percentage": row.get("percentage"),
        "score": row.get("score"),
        "max_score": row.get("max_score"),
        "status": row.get("status"),
        "elapsed_seconds": timing.get("elapsed_seconds"),
        "endpoint": row.get("endpoint"),
        "video_path": row.get("video_path"),
        "error": row.get("error"),
    }
    for key, value in row.items():
        if key.endswith("_score") or key.endswith("_status"):
            compact[key] = value
    for key in (
        "reason",
        "subject_issues",
        "scene_anchor_issues",
        "missing_or_wrong_checkpoints",
        "activation_issues",
        "temporal_issues",
        "physical_issues",
        "contact_spatial_issues",
        "visible_events",
        "audio_events",
        "estimated_offsets",
        "onset_issues",
        "rhythm_issues",
        "source_issues",
        "order_reaction_issues",
        "visible_mouth_events",
        "audible_speech_events",
        "global_alignment_issues",
        "local_alignment_issues",
        "pause_silence_issues",
        "speaker_binding_issues",
        "dialogue_trace",
        "active_speaker_issues",
        "voice_binding_issues",
        "turn_order_issues",
        "silent_listener_issues",
        "offscreen_policy_issues",
        "observed_subject",
        "observed_scene",
        "generic_talking_head",
        "missing_subject",
        "missing_outfit_prop",
        "missing_scene",
        "missing_pose_framing",
        "coherence_issues",
        "generic_issues",
        "observed_reference_match",
        "observed_motion_trace",
        "actual_motion_type",
        "camera_motion_only",
        "fake_transition_detected",
        "requested_motion_issues",
        "quality_issues",
        "anchor_issues",
        "heard_events",
        "identity_issues",
        "stability_issues",
        "realism_issues",
        "leakage_issues",
    ):
        if key in row:
            compact[key] = stringify(row.get(key))
    return compact


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(key) or "unknown") for key in keys)].append(row)
    output: list[dict[str, Any]] = []
    for values, group in sorted(grouped.items()):
        percentages = [float(row["percentage"]) for row in group if row.get("percentage") not in (None, "")]
        statuses = Counter(str(row.get("status") or "unknown") for row in group)
        score_counts = Counter(str(row.get("score")) for row in group if row.get("score") not in (None, ""))
        item = {key: value for key, value in zip(keys, values)}
        item.update(
            {
                "calls": len(group),
                "parsed_calls": len(percentages),
                "mean_percentage": round(mean(percentages), 4) if percentages else None,
                "min_percentage": min(percentages) if percentages else None,
                "max_percentage": max(percentages) if percentages else None,
                "status_distribution": ";".join(f"{key}:{value}" for key, value in sorted(statuses.items())),
                "score_distribution": ";".join(f"{key}:{value}" for key, value in sorted(score_counts.items())),
            }
        )
        output.append(item)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Qwen specialized HAVABench metric judges.")
    parser.add_argument("--metrics", default="V1,V3,AV3", help="Comma-separated short metric names.")
    parser.add_argument(
        "--prompt-root",
        type=Path,
        help=(
            "Optional prompt root with <dimension>/<metric>.json files. "
            "When unset, each metric keeps its existing default prompt package."
        ),
    )
    parser.add_argument("--video-root", type=Path, default=Path("data/videos"))
    parser.add_argument("--image-root", type=Path, default=Path("data/image"))
    parser.add_argument("--tmp-audio-dir", type=Path, default=Path("outputs/_tmp_qwen_specialized_probe_audio"))
    parser.add_argument("--video-models", default="magi,ovi,ltx23,nava")
    parser.add_argument("--ids", help="Comma-separated sample ids/ranges.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--base-urls", default=DEFAULT_BASE_URLS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--num-frames", type=int, default=64)
    parser.add_argument("--timeout-sec", type=int, default=900)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--chat-template-kwargs",
        default=os.getenv("QWEN_CHAT_TEMPLATE_KWARGS", os.getenv("MLLM_CHAT_TEMPLATE_KWARGS")),
        help=(
            "Optional JSON object passed as chat_template_kwargs to vLLM. "
            "For Qwen3 thinking models, use '{\"enable_thinking\": false}'. "
            "Default: $QWEN_CHAT_TEMPLATE_KWARGS or $MLLM_CHAT_TEMPLATE_KWARGS."
        ),
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Shortcut for --chat-template-kwargs '{\"enable_thinking\": false}'.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    args.chat_template_kwargs = parse_chat_template_kwargs(args.chat_template_kwargs)
    if args.disable_thinking:
        args.chat_template_kwargs = dict(args.chat_template_kwargs or {})
        args.chat_template_kwargs["enable_thinking"] = False

    selected = [name.upper() for name in split_csv(args.metrics)]
    unknown = [name for name in selected if name not in METRICS]
    if unknown:
        raise SystemExit(f"Unknown metric short names: {unknown}")
    base_urls = split_csv(args.base_urls)
    if not base_urls:
        raise ValueError("At least one --base-urls endpoint is required.")

    ids = parse_ids(args.ids)
    video_models = split_csv(args.video_models)
    prompt_paths = {
        name: (
            args.prompt_root
            / METRICS[name].dimension
            / f"{METRICS[name].metric_id}.json"
            if args.prompt_root is not None
            else METRICS[name].prompt_json
        )
        for name in selected
    }
    packages = {name: load_prompt_package(prompt_paths[name]) for name in selected}
    lookups = {name: build_lookup(package) for name, package in packages.items()}
    rows: list[dict[str, str]] = []
    for name in selected:
        rows.extend(rows_from_package(METRICS[name], packages[name], video_models=video_models, ids=ids))
    if args.limit is not None:
        rows = rows[: args.limit]

    run_dir = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    per_sample_dir = run_dir / "per_sample"
    per_sample_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(rows)))) as executor:
        futures = {
            executor.submit(
                run_row,
                index=index,
                row=row,
                packages=packages,
                lookups=lookups,
                args=args,
                base_urls=base_urls,
            ): (index, row)
            for index, row in enumerate(rows)
        }
        for future in as_completed(futures):
            index, source = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                result = {
                    "status": "error",
                    "metric_short": source.get("metric_short"),
                    "metric": source.get("metric"),
                    "sample_id": source.get("sample_id"),
                    "id": source.get("id"),
                    "video_model": source.get("video_model"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            results.append(result)
            sample_id = result.get("id") or result.get("sample_id") or f"row{index}"
            try:
                sample_part = f"{int(sample_id):03d}"
            except Exception:
                sample_part = str(sample_id)
            out_name = f"{result.get('metric_short', 'unknown')}_{result.get('video_model', 'unknown')}_{sample_part}.json"
            (per_sample_dir / out_name).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[{len(results)}/{len(rows)}] {result.get('status')} wrote {out_name}", flush=True)

    sample_rows = sorted(
        [compact_sample_row(row) for row in results],
        key=lambda row: (str(row.get("metric_short")), str(row.get("video_model")), int(row.get("id") or 0)),
    )
    write_csv(run_dir / "samples.csv", sample_rows)
    for keys in (
        ["metric_short"],
        ["metric_short", "video_model"],
        ["metric_short", "prompt_family"],
        ["metric_short", "video_model", "prompt_family"],
    ):
        write_csv(run_dir / ("aggregate_" + "_".join(keys) + ".csv"), aggregate(sample_rows, keys))

    summary = {
        "run_dir": str(run_dir),
        "metrics": selected,
        "prompt_root": str(args.prompt_root) if args.prompt_root is not None else None,
        "prompt_paths": {name: str(path) for name, path in prompt_paths.items()},
        "video_models": video_models,
        "model": args.model,
        "num_frames": args.num_frames,
        "max_tokens": args.max_tokens,
        "chat_template_kwargs": args.chat_template_kwargs,
        "rows": len(results),
        "ok_rows": sum(1 for row in results if row.get("status") == "ok"),
        "unparsed_rows": sum(1 for row in results if row.get("status") == "unparsed"),
        "error_rows": sum(1 for row in results if row.get("status") == "error"),
        "missing_video_rows": sum(1 for row in results if row.get("status") == "missing_video"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
