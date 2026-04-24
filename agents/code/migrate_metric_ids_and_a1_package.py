from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROMPT_METRIC_RENAMES = {
    "A_Speech_Naturalness_Artifact": "A1_SpeechNaturalness",
    "A_Timbre_Correctness": "A2_TimbreCorrectness",
    "A_Special_Audio": "A3_SpecialAudio",
    "V_Identity_Consistency": "V1_IdentityConsistency",
    "V_Structure_Stability": "V2_StructureStability",
    "V_Camera_Transition": "V3_CameraTransition",
    "V_Motion_Continuity": "V4_MotionContinuity",
    "AV_Lip_Sync": "AV1_LipSync",
    "AV_Speaker_Order": "AV2_SpeakerOrder",
    "AV_Action_Sync": "AV3_ActionSync",
    "AT_Text_Recall": "AT1_TextRecall",
    "AT_Language_Intelligibility": "AT2_LanguageIntelligibility",
    "AT_Content_Richness": "AT3_ContentRichness",
    "VT_Identity_Presentation": "VT1_IdentityPresentation",
    "VT_Semantic_Consistency": "VT2_SemanticConsistency",
    "VT_Video_Format": "VT3_VideoFormat",
    "AVT_Subtitle_Consistency": "AVT1_SubtitleConsistency",
    "AVT_Complex_Scene": "AVT2_ComplexScene",
    "AVT_Multi_Speaker_Script": "AVT3_MultiSpeakerScript",
    "AVT_High_Constraint": "AVT4_HighConstraint",
    "AVT_Prompt_Length_Gap": "AVT5_PromptLengthGap",
}

REGISTRY_METRIC_RENAMES = {
    "A_Speech_Naturalness": "A1_SpeechNaturalness",
    "A_Timbre_Correctness": "A2_TimbreCorrectness",
    "A_Special_Audio": "A3_SpecialAudio",
    "V_Identity_Consistency": "V1_IdentityConsistency",
    "V_Structure_Stability": "V2_StructureStability",
    "V_Camera_Transition": "V3_CameraTransition",
    "V_Motion_Continuity": "V4_MotionContinuity",
    "AV_Lip_Sync": "AV1_LipSync",
    "AV_Speaker_Order": "AV2_SpeakerOrder",
    "AV_Action_Sync": "AV3_ActionSync",
    "AT_Text_Recall": "AT1_TextRecall",
    "AT_Language_Intelligibility": "AT2_LanguageIntelligibility",
    "AT_Content_Richness": "AT3_ContentRichness",
    "VT_Identity_Presentation": "VT1_IdentityPresentation",
    "VT_Semantic_Consistency": "VT2_SemanticConsistency",
    "AVT_Subtitle_Consistency": "AVT1_SubtitleConsistency",
    "AVT_Complex_Scene": "AVT2_ComplexScene",
}

LEGACY_METRIC_IDS = {
    "A1_SpeechNaturalness": ["A_Speech_Naturalness", "A_Speech_Naturalness_Artifact"],
}

STRING_RENAMES = {
    **PROMPT_METRIC_RENAMES,
    **REGISTRY_METRIC_RENAMES,
}

ZH_RE = re.compile(r"[\u4e00-\u9fff]")
QUESTION_KEY_RE = re.compile(r"^Q(\d+)$")
METRIC_CODE_RE = re.compile(r"^([A-Z]+[0-9]+)_")

ROOT = Path(__file__).resolve().parents[2]
PROMPT_ROOT = ROOT / "data" / "prompts"
PROMPT_TAG_PATH = ROOT / "data" / "prompt_tag.json"
METRIC_REGISTRY_PATH = ROOT / "data" / "metric_registry.json"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ordered_replace(text: str) -> str:
    updated = text
    for old, new in sorted(STRING_RENAMES.items(), key=lambda item: len(item[0]), reverse=True):
        updated = updated.replace(old, new)
    return updated


def recursive_replace(value: Any) -> Any:
    if isinstance(value, str):
        return ordered_replace(value)
    if isinstance(value, list):
        return [recursive_replace(item) for item in value]
    if isinstance(value, dict):
        return {key: recursive_replace(item) for key, item in value.items()}
    return value


def extract_prompt_items(data: Any, path: Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if isinstance(data, list):
        items = data
        meta = None
    elif isinstance(data, dict):
        items = data.get("samples")
        if not isinstance(items, list):
            raise ValueError(f"{path} must contain a JSON list or an object with a `samples` list.")
        meta = data
    else:
        raise ValueError(f"{path} must contain a JSON list or an object root.")

    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Item {index} in {path} must be a JSON object.")
        normalized.append(item)
    return normalized, meta


def metric_code(metric_id: str) -> str:
    match = METRIC_CODE_RE.match(metric_id)
    if match is None:
        raise ValueError(f"Cannot infer metric code from metric id: {metric_id}")
    return match.group(1)


def update_video_names(items: list[dict[str, Any]], metric_id: str) -> None:
    code = metric_code(metric_id)
    for index, item in enumerate(items, start=1):
        item["id"] = index
        item["video_name"] = f"{code}_{index:03d}.mp4"
        item["video_path"] = f"{metric_id}/{code}_{index:03d}.mp4"
        item["image_path"] = f"{metric_id}/{code}_{index:03d}.png" if item.get("image_prompt") else None


def scene_id_to_zh(scene_id: str) -> str:
    mapping = {
        "living_room": "客厅",
        "classroom": "教室",
        "office": "办公室",
        "street": "街道",
        "home": "家中",
        "meeting_room": "会议室",
        "studio": "演播室",
        "podcast_room": "播客房间",
        "school_corridor": "学校走廊",
        "bedroom": "卧室",
    }
    return mapping.get(scene_id, "室内场景")


def scene_id_to_en(scene_id: str) -> str:
    mapping = {
        "living_room": "a living room",
        "classroom": "a classroom",
        "office": "an office",
        "street": "a street interview setting",
        "home": "a home interior",
        "meeting_room": "a meeting room",
        "studio": "a studio set",
        "podcast_room": "a podcast room",
        "school_corridor": "a school corridor",
        "bedroom": "a bedroom",
    }
    return mapping.get(scene_id, "an indoor setting")


def role_id_to_zh(role_id: str) -> str:
    mapping = {
        "teacher": "老师",
        "student": "学生",
        "adult_female": "成年女性",
        "adult_male": "成年男性",
        "anchor": "主播",
        "host": "主持人",
        "interviewee": "受访者",
    }
    return mapping.get(role_id, "人物")


def role_id_to_en(role_id: str) -> str:
    mapping = {
        "teacher": "teacher",
        "student": "student",
        "adult_female": "adult woman",
        "adult_male": "adult man",
        "anchor": "anchor",
        "host": "host",
        "interviewee": "interview guest",
    }
    return mapping.get(role_id, "person")


def shot_id_to_zh(shot_id: str) -> str:
    mapping = {
        "close_up": "近景",
        "medium_close_up": "中近景",
        "medium_shot": "中景",
    }
    return mapping.get(shot_id, "中近景")


def shot_id_to_en(shot_id: str) -> str:
    mapping = {
        "close_up": "close-up",
        "medium_close_up": "medium close-up",
        "medium_shot": "medium shot",
    }
    return mapping.get(shot_id, "medium close-up")


def view_id_to_zh(view_id: str) -> str:
    mapping = {
        "frontal": "正面",
        "side_view": "侧面",
    }
    return mapping.get(view_id, "正面")


def view_id_to_en(view_id: str) -> str:
    mapping = {
        "frontal": "front-facing",
        "side_view": "side-view",
    }
    return mapping.get(view_id, "front-facing")


def detect_language(prompt: str) -> str:
    return "zh" if ZH_RE.search(prompt) else "en"


def infer_task_format(prompt: str, language: str) -> str:
    text = prompt.lower()
    if "天气预报" in prompt or "weather" in text:
        return "weather_report"
    if "新闻" in prompt or "anchor" in text or "announcement" in text or "statement" in text:
        return "broadcast"
    if "采访" in prompt or "interview" in text:
        return "street_interview" if ("街头" in prompt or "street" in text) else "interview"
    if "课堂" in prompt or "老师" in prompt or "explain" in text or "teacher" in text:
        return "teaching"
    if "vlog" in text:
        return "vlog"
    return "talking"


def infer_scene(prompt: str) -> str:
    text = prompt.lower()
    if "客厅" in prompt or "living room" in text:
        return "living_room"
    if "教室" in prompt or "classroom" in text:
        return "classroom"
    if "办公室" in prompt or "office" in text:
        return "office"
    if "会议室" in prompt or "meeting room" in text:
        return "meeting_room"
    if "宿舍" in prompt or "bedroom" in text:
        return "bedroom"
    if "演播" in prompt or "studio" in text or "news desk" in text:
        return "studio"
    if "街头" in prompt or "street" in text:
        return "street"
    if "走廊" in prompt or "corridor" in text:
        return "school_corridor"
    if "家" in prompt or "home" in text:
        return "home"
    return "living_room"


def infer_role(prompt: str) -> str:
    text = prompt.lower()
    if "老师" in prompt or "teacher" in text:
        return "teacher"
    if "主播" in prompt or "主持" in prompt or "anchor" in text:
        return "anchor"
    if "采访" in prompt or "interview" in text:
        return "interviewee"
    if "学生" in prompt or "大学生" in prompt or "student" in text:
        return "student"
    if "女性" in prompt or "女生" in prompt or "mother" in text or "woman" in text:
        return "adult_female"
    return "adult_male"


def infer_speech_rate(prompt: str) -> str:
    text = prompt.lower()
    if "稍快" in prompt or "快速" in prompt or "fast" in text or "quickly" in text:
        return "fast_speech"
    if "慢" in prompt or "slow" in text:
        return "slow_speech"
    return "normal_speech"


def infer_emotion(prompt: str) -> str:
    text = prompt.lower()
    if "安慰" in prompt or "comfort" in text or "温柔" in prompt:
        return "calm"
    if "严肃" in prompt or "serious" in text:
        return "serious"
    if "轻松" in prompt or "happy" in text or "愉快" in prompt:
        return "happy"
    if "紧张" in prompt or "nervous" in text:
        return "nervous"
    if "真诚" in prompt or "sincere" in text:
        return "calm"
    return "calm"


def infer_shot_scale(prompt: str) -> str:
    text = prompt.lower()
    if "近景" in prompt or "close-up" in text:
        return "close_up"
    if "办公室" in prompt or "教室" in prompt or "classroom" in text or "office" in text:
        return "medium_shot"
    return "medium_close_up"


def infer_view_angle(prompt: str) -> str:
    text = prompt.lower()
    if "侧" in prompt or "side" in text:
        return "side_view"
    return "frontal"


def infer_camera_motion(prompt: str) -> str:
    text = prompt.lower()
    if "边走边说" in prompt or "walking" in text:
        return "tracking"
    return "static_camera"


def infer_visible_action(prompt: str, task_format: str) -> str:
    text = prompt.lower()
    if "边走边说" in prompt or "walking" in text:
        return "walking"
    if "讲解" in prompt or task_format == "teaching" or "explain" in text:
        return "explaining"
    if task_format in {"broadcast", "weather_report"}:
        return "announcing"
    if "照着提纲" in prompt or "script" in text:
        return "reading_script"
    return "speaking_to_camera"


def infer_human_interaction(prompt: str) -> str:
    text = prompt.lower()
    if "回答" in prompt or "answer" in text or "采访" in prompt or "interview" in text:
        return "question_answer"
    return "single_monologue"


def infer_variant(task_format: str, prompt: str) -> str:
    text = prompt.lower()
    if "自我介绍" in prompt or "introduces herself" in text or "introduces himself" in text:
        return "self_intro"
    if task_format == "teaching":
        return "teaching_explainer"
    if task_format in {"broadcast", "weather_report"}:
        return "broadcast_monologue"
    if task_format in {"street_interview", "interview"}:
        return "street_interview_answer"
    if "movie" in text or "电影" in prompt:
        return "casual_review"
    if "project" in text or "项目" in prompt:
        return "work_update"
    return "single_visible_speaker_talking"


def build_image_prompt(language: str, tags: dict[str, Any]) -> str:
    scene_id = tags["scene"]
    role_id = tags["role"]
    shot_id = tags["visual_setup"]["shot_scale"]
    view_id = tags["visual_setup"]["view_angle"]
    action_id = tags["interaction_action"]["visible_actions"]
    if language == "zh":
        action_map = {
            "speaking_to_camera": "自然面对镜头说话",
            "explaining": "自然讲解",
            "announcing": "自然口播",
            "reading_script": "照稿自然陈述",
            "walking": "边走边自然说话",
        }
        action = action_map.get(action_id, "自然说话")
        return (
            f"写实风格，{scene_id_to_zh(scene_id)}中，{shot_id_to_zh(shot_id)}{view_id_to_zh(view_id)}镜头，"
            f"一位{role_id_to_zh(role_id)}{action}，上半身清晰可见，口部无遮挡，光线稳定。"
        )

    action_map = {
        "speaking_to_camera": "speaking naturally to camera",
        "explaining": "giving a natural explanation to camera",
        "announcing": "delivering a natural spoken announcement",
        "reading_script": "reading from notes in a natural way",
        "walking": "walking and talking naturally",
    }
    action = action_map.get(action_id, "speaking naturally")
    return (
        f"Realistic {shot_id_to_en(shot_id)} {view_id_to_en(view_id)} shot of a "
        f"{role_id_to_en(role_id)} in {scene_id_to_en(scene_id)}, {action}, "
        "upper body clearly visible, mouth unobstructed, stable lighting."
    )


def extract_question_bundle(item: dict[str, Any]) -> list[dict[str, str]]:
    questions: list[tuple[int, str, str]] = []
    for key, value in item.items():
        if not isinstance(value, str):
            continue
        match = QUESTION_KEY_RE.match(key)
        if match is None:
            continue
        questions.append((int(match.group(1)), key, value))
    questions.sort(key=lambda row: row[0])
    focus = {
        "Q1": "naturalness",
        "Q2": "continuity",
        "Q3": "artifact_absence",
        "Q4": "human_likeness",
        "Q5": "stability",
    }
    return [{"id": key, "focus": focus.get(key, "general"), "text": text} for _, key, text in questions]


def assign_generation_modes(entries: list[dict[str, Any]]) -> dict[int, str]:
    per_language: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(entries, start=1):
        per_language[detect_language(str(item.get("prompt") or ""))].append(index)

    assignment: dict[int, str] = {}
    for indices in per_language.values():
        split = len(indices) // 2
        for local_index, sample_index in enumerate(indices, start=1):
            assignment[sample_index] = "t2v" if local_index <= split else "ti2v"
    return assignment


def build_a1_prompt_package(items: list[dict[str, Any]]) -> dict[str, Any]:
    generation_modes = assign_generation_modes(items)
    samples: list[dict[str, Any]] = []
    summary = Counter()

    for index, item in enumerate(items, start=1):
        prompt = str(item.get("prompt") or "").strip()
        language = detect_language(prompt)
        task_format = infer_task_format(prompt, language)
        scene = infer_scene(prompt)
        role = infer_role(prompt)
        speech_rate = infer_speech_rate(prompt)
        emotion = infer_emotion(prompt)
        shot_scale = infer_shot_scale(prompt)
        view_angle = infer_view_angle(prompt)
        camera_motion = infer_camera_motion(prompt)
        visible_action = infer_visible_action(prompt, task_format)
        human_interaction = infer_human_interaction(prompt)
        generation_mode = generation_modes[index]

        tags = {
            "task_format": task_format,
            "scene": scene,
            "role": role,
            "language_profile": {
                "language": language,
                "speech_rate": speech_rate,
                "speaking_style": "normal_speech_style",
            },
            "audio_profile": {
                "acoustic_condition": "clean_audio",
                "emotion_tone": emotion,
            },
            "visual_setup": {
                "shot_scale": shot_scale,
                "view_angle": view_angle,
                "camera_motion": camera_motion,
            },
            "interaction_action": {
                "human_interaction": human_interaction,
                "visible_actions": visible_action,
            },
            "occlusion_level": "no_occlusion",
            "speaker_pattern": "single_speaker",
        }

        question_bundle = extract_question_bundle(item)
        sample = {
            "id": index,
            "sample_id": f"A1-{index:03d}",
            "video_name": f"A1_{index:03d}.mp4",
            "video_path": f"A1_SpeechNaturalness/A1_{index:03d}.mp4",
            "shared_media_id": f"shared_single_visible_speaker_talking_{index:03d}",
            "prompt_family": "single_visible_speaker_talking",
            "prompt_variant": infer_variant(task_format, prompt),
            "language": language,
            "generation_mode": generation_mode,
            "prompt": prompt,
            "image_prompt": build_image_prompt(language, tags) if generation_mode == "ti2v" else None,
            "image_path": f"A1_SpeechNaturalness/A1_{index:03d}.png" if generation_mode == "ti2v" else None,
            "tags": tags,
            "active_tag_values": [
                f"task_format={task_format}",
                f"scene={scene}",
                f"role={role}",
                f"language_profile.language={language}",
                f"language_profile.speech_rate={speech_rate}",
                "language_profile.speaking_style=normal_speech_style",
                f"audio_profile.emotion_tone={emotion}",
            ],
            "controlled_tag_values": [
                "audio_profile.acoustic_condition=clean_audio",
                f"visual_setup.shot_scale={shot_scale}",
                f"visual_setup.view_angle={view_angle}",
                "occlusion_level=no_occlusion",
                "speaker_pattern=single_speaker",
            ],
            "reusable_by_metrics": ["V1_IdentityConsistency", "AV1_LipSync"],
            "reuse_note": "This sample is part of the shared single visible speaker talking pool and can be reused by later V1/AV1 packages with different judge questions.",
            "mllm_questions": question_bundle,
        }
        for question in question_bundle:
            sample[question["id"]] = question["text"]
        samples.append(sample)

        summary["total"] += 1
        summary[language] += 1
        summary[generation_mode] += 1

    return {
        "schema_name": "HAVABench_MetricPromptPackage",
        "version": "v2_numbered_metric_ids",
        "metric_id": "A1_SpeechNaturalness",
        "metric_zh": "语音自然度",
        "metric_en": "Speech Naturalness",
        "dimension": "A",
        "metric_config": {
            "metric_id": "A1_SpeechNaturalness",
            "metric_zh": "语音自然度",
            "metric_en": "Speech Naturalness",
            "description": "评估人声是否自然、连贯、接近真实人类发声，并检查是否存在爆音、断裂、电流声、金属感、压缩失真等可感知伪影。",
            "evaluation_modality": "audio_only",
            "prompt_pool_type": "shared_pool_preferred",
            "prompt_family": "single_visible_speaker_talking",
            "used_tag_types": [
                "task_format",
                "role",
                "scene",
                "language_profile",
                "audio_profile",
            ],
            "active_tag_paths": [
                "task_format",
                "scene",
                "role",
                "language_profile.language",
                "language_profile.speech_rate",
                "language_profile.speaking_style",
                "audio_profile.emotion_tone",
            ],
            "controlled_tag_paths": [
                "audio_profile.acoustic_condition",
                "visual_setup.shot_scale",
                "visual_setup.view_angle",
                "occlusion_level",
                "speaker_pattern",
            ],
            "forbidden_tag_values": [
                "audio_profile.acoustic_condition=echo",
                "audio_profile.acoustic_condition=wind_noise",
                "audio_profile.acoustic_condition=behind_door",
                "audio_profile.acoustic_condition=multi_speaker_overlap",
            ],
            "shared_reuse_targets": ["V1_IdentityConsistency", "AV1_LipSync"],
            "expert_models": ["DNSMOS", "NISQAv2"],
            "question_focus": [
                "naturalness",
                "continuity",
                "artifact_absence",
                "human_likeness",
                "stability",
            ],
        },
        "generation_policy": {
            "language_split_target": "zh/en = 50/50",
            "generation_mode_split_target": "t2v/ti2v = 50/50",
            "shared_pool_strategy": "A1 serves as the source prompt/video pool for later V1 and AV1 reuse.",
            "actual_counts": {
                "total": summary["total"],
                "zh": summary["zh"],
                "en": summary["en"],
                "t2v": summary["t2v"],
                "ti2v": summary["ti2v"],
            },
        },
        "sample_contract": {
            "description": "Each prompt sample must keep prompt text, tags, generation metadata, reuse metadata, and metric-specific MLLM questions together in one record.",
            "required_fields": [
                "id",
                "sample_id",
                "video_name",
                "video_path",
                "shared_media_id",
                "prompt_family",
                "prompt_variant",
                "language",
                "generation_mode",
                "prompt",
                "image_prompt",
                "image_path",
                "tags",
                "active_tag_values",
                "controlled_tag_values",
                "reusable_by_metrics",
                "reuse_note",
                "mllm_questions",
                "Q1",
                "Q2",
                "Q3",
                "Q4",
                "Q5",
            ],
        },
        "media_path_policy": {
            "video_path_field": "video_path",
            "image_path_field": "image_path",
            "path_type": "relative_to_model_media_dir",
            "video_path_pattern": "<metric_id>/<metric_code>_<sample_index:03d>.mp4",
            "image_path_pattern": "<metric_id>/<metric_code>_<sample_index:03d>.png",
            "video_example": "A1_SpeechNaturalness/A1_001.mp4",
            "image_example": "A1_SpeechNaturalness/A1_001.png",
        },
        "samples": samples,
    }


def rename_prompt_json_files() -> None:
    for old_metric, new_metric in PROMPT_METRIC_RENAMES.items():
        old_path = next(PROMPT_ROOT.glob(f"*/{old_metric}.json"), None)
        if old_path is None:
            continue

        data = read_json(old_path)
        items, meta = extract_prompt_items(data, old_path)

        if new_metric == "A1_SpeechNaturalness":
            new_data = build_a1_prompt_package(items)
        else:
            update_video_names(items, new_metric)
            if meta is None:
                new_data = items
            else:
                meta = dict(meta)
                meta["samples"] = items
                if isinstance(meta.get("metric_id"), str):
                    meta["metric_id"] = new_metric
                new_data = meta

        new_path = old_path.with_name(f"{new_metric}.json")
        write_json(new_path, new_data)
        if new_path != old_path:
            old_path.unlink()
        print(f"updated {old_path.relative_to(ROOT)} -> {new_path.relative_to(ROOT)}")


def update_metric_registry() -> None:
    if not METRIC_REGISTRY_PATH.exists():
        return

    raw_data = read_json(METRIC_REGISTRY_PATH)
    raw_metrics = raw_data.get("metrics")
    if not isinstance(raw_metrics, dict):
        raise ValueError(f"{METRIC_REGISTRY_PATH} does not contain a `metrics` object.")

    data = recursive_replace(raw_data)
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"{METRIC_REGISTRY_PATH} does not contain a `metrics` object.")

    new_metrics: dict[str, Any] = {}
    for old_key, info in metrics.items():
        if not isinstance(info, dict):
            new_metrics[REGISTRY_METRIC_RENAMES.get(old_key, old_key)] = info
            continue

        new_key = REGISTRY_METRIC_RENAMES.get(old_key, old_key)
        migrated = dict(info)
        raw_info = raw_metrics.get(old_key, {}) if isinstance(raw_metrics.get(old_key), dict) else {}
        legacy_metric_ids = list(LEGACY_METRIC_IDS.get(new_key, [old_key]))
        for alias in raw_info.get("aliases", []):
            if isinstance(alias, str) and alias not in legacy_metric_ids:
                legacy_metric_ids.append(alias)
        migrated.pop("aliases", None)
        migrated.pop("legacy_refs", None)
        migrated["metric_id"] = new_key
        migrated["legacy_metric_ids"] = legacy_metric_ids
        new_metrics[new_key] = migrated

    data["version"] = "v2_numbered_metric_ids"
    registry_note = data.setdefault("registry_note", {})
    registry_note["metric_id_style"] = "Use numbered ids like A1_SpeechNaturalness, V1_IdentityConsistency, AV1_LipSync."
    data["metrics"] = new_metrics
    write_json(METRIC_REGISTRY_PATH, data)
    print(f"updated {METRIC_REGISTRY_PATH.relative_to(ROOT)}")


def update_prompt_tag() -> None:
    if not PROMPT_TAG_PATH.exists():
        return

    data = recursive_replace(read_json(PROMPT_TAG_PATH))
    data["version"] = "v5_numbered_metric_ids"
    write_json(PROMPT_TAG_PATH, data)
    print(f"updated {PROMPT_TAG_PATH.relative_to(ROOT)}")


def main() -> None:
    rename_prompt_json_files()
    update_metric_registry()
    update_prompt_tag()


if __name__ == "__main__":
    main()
