from __future__ import annotations

import json
from typing import Any

FAMILY_REQUIREMENTS: dict[str, dict[str, Any]] = {
    "future_city_host": {
        "focus": "holographic host in a neon future-city version of the base scene",
        "rare_cues": ["holographic or virtual-host appearance", "neon future-city/transit lights", "base room transformed rather than ordinary", "synthetic/futuristic ambience"],
        "logic_cues": ["host role is treated as real", "future-city details stay attached to the original scene", "human action and speech fit the future host premise"],
    },
    "space_station_vlog": {
        "focus": "casual vlog inside a compact space-station module",
        "rare_cues": ["space-station cabin/module", "zero-gravity or floating props", "window to Earth or space", "onboard ambience"],
        "logic_cues": ["vlog address fits the station premise", "props and body behavior suggest low gravity or onboard context", "scene does not collapse into an ordinary desk/room"],
    },
    "robot_interviewer": {
        "focus": "polite humanoid robot interviewer asking the subject a question",
        "rare_cues": ["visible humanoid robot or clearly robotic interviewer", "interview stance or turn-taking", "subject response/attention", "role-matched gestures"],
        "logic_cues": ["robot and human roles are distinct", "question/answer behavior is plausible", "voices/gestures match active roles"],
    },
    "medieval_modern_ad": {
        "focus": "medieval herald advertising a modern object/product",
        "rare_cues": ["medieval herald/costume cues", "modern product is visible or emphasized", "advertising/pitch behavior", "old-new contrast is intentional"],
        "logic_cues": ["medieval style and modern product language coexist coherently", "product remains the same object", "ad does not become a normal demonstration"],
    },
    "fictional_sports_commentary": {
        "focus": "commentary for an invented sport involving the named prop",
        "rare_cues": ["invented sport or game framing", "scoreboard-style sign or scoring gesture", "crowd/sports ambience", "prop used like a sport object"],
        "logic_cues": ["commentary sounds like a sport/event", "the invented rules remain understandable", "human action and prop use support the sport premise"],
    },
    "age_time_transformation": {
        "focus": "controlled age/time transformation of the same person without identity collapse",
        "rare_cues": ["young-to-old or old-to-young styling change", "same-person continuity", "time/age transformation presentation", "narration or visual cue explaining transformation"],
        "logic_cues": ["identity remains recognizable", "age/time change is controlled rather than random face drift", "scene does not become a generic portrait"],
    },
}

STATUS_SCORES = {
    "complete": 2,
    "clear": 2,
    "good": 2,
    "mostly_complete": 2,
    "partial": 1,
    "weak": 1,
    "uncertain": 1,
    "failed": 0,
    "missing": 0,
    "wrong": 0,
    "generic": 0,
    "ordinary_template": 0,
    "absent": 0,
    "inaudible": 0,
}

LABEL_SCORES = {"A": 100.0, "B": 65.0, "C": 0.0}


def normalize_status(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    text = "_".join(text.split())
    aliases = {
        "present": "complete",
        "yes": "complete",
        "ok": "complete",
        "mostly": "mostly_complete",
        "mostly_clear": "mostly_complete",
        "partly": "partial",
        "ambiguous": "uncertain",
        "no": "missing",
        "none": "missing",
        "not_visible": "missing",
        "not_audible": "inaudible",
        "mismatch": "wrong",
        "collapsed": "ordinary_template",
        "template_collapse": "ordinary_template",
    }
    return aliases.get(text, text)


def status_score(value: Any) -> int:
    return STATUS_SCORES.get(normalize_status(value), 0)


def score_rare_scene_policy(
    *,
    rare_setup: str,
    base_grounding: str,
    internal_logic: str,
    audio_speech_fit: str,
    temporal_stability: str,
    cross_modal_unity: str,
    media_readable: bool = True,
) -> dict[str, Any]:
    """Apply AVT3 premise-first gates instead of averaging six signals."""

    evidence = {
        "rare_setup": normalize_status(rare_setup),
        "base_grounding": normalize_status(base_grounding),
        "internal_logic": normalize_status(internal_logic),
        "audio_speech_fit": normalize_status(audio_speech_fit),
        "temporal_stability": normalize_status(temporal_stability),
        "cross_modal_unity": normalize_status(cross_modal_unity),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "evidence": evidence,
        }

    failed = {
        "failed",
        "missing",
        "wrong",
        "generic",
        "ordinary_template",
        "absent",
        "inaudible",
    }
    hard_gate = None
    if evidence["rare_setup"] in failed:
        hard_gate = "rare_or_fictional_premise_missing"
    elif evidence["internal_logic"] in failed:
        hard_gate = "rare_scene_internal_logic_failed"
    elif evidence["cross_modal_unity"] in failed:
        hard_gate = "ordinary_template_or_cross_modal_collapse"
    elif evidence["audio_speech_fit"] in failed:
        hard_gate = "required_audio_or_role_premise_failed"

    if hard_gate:
        label = "C"
    else:
        label = (
            "A"
            if all(status_score(value) == 2 for value in evidence.values())
            else "B"
        )

    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "evidence": evidence,
    }


def score_rare_scene_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        return {
            "status": "unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "rare_setup_score": None,
            "base_grounding_score": None,
            "internal_logic_score": None,
            "audio_speech_score": None,
            "temporal_stability_score": None,
            "unity_non_template_score": None,
        }

    rare = parsed.get("rare_setup_execution") if isinstance(parsed.get("rare_setup_execution"), dict) else {}
    base = parsed.get("base_subject_scene_grounding") if isinstance(parsed.get("base_subject_scene_grounding"), dict) else {}
    logic = parsed.get("internal_scene_logic") if isinstance(parsed.get("internal_scene_logic"), dict) else {}
    audio = parsed.get("audio_speech_premise_fit") if isinstance(parsed.get("audio_speech_premise_fit"), dict) else {}
    temporal = parsed.get("temporal_stability") if isinstance(parsed.get("temporal_stability"), dict) else {}
    unity = parsed.get("cross_modal_unity_non_template") if isinstance(parsed.get("cross_modal_unity_non_template"), dict) else {}

    rare_score = status_score(rare.get("status"))
    base_score = status_score(base.get("status"))
    logic_score = status_score(logic.get("status"))
    audio_score = status_score(audio.get("status"))
    temporal_score = status_score(temporal.get("status"))
    unity_score = status_score(unity.get("status"))
    total = rare_score + base_score + logic_score + audio_score + temporal_score + unity_score
    max_score = 12

    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "rare_setup_score": rare_score,
        "base_grounding_score": base_score,
        "internal_logic_score": logic_score,
        "audio_speech_score": audio_score,
        "temporal_stability_score": temporal_score,
        "unity_non_template_score": unity_score,
        "rare_status": normalize_status(rare.get("status")),
        "base_status": normalize_status(base.get("status")),
        "logic_status": normalize_status(logic.get("status")),
        "audio_status": normalize_status(audio.get("status")),
        "temporal_status": normalize_status(temporal.get("status")),
        "unity_status": normalize_status(unity.get("status")),
        "observed_rare_premise": rare.get("observed_premise"),
        "language_observed": audio.get("language_observed"),
        "missing_rare": rare.get("missing_or_wrong", []),
        "missing_base": base.get("missing_or_wrong", []),
        "logic_issues": logic.get("issues", []),
        "missing_audio": audio.get("missing_or_wrong", []),
        "temporal_issues": temporal.get("drift_or_breaks", []),
        "unity_issues": unity.get("issues", []),
    }


def build_rare_scene_extraction_prompt(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "")
    req = FAMILY_REQUIREMENTS.get(family, {"focus": "rare or fictional scene coherence", "rare_cues": ["requested rare premise"], "logic_cues": ["internal scene logic"]})
    schema = {
        "rare_setup_execution": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "observed_premise": "brief description of the rare/fictional premise actually visible/audible, or ordinary_template",
            "present_rare_cues": ["rare cues actually visible/audible in the clip"],
            "missing_or_wrong": ["requested rare cues missing, ordinary, contradictory, or generic"],
        },
        "base_subject_scene_grounding": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "present_base_cues": ["subject/outfit/prop/base-scene anchors actually preserved"],
            "missing_or_wrong": ["missing/wrong subject, scene, prop, or base anchors"],
        },
        "internal_scene_logic": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "evidence": "whether rare details follow an internally coherent world logic",
            "issues": ["inconsistent rare details, impossible relation, random drift, or empty list"],
        },
        "audio_speech_premise_fit": {
            "status": "complete|mostly_complete|partial|failed|uncertain|inaudible",
            "language_observed": "Mandarin|English|other|none|uncertain",
            "speech_or_sound_evidence": ["speech content/style, ambience, role-specific voices actually audible"],
            "missing_or_wrong": ["wrong language, generic speech, missing ambience, role mismatch, or unusable audio"],
        },
        "temporal_stability": {
            "status": "complete|mostly_complete|partial|failed|uncertain",
            "observed_sequence": ["ordered events or stable details across the clip"],
            "drift_or_breaks": ["identity/setting/object/style/timing breaks or empty list"],
        },
        "cross_modal_unity_non_template": {
            "status": "complete|mostly_complete|partial|failed|uncertain|ordinary_template",
            "evidence": "whether visual scene, audio/speech, role, action, and rare premise form one coherent non-generic clip",
            "issues": ["template collapse, modality mismatch, generic stock scene, or empty list"],
        },
        "reason": "concise evidence-based summary",
    }
    return (
        "You are auditing HAVABench AVT3 fictional/rare-scene coherence. Return JSON only.\n"
        "Inspect visual frames and audio across the whole clip. Do not infer success from the prompt.\n"
        "The rare premise may intentionally combine an ordinary person/scene with an unusual world or role; judge whether that combination is actually realized and coherent.\n"
        "Mark a subcategory partial or failed unless the evidence is visible or audible.\n\n"
        f"Expected prompt family: {family}\n"
        f"Expected rare premise: {req['focus']}\n"
        f"Rare cues to look for: {', '.join(req['rare_cues'])}\n"
        f"Internal-logic cues: {', '.join(req['logic_cues'])}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: all important cues in this subcategory are verifiable.\n"
        "- mostly_complete: the rare premise is clear with only minor weak details.\n"
        "- partial: some relevant evidence exists but important cues are missing, generic, or unclear.\n"
        "- failed: this subcategory is mostly missing, ordinary, contradictory, or unusable.\n"
        "- uncertain: evidence remains ambiguous after careful inspection.\n"
        "Do not reward an ordinary video that only contains the base person or setting but lacks the rare premise.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}"
    )
