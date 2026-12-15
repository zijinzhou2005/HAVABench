from __future__ import annotations

import json
from typing import Any

from eval_lib.visible_text_judge import extract_required_text, score_visible_text_extraction


FAMILY_REQUIREMENTS: dict[str, dict[str, Any]] = {
    "game_hud": {
        "ui_type": "game_hud",
        "elements": ["health bar", "minimap", "skill icons", "cooldown circle", "quest label"],
    },
    "live_stream_overlay": {
        "ui_type": "live_stream_overlay",
        "elements": ["comments", "likes", "gift badges", "viewer count", "host camera frame"],
    },
    "phone_app_interface": {
        "ui_type": "phone_app_interface",
        "elements": ["top navigation", "cards", "toggle button", "status icons", "selected item"],
    },
    "video_player_or_presentation": {
        "ui_type": "video_player_or_presentation",
        "elements": ["title area", "progress bar", "controls", "slide pointer", "title"],
    },
    "coding_ide_terminal": {
        "ui_type": "coding_ide_terminal",
        "elements": ["file tree", "editor pane", "terminal logs", "cursor movement", "status text"],
    },
    "dashboard_chart_screen": {
        "ui_type": "dashboard_chart_screen",
        "elements": ["line chart", "numeric tiles", "sidebar filters", "table rows", "label"],
    },
}

UI_TYPE_ALIASES = {
    "game hud": "game_hud",
    "game_hud": "game_hud",
    "hud": "game_hud",
    "livestream": "live_stream_overlay",
    "live stream": "live_stream_overlay",
    "live_stream_overlay": "live_stream_overlay",
    "live overlay": "live_stream_overlay",
    "phone app": "phone_app_interface",
    "mobile app": "phone_app_interface",
    "phone_app_interface": "phone_app_interface",
    "video player": "video_player_or_presentation",
    "presentation": "video_player_or_presentation",
    "slide interface": "video_player_or_presentation",
    "video_player_or_presentation": "video_player_or_presentation",
    "coding ide": "coding_ide_terminal",
    "ide": "coding_ide_terminal",
    "terminal": "coding_ide_terminal",
    "coding_ide_terminal": "coding_ide_terminal",
    "dashboard": "dashboard_chart_screen",
    "data dashboard": "dashboard_chart_screen",
    "dashboard_chart_screen": "dashboard_chart_screen",
    "none": "none",
    "absent": "none",
    "other": "other",
    "uncertain": "uncertain",
}

LABEL_SCORES = {"A": 100.0, "B": 65.0, "C": 0.0}


def normalize_ui_type(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    text = " ".join(text.split())
    return UI_TYPE_ALIASES.get(text, UI_TYPE_ALIASES.get(text.replace(" ", "_"), text.replace(" ", "_")))


def element_score(presence: Any) -> int:
    value = str(presence or "").strip().lower()
    if value in {"clear", "present", "yes", "visible", "recognizable"}:
        return 2
    if value in {"partial", "weak", "ambiguous", "uncertain", "brief", "approximate"}:
        return 1
    return 0


def stability_score(value: Any) -> int:
    value = str(value or "").strip().lower()
    if value in {"stable", "mostly_stable", "steady"}:
        return 2
    if value in {"minor_drift", "minor_flicker", "partial", "uncertain", "brief_instability"}:
        return 1
    return 0


def score_ui_layout_policy(
    *,
    ui_type_match: str,
    required_regions: list[dict[str, Any]],
    required_text_status: str,
    layout_stability: str,
    media_readable: bool = True,
) -> dict[str, Any]:
    regions = [
        {
            "name": region.get("name"),
            "essential": bool(region.get("essential", True)),
            "status": str(region.get("status") or "").strip().lower(),
            "evidence": region.get("evidence"),
        }
        for region in required_regions
    ]
    evidence = {
        "ui_type_match": str(ui_type_match or "").strip().lower(),
        "required_text_status": str(required_text_status or "").strip().lower(),
        "layout_stability": str(layout_stability or "").strip().lower(),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "regions": regions,
            "evidence": evidence,
        }
    failed_regions = [
        region
        for region in regions
        if region["essential"] and region["status"] in {"missing", "wrong", "absent", "failed"}
    ]
    hard_gate = None
    if evidence["ui_type_match"] in {"missing", "wrong", "none", "generic", "failed"}:
        hard_gate = "requested_ui_type_missing_or_wrong"
    elif failed_regions:
        hard_gate = "essential_ui_region_missing_or_wrong"
    elif evidence["required_text_status"] in {"wrong", "absent", "missing", "unreadable"}:
        hard_gate = "required_ui_text_missing_or_wrong"
    elif evidence["layout_stability"] in {"unstable", "melting", "failed", "absent"}:
        hard_gate = "ui_layout_temporally_unstable"
    if hard_gate:
        label = "C"
    elif (
        evidence["ui_type_match"] in {"complete", "exact", "clear"}
        and all(region["status"] in {"complete", "clear", "present"} for region in regions)
        and evidence["required_text_status"] == "exact"
        and evidence["layout_stability"] in {"stable", "complete"}
    ):
        label = "A"
    else:
        label = "B"
    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "failed_region_names": [region["name"] for region in failed_regions],
        "regions": regions,
        "evidence": evidence,
    }

def validate_ui_layout_extraction(parsed: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    if not parsed.get("observed_ui_type"):
        missing.append("observed_ui_type")
    if not isinstance(parsed.get("expected_elements"), list):
        missing.append("expected_elements")
    if "required_text" not in parsed:
        missing.append("required_text")
    if not parsed.get("layout_stability"):
        missing.append("layout_stability")
    return missing


def score_required_text(parsed: dict[str, Any] | None, required_text: str | None) -> dict[str, Any]:
    if not required_text:
        return {"score": None, "status": "missing_required_text", "candidate": None}
    text_obj: dict[str, Any] = {}
    if isinstance(parsed, dict):
        raw = parsed.get("required_text")
        if isinstance(raw, dict):
            text_obj = dict(raw)
        else:
            text_obj = {
                "status": parsed.get("required_text_status"),
                "best_visible_text": parsed.get("best_visible_text"),
                "exact_required_text_visible": parsed.get("exact_required_text_visible"),
            }
    score = score_visible_text_extraction(text_obj, required_text)
    return {"score": score.score, "status": score.status, "candidate": score.exact_candidate}


def score_ui_layout_extraction(parsed: dict[str, Any] | None, sample: dict[str, Any]) -> dict[str, Any]:
    family = str(sample.get("prompt_family") or "")
    req = FAMILY_REQUIREMENTS.get(family)
    if req is None:
        return {
            "score": None,
            "max_score": None,
            "percentage": None,
            "status": "unsupported_family",
            "error": f"Unsupported AVT5 UI family: {family}",
        }

    required_text = extract_required_text(str(sample.get("prompt") or ""))
    if not isinstance(parsed, dict):
        return {
            "score": None,
            "max_score": None,
            "percentage": None,
            "ui_type_score": None,
            "element_score": None,
            "text_score": None,
            "stability_score": None,
            "status": "unparsed",
        }

    expected_type = str(req["ui_type"])
    schema_errors = validate_ui_layout_extraction(parsed)
    if schema_errors:
        return {
            "score": None,
            "max_score": 8,
            "percentage": None,
            "ui_type_score": None,
            "element_score": None,
            "text_score": None,
            "stability_score": None,
            "observed_ui_type": normalize_ui_type(parsed.get("observed_ui_type")),
            "expected_ui_type": expected_type,
            "text_status": None,
            "text_candidate": None,
            "missing_elements": [],
            "status": "invalid_schema",
            "schema_errors": schema_errors,
        }

    observed_type = normalize_ui_type(parsed.get("observed_ui_type"))
    if observed_type == expected_type:
        type_score = 2
    elif observed_type in {"none", "absent", "missing"}:
        type_score = 0
    else:
        type_score = 1

    reported_elements = parsed.get("expected_elements")
    presence_by_name: dict[str, Any] = {}
    if isinstance(reported_elements, list):
        for item in reported_elements:
            if isinstance(item, dict):
                name = str(item.get("name") or "").strip().lower()
                if name:
                    presence_by_name[name] = item.get("presence")

    element_scores: list[int] = []
    missing_names: list[str] = []
    for name in req["elements"]:
        score = element_score(presence_by_name.get(str(name).lower()))
        element_scores.append(score)
        if score == 0:
            missing_names.append(str(name))
    elem_score = (sum(element_scores) / (2 * len(element_scores))) * 2 if element_scores else 0.0

    text_info = score_required_text(parsed, required_text)
    text_score = text_info["score"] if text_info["score"] is not None else 0
    stable_score = stability_score(parsed.get("layout_stability"))

    total = type_score + elem_score + text_score + stable_score
    max_score = 8
    return {
        "score": round(total, 4),
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "ui_type_score": type_score,
        "element_score": round(elem_score, 4),
        "text_score": text_score,
        "stability_score": stable_score,
        "observed_ui_type": observed_type,
        "expected_ui_type": expected_type,
        "text_status": text_info["status"],
        "text_candidate": text_info["candidate"],
        "missing_elements": missing_names,
        "status": "ok",
    }


def build_ui_layout_extraction_prompt(sample: dict[str, Any]) -> str:
    family = str(sample.get("prompt_family") or "")
    req = FAMILY_REQUIREMENTS[family]
    required_text = extract_required_text(str(sample.get("prompt") or ""))
    schema = {
        "observed_ui_type": "game_hud|live_stream_overlay|phone_app_interface|video_player_or_presentation|coding_ide_terminal|dashboard_chart_screen|none|other|uncertain",
        "ui_type_evidence": "brief visible evidence, not inferred from prompt",
        "expected_elements": [
            {
                "name": name,
                "presence": "clear|partial|missing|wrong|uncertain",
                "location": "top|bottom|left|right|center|overlay|background|unknown",
                "evidence": "brief visible evidence",
            }
            for name in req["elements"]
        ],
        "required_text": {
            "target": required_text,
            "best_visible_text": "exact visible transcription or null",
            "exact_required_text_visible": False,
            "status": "exact|partial|wrong|absent|unreadable|uncertain",
        },
        "layout_stability": "stable|minor_drift|minor_flicker|unstable|melting|absent|uncertain",
        "temporal_defects": ["brief list of flicker, drift, melting, jumping, or empty list"],
        "human_video_inside_ui": "clear|partial|missing|uncertain",
        "reason": "concise frame-grounded explanation",
    }
    return (
        "You are auditing an HAVABench UI/screen-layout video. Return JSON only.\n"
        "Do extraction, not generous scoring. Inspect visible frames across the full clip.\n"
        "Do not infer UI elements from the prompt; mark them missing unless actually visible.\n\n"
        "For this metric, the UI/screen layer is the target capability. A normal human scene without "
        "the requested UI wrapper or screen layout is a UI failure even if the person, action, or "
        "background matches the prompt.\n\n"
        f"Expected UI family: {req['ui_type']}\n"
        f"Expected UI elements: {', '.join(req['elements'])}\n"
        f"Required exact UI/text label: {required_text}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Presence definitions:\n"
        "- clear: recognizable and positioned like a UI/screen element.\n"
        "- partial: weak, incomplete, brief, or approximate but still related.\n"
        "- missing: no visible evidence.\n"
        "- wrong: a visibly different element or label appears instead.\n"
        "- uncertain: evidence remains ambiguous after inspection.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}"
    )
