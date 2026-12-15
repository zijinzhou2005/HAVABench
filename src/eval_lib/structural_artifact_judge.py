from __future__ import annotations

import json
from typing import Any


FAMILY_FOCUS = {
    "face_mouth_structure_artifacts": (
        "mouth, teeth, cheeks, eyes, nearby facial boundaries, and speech-related face deformation"
    ),
    "wide_mouth_face_artifacts": (
        "jaw, teeth, lips, tongue, cheeks, and face shape during wide-mouth speaking or singing"
    ),
    "hand_finger_object_integrity": (
        "visible hands, finger count/joints, held object shape, and grip boundaries"
    ),
    "body_joint_integrity": (
        "torso, shoulders, elbows, wrists, hips, knees, ankles, body proportions, and limb continuity"
    ),
    "body_object_contact_artifacts": (
        "human-object contact, surface occlusion, penetration, floating, melting, and contact stability"
    ),
    "fine_detail_visual_artifacts": (
        "small objects, patterned surfaces, clothing/hair edges, face details, background anchors, flicker, and tearing"
    ),
}

STATUS_SCORES = {
    "complete": 2,
    "clear": 2,
    "good": 2,
    "mostly_complete": 2,
    "stable": 2,
    "clean": 2,
    "intact": 2,
    "plausible": 2,
    "minor_issue": 1,
    "partial": 1,
    "weak": 1,
    "uncertain": 1,
    "ambiguous": 1,
    "failed": 0,
    "missing": 0,
    "wrong": 0,
    "broken": 0,
    "deformed": 0,
    "melted": 0,
    "flicker": 0,
    "tearing": 0,
    "unjudgeable": 0,
}

LABEL_SCORES = {"A": 100.0, "B": 65.0, "C": 0.0}


def normalize_status(value: Any, *, axis: str | None = None) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    text = "_".join(text.split())
    aliases = {
        "present": "complete",
        "yes": "complete",
        "ok": "complete",
        "mostly": "mostly_complete",
        "mostly_clear": "mostly_complete",
        "minor": "minor_issue",
        "slight": "minor_issue",
        "slight_issue": "minor_issue",
        "small_issue": "minor_issue",
        "minor_artifact": "minor_issue",
        "partly": "partial",
        "limited": "weak",
        "no": "missing",
        "not_visible": "missing",
        "mostly_hidden": "missing",
        "not_judgeable": "unjudgeable",
        "not_assessable": "unjudgeable",
        "impossible": "failed",
        "severe": "failed",
        "major_issue": "failed",
        "severe_issue": "failed",
        "warped": "deformed",
        "morphed": "deformed",
        "morphing": "deformed",
        "duplicated": "broken",
        "extra_parts": "broken",
        "missing_parts": "broken",
    }
    artifact_absence_aliases = {
        "absent": "complete",
        "none": "complete",
        "none_visible": "complete",
        "no_artifact": "complete",
        "no_artifacts": "complete",
        "artifact_free": "complete",
        "clean_enough": "mostly_complete",
        "minor": "minor_issue",
        "minor_artifacts": "minor_issue",
        "some_artifacts": "partial",
        "visible_artifacts": "failed",
        "persistent_artifacts": "failed",
        "severe_artifacts": "failed",
    }
    contact_aliases = {
        "not_applicable": "complete",
        "not_requested": "complete",
        "no_contact_required": "complete",
        "no_special_contact": "complete",
        "no_issue": "complete",
    }
    if axis == "artifact_absence":
        return artifact_absence_aliases.get(text, aliases.get(text, text))
    if axis == "contact_occlusion":
        return contact_aliases.get(text, aliases.get(text, text))
    if text in {"absent", "none"}:
        return "missing"
    return aliases.get(text, text)


def status_score(value: Any, *, axis: str | None = None) -> int:
    return STATUS_SCORES.get(normalize_status(value, axis=axis), 0)


def score_structural_artifact_policy(
    *,
    target_visibility: str,
    human_anatomy: str,
    object_structure: str,
    contact_occlusion: str,
    artifact_absence: str,
    media_readable: bool = True,
) -> dict[str, Any]:
    evidence = {
        "target_visibility": normalize_status(target_visibility, axis="visibility"),
        "human_anatomy": normalize_status(human_anatomy, axis="human_structure"),
        "object_structure": normalize_status(object_structure, axis="object_background"),
        "contact_occlusion": normalize_status(contact_occlusion, axis="contact_occlusion"),
        "artifact_absence": normalize_status(artifact_absence, axis="artifact_absence"),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "evidence": evidence,
        }
    structural_failures = {
        key
        for key in ("human_anatomy", "object_structure", "contact_occlusion", "artifact_absence")
        if status_score(
            evidence[key],
            axis="artifact_absence" if key == "artifact_absence" else None,
        )
        == 0
    }
    if structural_failures:
        label = "C"
        hard_gate = "in_scope_structural_defect"
    elif evidence["target_visibility"] in {"missing", "unjudgeable"}:
        label = "B"
        hard_gate = "target_region_not_fully_visible"
    elif any(
        status_score(
            value,
            axis="artifact_absence" if key == "artifact_absence" else None,
        )
        == 1
        for key, value in evidence.items()
    ):
        label = "B"
        hard_gate = None
    else:
        label = "A"
        hard_gate = None
    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "failed_axes": sorted(structural_failures),
        "evidence": evidence,
    }


def _field(parsed: dict[str, Any], key: str) -> dict[str, Any]:
    value = parsed.get(key)
    return value if isinstance(value, dict) else {}


def score_structural_artifact_extraction(parsed: dict[str, Any] | None) -> dict[str, Any]:
    expected_keys = {
        "structural_trace",
        "target_region_visibility",
        "human_anatomy_integrity",
        "object_background_integrity",
        "contact_occlusion_plausibility",
        "local_artifact_absence",
    }
    if not isinstance(parsed, dict) or not expected_keys.issubset(parsed):
        return {
            "status": "malformed_or_unparsed",
            "score": None,
            "max_score": None,
            "percentage": None,
            "target_region_visibility_score": None,
            "human_structure_score": None,
            "object_background_score": None,
            "contact_occlusion_score": None,
            "artifact_absence_score": None,
        }

    trace = _field(parsed, "structural_trace")
    visibility = _field(parsed, "target_region_visibility")
    human = _field(parsed, "human_anatomy_integrity")
    object_background = _field(parsed, "object_background_integrity")
    contact = _field(parsed, "contact_occlusion_plausibility")
    artifact = _field(parsed, "local_artifact_absence")

    visibility_score = status_score(visibility.get("status"), axis="visibility")
    human_score = status_score(human.get("status"), axis="human_structure")
    object_background_score = status_score(object_background.get("status"), axis="object_background")
    contact_score = status_score(contact.get("status"), axis="contact_occlusion")
    artifact_score = status_score(artifact.get("status"), axis="artifact_absence")
    total = visibility_score + human_score + object_background_score + contact_score + artifact_score
    max_score = 10

    return {
        "status": "ok",
        "score": total,
        "max_score": max_score,
        "percentage": round(100.0 * total / max_score, 4),
        "target_region_visibility_score": visibility_score,
        "human_structure_score": human_score,
        "object_background_score": object_background_score,
        "contact_occlusion_score": contact_score,
        "artifact_absence_score": artifact_score,
        "target_region_visibility_status": normalize_status(visibility.get("status"), axis="visibility"),
        "human_structure_status": normalize_status(human.get("status"), axis="human_structure"),
        "object_background_status": normalize_status(
            object_background.get("status"), axis="object_background"
        ),
        "contact_occlusion_status": normalize_status(contact.get("status"), axis="contact_occlusion"),
        "artifact_absence_status": normalize_status(artifact.get("status"), axis="artifact_absence"),
        "start_state": trace.get("start_state"),
        "middle_state": trace.get("middle_state"),
        "end_state": trace.get("end_state"),
        "visible_target_regions": trace.get("visible_target_regions", []),
        "artifact_events": trace.get("artifact_events", []),
        "overall_visibility": trace.get("overall_visibility"),
        "target_visibility_evidence": visibility.get("evidence"),
        "target_visibility_issues": visibility.get("issues", []),
        "human_structure_evidence": human.get("evidence"),
        "human_structure_issues": human.get("issues", []),
        "object_background_evidence": object_background.get("evidence"),
        "object_background_issues": object_background.get("issues", []),
        "contact_occlusion_evidence": contact.get("evidence"),
        "contact_occlusion_issues": contact.get("issues", []),
        "artifact_absence_evidence": artifact.get("evidence"),
        "artifact_absence_issues": artifact.get("issues", []),
        "reason": parsed.get("reason"),
    }


def build_structural_artifact_extraction_prompt(
    sample: dict[str, Any], *, has_reference_image: bool = False
) -> str:
    family = str(sample.get("prompt_family") or "")
    schema = {
        "structural_trace": {
            "start_state": "visible target regions and structural condition near the start",
            "middle_state": "visible target regions and structural condition in the middle",
            "end_state": "visible target regions and structural condition near the end",
            "visible_target_regions": [
                "face/mouth, hands/fingers, body joints, contact object, background/fine detail, or other visible target"
            ],
            "artifact_events": [
                {
                    "time_range": "seconds or unknown",
                    "region": "face/hand/body/object/background",
                    "issue": "deformation, missing/extra part, penetration, flicker, tearing, smear, ghosting, or none",
                    "severity": "none|minor|major|uncertain",
                }
            ],
            "overall_visibility": "clear|partial|mostly_hidden|not_visible|uncertain",
        },
        "target_region_visibility": {
            "status": "complete|mostly_complete|partial|missing|uncertain|unjudgeable",
            "evidence": "whether the V2 target region is visible enough to judge structure",
            "issues": ["target hidden, too small, cropped out, heavy blur/occlusion, or empty list"],
        },
        "human_anatomy_integrity": {
            "status": "complete|mostly_complete|minor_issue|partial|failed|uncertain|unjudgeable",
            "evidence": "face/mouth/teeth/eyes/hands/fingers/limbs/joints/body proportions visible in the clip",
            "issues": [
                "extra/missing/fused fingers, broken joints, warped mouth/teeth, collapsed face/body, impossible proportions, or empty list"
            ],
        },
        "object_background_integrity": {
            "status": "complete|mostly_complete|minor_issue|partial|failed|uncertain|unjudgeable",
            "evidence": "held/interacted object, clothing/hair edges, small details, and background anchors retain coherent structure",
            "issues": ["object melts/duplicates/changes shape, background detail corrupts, texture crawls, or empty list"],
        },
        "contact_occlusion_plausibility": {
            "status": "complete|mostly_complete|minor_issue|partial|failed|uncertain|unjudgeable",
            "evidence": "hand-object, body-object, face-accessory, feet-floor, and ordinary occlusion/boundary behavior",
            "issues": ["floating, penetration, impossible overlap, detached object, wrong occlusion boundary, or empty list"],
        },
        "local_artifact_absence": {
            "status": "complete|mostly_complete|minor_issue|partial|failed|uncertain|unjudgeable",
            "evidence": "absence or presence of flicker, tearing, ghosting, smear, blur collapse, local noise, sudden deformation",
            "issues": ["flicker, tearing, ghosting, smear, blur collapse, local noise, deformation, or empty list"],
        },
        "reason": "concise muted-video visual evidence summary",
    }
    reference_line = (
        "A reference image may be provided before the video; use it only as context for the intended subject/scene, and score the generated muted video itself."
        if has_reference_image
        else "No reference image is needed for scoring; judge the generated muted video itself."
    )
    return (
        "You are auditing HAVABench V2 Structural Integrity and Visual Artifacts. Return JSON only.\n"
        "Use muted-video visual evidence from the full clip: start, middle, and end. Ignore all audio, speech, singing, music, and room tone.\n"
        f"{reference_line}\n"
        "First inspect the actual visible target regions, then score structural integrity. Do not infer success from the prompt.\n"
        "Check human body, hands, fingers, face, mouth, teeth, eyes, background anchors, small objects, held/interacted objects, contact boundaries, local deformation, flicker, tearing, smearing, ghosting, missing or extra parts, floating, penetration, and sudden local noise.\n"
        "This is not a general aesthetics score. A beautiful, cinematic, or prompt-following clip must receive low structural scores if the face, hands, body, objects, contact, background details, or local regions are warped, broken, flickering, melting, or unreliable.\n"
        "Do not penalize ordinary camera motion, stylization, low detail, or mild softness unless it creates a visible structural defect or prevents judging the target region.\n\n"
        f"Prompt family: {family}\n"
        f"Expected V2 focus: {FAMILY_FOCUS.get(family, 'visible human/object/background structural integrity and local artifact absence')}\n\n"
        "Generation prompt for reference:\n"
        f"{sample.get('prompt')}\n\n"
        "Status definitions:\n"
        "- complete: visible evidence clearly satisfies the subrequirement with no structural defect.\n"
        "- mostly_complete: clear success with only negligible ambiguity.\n"
        "- minor_issue: one brief or small visible issue that does not break the target structure.\n"
        "- partial/weak: relevant evidence exists but the structure is unclear, intermittently visible, or meaningfully degraded.\n"
        "- failed: target region is missing, broken, warped, duplicated, fused, melting, penetrating, flickering, tearing, smeared, or structurally unreliable.\n"
        "- uncertain/unjudgeable: the video is too unclear or hidden to assess; do not treat this as success.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Keep lists short: at most five visible regions, artifact events, or issues per field."
    )
