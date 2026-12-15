from __future__ import annotations

import json
from typing import Any


BLOCKED_KEY_PARTS = (
    "bucket",
    "choice",
    "component_scores",
    "grade",
    "normalized",
    "paper_report",
    "score",
    "token",
)
BLOCKED_EXACT_KEYS = {
    "model",
    "config",
    "raw_whisper",
    "sampled_frame_indices",
    "target_phrase",
}
MAX_DEPTH = 4
MAX_DICT_ITEMS = 24
MAX_LIST_ITEMS = 8
MAX_STRING_CHARS = 800
MAX_EVIDENCE_CHARS = 6000


def build_expert_observation_bundle(expert_stage: dict | None) -> dict | None:
    """Return compact, score-free specialist observations for an MLLM judge."""
    if not isinstance(expert_stage, dict):
        return None

    experts = []
    results = expert_stage.get("results")
    if not isinstance(results, dict):
        return None

    for name, result in results.items():
        if not isinstance(result, dict) or result.get("status") != "ok":
            continue
        entry = {
            "expert": str(name),
            "status": "ok",
            "input_modality": result.get("input_modality"),
            "scope_note": result.get("scope_note"),
        }
        if result.get("confidence") is not None:
            entry["confidence"] = result["confidence"]

        observations = {
            key: value
            for key, value in result.items()
            if key
            not in {
                "status",
                "input_modality",
                "scope_note",
                "confidence",
            }
        }
        sanitized = sanitize_observations(observations)
        if sanitized:
            entry["observations"] = sanitized
        experts.append(entry)

    if not experts:
        return None

    bundle = {
        "policy": (
            "Fallible auxiliary observations only. No specialist final grade or "
            "normalized score is included."
        ),
        "experts": experts,
    }
    return trim_bundle(bundle)


def sanitize_observations(value: Any, *, depth: int = 0) -> Any:
    if depth > MAX_DEPTH:
        return None
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:MAX_STRING_CHARS]
    if isinstance(value, list):
        items = [
            sanitize_observations(item, depth=depth + 1)
            for item in value[:MAX_LIST_ITEMS]
        ]
        return [item for item in items if item is not None]
    if not isinstance(value, dict):
        return str(value)[:MAX_STRING_CHARS]

    sanitized = {}
    for key, item in list(value.items())[:MAX_DICT_ITEMS]:
        normalized_key = str(key).lower()
        if normalized_key in BLOCKED_EXACT_KEYS:
            continue
        if any(part in normalized_key for part in BLOCKED_KEY_PARTS):
            continue
        sanitized_item = sanitize_observations(item, depth=depth + 1)
        if sanitized_item not in (None, {}, []):
            sanitized[str(key)] = sanitized_item
    return sanitized


def trim_bundle(bundle: dict) -> dict:
    encoded = json.dumps(bundle, ensure_ascii=False)
    if len(encoded) <= MAX_EVIDENCE_CHARS:
        return bundle

    trimmed_experts = []
    remaining = MAX_EVIDENCE_CHARS
    for expert in bundle["experts"]:
        encoded_expert = json.dumps(expert, ensure_ascii=False)
        if len(encoded_expert) <= remaining:
            trimmed_experts.append(expert)
            remaining -= len(encoded_expert)
            continue

        compact = {
            "expert": expert["expert"],
            "status": expert["status"],
            "input_modality": expert.get("input_modality"),
            "scope_note": str(expert.get("scope_note") or "")[:MAX_STRING_CHARS],
        }
        observations = expert.get("observations")
        if isinstance(observations, dict):
            compact["observations"] = dict(list(observations.items())[:5])
        if len(json.dumps(compact, ensure_ascii=False)) <= remaining:
            trimmed_experts.append(compact)
        break

    return {
        "policy": bundle["policy"],
        "experts": trimmed_experts,
        "truncated": True,
    }
