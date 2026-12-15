from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


REQUIRED_TEXT_PATTERNS = (
    re.compile(r'Visible text requirement:.*?exact text "([^"]+)"', re.IGNORECASE | re.DOTALL),
    re.compile(r'exact text "([^"]+)"', re.IGNORECASE),
    re.compile(r"Visible text requirement:.*?exact text '([^']+)'", re.IGNORECASE | re.DOTALL),
    re.compile(r"exact text '([^']+)'", re.IGNORECASE),
)

LABEL_SCORES = {"A": 100.0, "B": 65.0, "C": 0.0}


@dataclass(frozen=True)
class VisibleTextScore:
    score: int | None
    max_score: int | None
    percentage: float | None
    status: str
    exact_candidate: str | None = None


def extract_required_text(prompt: str) -> str | None:
    for pattern in REQUIRED_TEXT_PATTERNS:
        match = pattern.search(prompt)
        if match:
            return match.group(1).strip()
    return None


def normalize_visible_text(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def score_visible_text_consistency_policy(
    *,
    ocr_status: str,
    readability: str,
    temporal_stability: str,
    speech_text_consistency: str,
    media_readable: bool = True,
) -> dict[str, Any]:
    evidence = {
        "ocr_status": str(ocr_status or "").strip().lower(),
        "readability": str(readability or "").strip().lower(),
        "temporal_stability": str(temporal_stability or "").strip().lower(),
        "speech_text_consistency": str(speech_text_consistency or "").strip().lower(),
    }
    if not media_readable:
        return {
            "status": "exclude_corrupt_media",
            "label": None,
            "score": None,
            "hard_gate": "corrupt_media",
            "evidence": evidence,
        }
    hard_gate = None
    if evidence["ocr_status"] in {"wrong", "absent", "missing", "unreadable"}:
        hard_gate = "required_visible_text_missing_or_wrong"
    elif evidence["readability"] in {"failed", "low", "unreadable", "missing"}:
        hard_gate = "required_visible_text_unreadable"
    elif evidence["speech_text_consistency"] in {"failed", "wrong", "contradicted"}:
        hard_gate = "speech_visible_text_contradiction"
    if hard_gate:
        label = "C"
    elif (
        evidence["ocr_status"] == "exact"
        and evidence["readability"] in {"high", "clear", "complete"}
        and evidence["temporal_stability"] in {"stable", "complete"}
        and evidence["speech_text_consistency"] in {"complete", "consistent", "not_applicable"}
    ):
        label = "A"
    else:
        label = "B"
    return {
        "status": "ok",
        "label": label,
        "score": LABEL_SCORES[label],
        "hard_gate": hard_gate,
        "evidence": evidence,
    }


def build_visible_text_extraction_prompt(
    sample: dict[str, Any],
    required_text: str,
    *,
    metric_id: str | None = None,
) -> str:
    prompt = str(sample.get("prompt") or "")
    schema = {
        "required_text": required_text,
        "visible_text_evidence": [
            {
                "text": "exact transcription of a visible string",
                "where": "caption/board/sign/poster/note/screen/lower-third/unknown",
                "readability": "high|medium|low",
                "stability": "stable|brief|flickering|morphing|unclear",
                "frames_seen": "most|some|few|one|none",
            }
        ],
        "best_visible_text": "string or null",
        "exact_required_text_visible": True,
        "status": "exact|partial|wrong|absent|unreadable|uncertain",
        "reason": "brief evidence grounded in visible frames",
    }
    metric_line = f"Metric: {metric_id}\n" if metric_id else ""
    return (
        "You are auditing exact in-video text for HAVABench. Return JSON only.\n"
        "Your job is extraction, not generous scoring. Inspect visible video frames carefully across the clip.\n"
        "Transcribe only text that is actually visible in the video. Do not infer the required text from the prompt.\n"
        "If the requested text is absent, garbled, replaced by another language/string, or unreadable, say so directly.\n\n"
        f"{metric_line}"
        f"Required exact visible text: {required_text}\n\n"
        "Generation prompt for reference:\n"
        f"{prompt}\n\n"
        "Status definitions:\n"
        "- exact: the required exact text is readable and stable enough to verify.\n"
        "- partial: only part of the required text is readable or it is briefly visible, but the intended string is still partly verifiable.\n"
        "- wrong: a different readable string is visible instead of the required exact text.\n"
        "- absent: no relevant visible text appears.\n"
        "- unreadable: text-like marks appear but cannot be transcribed.\n"
        "- uncertain: evidence is too ambiguous after inspection.\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}"
    )


def visible_text_candidates(parsed: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    for key in ("best_visible_text", "text", "transcription", "visible_text"):
        value = parsed.get(key)
        if isinstance(value, str) and value.strip():
            candidates.append(value)
    evidence = parsed.get("visible_text_evidence")
    if isinstance(evidence, list):
        for item in evidence:
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                candidates.append(item["text"])
    return candidates


def is_partial_text_match(candidate: str, required_text: str) -> bool:
    candidate_norm = normalize_visible_text(candidate)
    required_norm = normalize_visible_text(required_text)
    if not candidate_norm or not required_norm or candidate_norm == required_norm:
        return False
    shorter, longer = sorted((candidate_norm, required_norm), key=len)
    return len(shorter) >= max(2, int(len(longer) * 0.5)) and shorter in longer


def score_visible_text_extraction(parsed: dict[str, Any] | None, required_text: str) -> VisibleTextScore:
    if not isinstance(parsed, dict):
        return VisibleTextScore(score=None, max_score=None, percentage=None, status="unparsed")

    required_norm = normalize_visible_text(required_text)
    candidates = visible_text_candidates(parsed)
    exact_candidate = None
    partial_candidate = None
    for candidate in candidates:
        if normalize_visible_text(candidate) == required_norm:
            exact_candidate = candidate
            break
        if partial_candidate is None and is_partial_text_match(candidate, required_text):
            partial_candidate = candidate

    exact_flag = parsed.get("exact_required_text_visible") is True
    status = str(parsed.get("status") or "").strip().lower()

    if exact_candidate is not None or (exact_flag and status == "exact"):
        return VisibleTextScore(score=2, max_score=2, percentage=100.0, status="exact", exact_candidate=exact_candidate)
    if status in {"partial", "partial_match", "uncertain"}:
        return VisibleTextScore(score=1, max_score=2, percentage=50.0, status="partial" if status == "partial_match" else status, exact_candidate=partial_candidate)
    if partial_candidate is not None:
        return VisibleTextScore(score=1, max_score=2, percentage=50.0, status="partial", exact_candidate=partial_candidate)
    if status in {"wrong", "mismatch", "absent", "missing", "unreadable", "garbled"}:
        normalized_status = {"mismatch": "wrong", "missing": "absent", "garbled": "unreadable"}.get(status, status)
        return VisibleTextScore(score=0, max_score=2, percentage=0.0, status=normalized_status)
    if candidates:
        return VisibleTextScore(score=0, max_score=2, percentage=0.0, status="wrong")
    return VisibleTextScore(score=None, max_score=None, percentage=None, status=status or "unknown")
