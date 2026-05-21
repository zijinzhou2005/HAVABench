from __future__ import annotations

import re
import unicodedata
from collections import Counter


CJK_RE = re.compile(r"[\u3400-\u9fff]")


def has_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text or ""))


def normalize_text(text: str, *, keep_spaces: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    if keep_spaces:
        text = re.sub(r"[^\w\u3400-\u9fff]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()
    return re.sub(r"[^\w\u3400-\u9fff]+", "", text)


def tokenize_for_wer(text: str) -> list[str]:
    normalized = normalize_text(text, keep_spaces=True)
    if has_cjk(normalized):
        # CJK text is better treated at character level unless a tokenizer is supplied.
        return list(normalize_text(normalized))
    return [token for token in normalized.split(" ") if token]


def levenshtein_distance(left: list[str], right: list[str]) -> int:
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, start=1):
        current = [i]
        for j, right_item in enumerate(right, start=1):
            substitution_cost = 0 if left_item == right_item else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + substitution_cost,
                )
            )
        previous = current
    return previous[-1]


def edit_error_rate(reference: str, hypothesis: str) -> dict:
    reference_tokens = tokenize_for_wer(reference)
    hypothesis_tokens = tokenize_for_wer(hypothesis)
    distance = levenshtein_distance(reference_tokens, hypothesis_tokens)
    denominator = max(1, len(reference_tokens))
    error_rate = distance / denominator
    return {
        "distance": distance,
        "reference_units": len(reference_tokens),
        "hypothesis_units": len(hypothesis_tokens),
        "error_rate": error_rate,
        "similarity_100": max(0.0, 100.0 * (1.0 - min(1.0, error_rate))),
        "unit": "char" if has_cjk(reference) else "word",
    }


def character_error_rate(reference: str, hypothesis: str) -> dict:
    reference_chars = list(normalize_text(reference))
    hypothesis_chars = list(normalize_text(hypothesis))
    distance = levenshtein_distance(reference_chars, hypothesis_chars)
    denominator = max(1, len(reference_chars))
    error_rate = distance / denominator
    return {
        "distance": distance,
        "reference_units": len(reference_chars),
        "hypothesis_units": len(hypothesis_chars),
        "error_rate": error_rate,
        "similarity_100": max(0.0, 100.0 * (1.0 - min(1.0, error_rate))),
    }


def extract_quoted_after(text: str, markers: tuple[str, ...]) -> str | None:
    if not text:
        return None
    for marker in markers:
        marker_index = text.find(marker)
        if marker_index < 0:
            continue
        suffix = text[marker_index:]
        match = re.search(r'"([^"]+)"', suffix)
        if match:
            return match.group(1)
    return None


def extract_spoken_target(prompt: str | None) -> str | None:
    prompt = prompt or ""
    target = extract_quoted_after(
        prompt,
        (
            "The speaker says",
            "Main speaker says",
            "main speaker:",
            "Dialogue:",
        ),
    )
    if target:
        return target
    match = re.search(r"<S>(.*?)<E>", prompt)
    if match:
        return match.group(1).strip()
    return None


def extract_visible_text_target(prompt: str | None) -> str | None:
    prompt = prompt or ""
    target = extract_quoted_after(
        prompt,
        (
            "Visible text requirement",
            "exact text",
            "reading",
            "clearly show",
        ),
    )
    if target:
        return target
    return None


def keyword_recall(reference: str, hypothesis: str) -> dict:
    if not reference:
        return {"recall": None, "matched": [], "missing": []}
    if has_cjk(reference):
        ref_units = list(normalize_text(reference))
        hyp_units = set(normalize_text(hypothesis))
    else:
        ref_units = [token for token in tokenize_for_wer(reference) if len(token) > 1 or token.isdigit()]
        hyp_units = set(tokenize_for_wer(hypothesis))

    counts = Counter(ref_units)
    matched: list[str] = []
    missing: list[str] = []
    for unit, count in counts.items():
        if unit in hyp_units:
            matched.extend([unit] * count)
        else:
            missing.extend([unit] * count)
    total = len(matched) + len(missing)
    return {
        "recall": (len(matched) / total) if total else None,
        "recall_100": (100.0 * len(matched) / total) if total else None,
        "matched": matched[:80],
        "missing": missing[:80],
    }
