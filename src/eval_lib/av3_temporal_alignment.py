from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.signal import find_peaks


DEFAULT_UNMATCHED_PENALTY_SEC = 0.60


@dataclass(frozen=True)
class EventMatch:
    visual_index: int
    audio_index: int
    visual_time_sec: float
    audio_time_sec: float

    @property
    def signed_offset_sec(self) -> float:
        return self.audio_time_sec - self.visual_time_sec


def finite_times(values: Sequence[float | int | None]) -> list[float]:
    result: list[float] = []
    for value in values:
        if value is None:
            continue
        number = float(value)
        if math.isfinite(number) and number >= 0:
            result.append(number)
    return sorted(result)


def ordered_event_match(
    visual_times: Sequence[float | int | None],
    audio_times: Sequence[float | int | None],
    *,
    unmatched_penalty_sec: float = DEFAULT_UNMATCHED_PENALTY_SEC,
) -> dict[str, Any]:
    visual = finite_times(visual_times)
    audio = finite_times(audio_times)
    rows = len(visual) + 1
    columns = len(audio) + 1
    costs = np.full((rows, columns), np.inf, dtype=np.float64)
    back: list[list[tuple[int, int, str] | None]] = [
        [None for _ in range(columns)] for _ in range(rows)
    ]
    costs[0, 0] = 0.0
    for i in range(1, rows):
        costs[i, 0] = i * unmatched_penalty_sec
        back[i][0] = (i - 1, 0, "skip_visual")
    for j in range(1, columns):
        costs[0, j] = j * unmatched_penalty_sec
        back[0][j] = (0, j - 1, "skip_audio")

    for i in range(1, rows):
        for j in range(1, columns):
            options = (
                (
                    costs[i - 1, j - 1] + abs(visual[i - 1] - audio[j - 1]),
                    i - 1,
                    j - 1,
                    "match",
                ),
                (
                    costs[i - 1, j] + unmatched_penalty_sec,
                    i - 1,
                    j,
                    "skip_visual",
                ),
                (
                    costs[i, j - 1] + unmatched_penalty_sec,
                    i,
                    j - 1,
                    "skip_audio",
                ),
            )
            best = min(options, key=lambda item: (item[0], item[3] != "match"))
            costs[i, j] = best[0]
            back[i][j] = (best[1], best[2], best[3])

    matches: list[EventMatch] = []
    unmatched_visual: list[int] = []
    unmatched_audio: list[int] = []
    i, j = len(visual), len(audio)
    while i or j:
        previous = back[i][j]
        if previous is None:
            break
        previous_i, previous_j, operation = previous
        if operation == "match":
            matches.append(
                EventMatch(
                    visual_index=i - 1,
                    audio_index=j - 1,
                    visual_time_sec=visual[i - 1],
                    audio_time_sec=audio[j - 1],
                )
            )
        elif operation == "skip_visual":
            unmatched_visual.append(i - 1)
        else:
            unmatched_audio.append(j - 1)
        i, j = previous_i, previous_j

    matches.reverse()
    unmatched_visual.reverse()
    unmatched_audio.reverse()
    return {
        "matches": matches,
        "unmatched_visual_indices": unmatched_visual,
        "unmatched_audio_indices": unmatched_audio,
        "alignment_cost_sec": round(float(costs[-1, -1]), 6),
    }


def offset_score_100(abs_offset_sec: float) -> float:
    offset = max(0.0, float(abs_offset_sec))
    if offset <= 0.12:
        return 100.0
    if offset <= 0.30:
        return 100.0 - (offset - 0.12) / 0.18 * 40.0
    if offset <= 0.60:
        return 60.0 - (offset - 0.30) / 0.30 * 60.0
    return 0.0


def label_from_score(score: float | None) -> str | None:
    if score is None:
        return None
    if score >= 90.0:
        return "A"
    if score >= 60.0:
        return "B"
    return "C"


def score_discrete_events(
    *,
    expected_event_count: int,
    visual_times: Sequence[float | int | None],
    audio_times: Sequence[float | int | None],
    requested_action_present: bool,
    visually_judgeable: bool,
    target_audio_present: bool,
) -> dict[str, Any]:
    visual = finite_times(visual_times)
    audio = finite_times(audio_times)
    flags: list[str] = []
    if not requested_action_present:
        return {
            "status": "ok",
            "score_100": 0.0,
            "label": "C",
            "flags": ["missing_requested_visible_action"],
            "matches": [],
        }
    if not visually_judgeable:
        return {
            "status": "deferred_visibility_fallback",
            "score_100": None,
            "label": None,
            "flags": ["visible_contact_not_reliably_observable"],
            "matches": [],
        }
    if not target_audio_present:
        return {
            "status": "ok",
            "score_100": 0.0,
            "label": "C",
            "flags": ["missing_requested_target_audio"],
            "matches": [],
        }

    expected = max(1, int(expected_event_count))
    if len(visual) == len(audio):
        match_result = {
            "matches": [
                EventMatch(
                    visual_index=index,
                    audio_index=index,
                    visual_time_sec=visual_time,
                    audio_time_sec=audio_time,
                )
                for index, (visual_time, audio_time) in enumerate(
                    zip(visual, audio, strict=True)
                )
            ],
            "unmatched_visual_indices": [],
            "unmatched_audio_indices": [],
        }
    else:
        match_result = ordered_event_match(visual, audio)
    matches: list[EventMatch] = match_result["matches"]
    missing_visual = max(0, expected - len(visual))
    missing_audio = max(0, expected - len(audio))
    extra_visual = max(0, len(visual) - expected)
    extra_audio = max(0, len(audio) - expected)
    if missing_visual:
        flags.append("missing_visible_events")
    if missing_audio:
        flags.append("missing_audio_events")
    if extra_visual:
        flags.append("extra_visible_events")
    if extra_audio:
        flags.append("extra_audio_events")

    offset_scores = [
        offset_score_100(abs(match.signed_offset_sec)) for match in matches
    ]
    alignment_score = float(np.mean(offset_scores)) if offset_scores else 0.0
    count_score = max(
        0.0,
        100.0
        - 35.0 * (missing_visual + missing_audio)
        - 15.0 * (extra_visual + extra_audio),
    )
    score = 0.75 * alignment_score + 0.25 * count_score
    if missing_visual or missing_audio:
        score = min(score, 49.0)
    elif extra_visual or extra_audio:
        score = min(score, 74.0)
    score = round(max(0.0, min(100.0, score)), 4)
    return {
        "status": "ok",
        "score_100": score,
        "label": label_from_score(score),
        "flags": flags,
        "expected_event_count": expected,
        "observed_visual_event_count": len(visual),
        "observed_audio_event_count": len(audio),
        "alignment_score_100": round(alignment_score, 4),
        "count_score_100": round(count_score, 4),
        "matches": [
            {
                "visual_index": match.visual_index,
                "audio_index": match.audio_index,
                "visual_time_sec": round(match.visual_time_sec, 4),
                "audio_time_sec": round(match.audio_time_sec, 4),
                "signed_offset_sec": round(match.signed_offset_sec, 4),
                "offset_score_100": round(
                    offset_score_100(abs(match.signed_offset_sec)),
                    4,
                ),
            }
            for match in matches
        ],
        "unmatched_visual_indices": match_result["unmatched_visual_indices"],
        "unmatched_audio_indices": match_result["unmatched_audio_indices"],
    }


def score_continuous_interval(
    *,
    visual_start_sec: float | None,
    visual_end_sec: float | None,
    audio_start_sec: float | None,
    audio_end_sec: float | None,
    requested_action_present: bool,
    visually_judgeable: bool,
    target_audio_present: bool,
) -> dict[str, Any]:
    if not requested_action_present:
        return {
            "status": "ok",
            "score_100": 0.0,
            "label": "C",
            "flags": ["missing_requested_visible_action"],
        }
    if not visually_judgeable:
        return {
            "status": "deferred_visibility_fallback",
            "score_100": None,
            "label": None,
            "flags": ["continuous_action_not_reliably_observable"],
        }
    if not target_audio_present:
        return {
            "status": "ok",
            "score_100": 0.0,
            "label": "C",
            "flags": ["missing_requested_target_audio"],
        }
    values = (
        visual_start_sec,
        visual_end_sec,
        audio_start_sec,
        audio_end_sec,
    )
    if any(value is None or not math.isfinite(float(value)) for value in values):
        return {
            "status": "insufficient_interval_evidence",
            "score_100": None,
            "label": None,
            "flags": ["missing_interval_boundary"],
        }
    visual_start = float(visual_start_sec)
    visual_end = float(visual_end_sec)
    audio_start = float(audio_start_sec)
    audio_end = float(audio_end_sec)
    if visual_end <= visual_start or audio_end <= audio_start:
        return {
            "status": "invalid_interval_evidence",
            "score_100": None,
            "label": None,
            "flags": ["non_positive_interval"],
        }
    start_offset = audio_start - visual_start
    end_offset = audio_end - visual_end
    boundary_score = float(
        np.mean(
            [
                offset_score_100(abs(start_offset)),
                offset_score_100(abs(end_offset)),
            ]
        )
    )
    visual_duration = visual_end - visual_start
    audio_duration = audio_end - audio_start
    duration_ratio = min(visual_duration, audio_duration) / max(
        visual_duration,
        audio_duration,
    )
    duration_score = 100.0 * duration_ratio
    score = round(0.75 * boundary_score + 0.25 * duration_score, 4)
    flags: list[str] = []
    if abs(start_offset) > 0.30:
        flags.append("action_sound_start_offset")
    if abs(end_offset) > 0.30:
        flags.append("action_sound_end_offset")
    if duration_ratio < 0.75:
        flags.append("action_sound_duration_mismatch")
    return {
        "status": "ok",
        "score_100": score,
        "label": label_from_score(score),
        "flags": flags,
        "start_signed_offset_sec": round(start_offset, 4),
        "end_signed_offset_sec": round(end_offset, 4),
        "visual_duration_sec": round(visual_duration, 4),
        "audio_duration_sec": round(audio_duration, 4),
        "duration_ratio": round(duration_ratio, 4),
        "boundary_score_100": round(boundary_score, 4),
        "duration_score_100": round(duration_score, 4),
    }


def detect_transient_onsets(
    audio: np.ndarray,
    sample_rate: int,
    *,
    frame_sec: float = 0.020,
    hop_sec: float = 0.010,
    min_separation_sec: float = 0.16,
) -> list[float]:
    values = np.asarray(audio, dtype=np.float64).reshape(-1)
    if values.size == 0 or sample_rate <= 0:
        return []
    values = values - float(np.mean(values))
    frame_size = max(8, int(round(frame_sec * sample_rate)))
    hop_size = max(1, int(round(hop_sec * sample_rate)))
    if values.size < frame_size:
        values = np.pad(values, (0, frame_size - values.size))
    starts = np.arange(0, values.size - frame_size + 1, hop_size)
    window = np.hanning(frame_size)
    energies = np.asarray(
        [
            math.log10(
                float(np.mean(np.square(values[start : start + frame_size] * window)))
                + 1e-12
            )
            for start in starts
        ],
        dtype=np.float64,
    )
    novelty = np.maximum(np.diff(energies, prepend=energies[0]), 0.0)
    median = float(np.median(novelty))
    mad = float(np.median(np.abs(novelty - median)))
    prominence = max(0.08, 4.0 * mad)
    height = median + max(0.10, 5.0 * mad)
    peaks, _ = find_peaks(
        novelty,
        height=height,
        prominence=prominence,
        distance=max(1, int(round(min_separation_sec / hop_sec))),
    )
    return [
        round(float((starts[index] + frame_size / 2) / sample_rate), 4)
        for index in peaks
    ]
