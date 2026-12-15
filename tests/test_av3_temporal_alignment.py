import numpy as np

from eval_lib.av3_temporal_alignment import (
    detect_transient_onsets,
    score_continuous_interval,
    score_discrete_events,
)


def test_discrete_exact_alignment_is_a() -> None:
    result = score_discrete_events(
        expected_event_count=3,
        visual_times=[1.0, 2.0, 3.0],
        audio_times=[1.03, 2.02, 3.01],
        requested_action_present=True,
        visually_judgeable=True,
        target_audio_present=True,
    )
    assert result["label"] == "A"
    assert result["score_100"] >= 95


def test_discrete_shift_is_monotonic() -> None:
    scores = []
    for shift in (0.0, 0.2, 0.4, 0.7):
        result = score_discrete_events(
            expected_event_count=3,
            visual_times=[1.0, 2.0, 3.0],
            audio_times=[1.0 + shift, 2.0 + shift, 3.0 + shift],
            requested_action_present=True,
            visually_judgeable=True,
            target_audio_present=True,
        )
        scores.append(result["score_100"])
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 100
    assert score_discrete_events(
        expected_event_count=3,
        visual_times=[1.0, 2.0, 3.0],
        audio_times=[1.2, 2.2, 3.2],
        requested_action_present=True,
        visually_judgeable=True,
        target_audio_present=True,
    )["label"] == "B"
    assert scores[-1] < 50


def test_missing_event_is_hard_failure() -> None:
    result = score_discrete_events(
        expected_event_count=3,
        visual_times=[1.0, 2.0, 3.0],
        audio_times=[1.0, 2.0],
        requested_action_present=True,
        visually_judgeable=True,
        target_audio_present=True,
    )
    assert result["label"] == "C"
    assert result["score_100"] <= 49
    assert "missing_audio_events" in result["flags"]


def test_absent_action_and_audio_are_failures() -> None:
    action_absent = score_discrete_events(
        expected_event_count=3,
        visual_times=[],
        audio_times=[1.0, 2.0, 3.0],
        requested_action_present=False,
        visually_judgeable=True,
        target_audio_present=True,
    )
    audio_absent = score_discrete_events(
        expected_event_count=3,
        visual_times=[1.0, 2.0, 3.0],
        audio_times=[],
        requested_action_present=True,
        visually_judgeable=True,
        target_audio_present=False,
    )
    assert action_absent["score_100"] == 0
    assert audio_absent["score_100"] == 0


def test_continuous_shift_degrades_score() -> None:
    exact = score_continuous_interval(
        visual_start_sec=1.0,
        visual_end_sec=5.0,
        audio_start_sec=1.0,
        audio_end_sec=5.0,
        requested_action_present=True,
        visually_judgeable=True,
        target_audio_present=True,
    )
    shifted = score_continuous_interval(
        visual_start_sec=1.0,
        visual_end_sec=5.0,
        audio_start_sec=1.4,
        audio_end_sec=5.4,
        requested_action_present=True,
        visually_judgeable=True,
        target_audio_present=True,
    )
    assert exact["label"] == "A"
    assert shifted["score_100"] < exact["score_100"]
    assert shifted["label"] == "C"


def test_transient_detector_recovers_synthetic_impulses() -> None:
    sample_rate = 16000
    audio = np.zeros(sample_rate * 4, dtype=np.float64)
    for time_sec in (0.8, 1.8, 2.8):
        start = int(time_sec * sample_rate)
        burst = np.hanning(320) * np.sin(
            2 * np.pi * 900 * np.arange(320) / sample_rate
        )
        audio[start : start + burst.size] += burst
    onsets = detect_transient_onsets(audio, sample_rate)
    assert len(onsets) == 3
    assert np.allclose(onsets, [0.8, 1.8, 2.8], atol=0.04)
