from eval_lib.speech_content_judge import (
    normalize_language,
    score_language_intelligibility_evidence,
    score_text_recall_evidence,
)


def test_language_aliases_are_normalized() -> None:
    assert normalize_language("English") == "en"
    assert normalize_language("Japanese") == "ja"
    assert normalize_language("Korean") == "ko"
    assert normalize_language("Chinese") == "zh"


def test_at1_dual_asr_route_matches_four_human_reference_rows() -> None:
    cases = [
        ([90.9091, 100.0], "en", ["English", "en"], "A"),
        ([81.8182, 81.8182], "en", ["English", "en"], "B"),
        ([0.0, 0.0], "en", ["English", "en"], "C"),
        ([83.3333, 77.7778], "zh", ["Chinese", "zh"], "B"),
    ]
    for scores, expected_language, languages, expected_label in cases:
        result = score_text_recall_evidence(
            asr_match_scores=scores,
            expected_language=expected_language,
            detected_languages=languages,
        )
        assert result["label"] == expected_label


def test_at2_dual_asr_route_separates_gibberish_partial_and_clear_speech() -> None:
    cases = [
        ([0.0, 0.0], "ja", ["Japanese", "ja"], "A", "C"),
        ([53.3333, 33.3333], "ja", ["Japanese", "ja"], "A", "B"),
        ([50.0, 50.0], "en", ["English", "en"], "A", "B"),
        ([72.2222, 100.0], "ko", ["Korean", "ko"], "A", "A"),
    ]
    for scores, expected_language, languages, quality, expected_label in cases:
        result = score_language_intelligibility_evidence(
            asr_match_scores=scores,
            expected_language=expected_language,
            detected_languages=languages,
            blind_speech_quality=quality,
        )
        assert result["label"] == expected_label


def test_wrong_language_and_unintelligible_speech_are_hard_failures() -> None:
    wrong_language = score_language_intelligibility_evidence(
        asr_match_scores=[90.0, 92.0],
        expected_language="ja",
        detected_languages=["en", "English"],
        blind_speech_quality="A",
    )
    broken = score_language_intelligibility_evidence(
        asr_match_scores=[90.0, 92.0],
        expected_language="en",
        detected_languages=["en", "English"],
        blind_speech_quality="C",
    )
    assert wrong_language["label"] == "C"
    assert wrong_language["hard_gate"] == "wrong_language"
    assert broken["label"] == "C"
    assert broken["hard_gate"] == "unintelligible_or_broken_speech"


def test_missing_speech_is_failure_but_corrupt_media_is_excluded() -> None:
    missing = score_text_recall_evidence(
        asr_match_scores=[],
        expected_language="en",
        detected_languages=[],
        speech_present=False,
    )
    corrupt = score_text_recall_evidence(
        asr_match_scores=[],
        expected_language="en",
        detected_languages=[],
        media_readable=False,
    )
    assert missing["label"] == "C"
    assert missing["hard_gate"] == "missing_or_unusable_speech"
    assert corrupt["status"] == "exclude_corrupt_media"
    assert corrupt["label"] is None
