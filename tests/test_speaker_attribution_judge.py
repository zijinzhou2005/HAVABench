from eval_lib.speaker_attribution_judge import (
    build_speaker_attribution_extraction_prompt,
    score_speaker_attribution_extraction,
)


def _field(status: str, issue: str = "") -> dict:
    return {
        "status": status,
        "evidence": "observed evidence",
        "issues": [issue] if issue else [],
    }


def test_complete_speaker_attribution_scores_100() -> None:
    parsed = {
        "dialogue_trace": [{"turn_index": 1, "evidence": "left speaker talks"}],
        "active_speaker_localization": _field("complete"),
        "voice_person_binding": _field("complete"),
        "turn_order_boundaries": _field("complete"),
        "silent_listener_control": _field("complete"),
        "offscreen_visible_policy": _field("complete"),
        "reason": "all requested turns are grounded",
    }

    result = score_speaker_attribution_extraction(parsed)

    assert result["status"] == "ok"
    assert result["score"] == 10
    assert result["percentage"] == 100.0


def test_voice_swap_and_missing_active_speaker_receive_no_credit() -> None:
    parsed = {
        "dialogue_trace": [],
        "active_speaker_localization": _field("not_visible", "no active mouth"),
        "voice_person_binding": _field("voice_swap", "voices are swapped"),
        "turn_order_boundaries": _field("partial", "one merged boundary"),
        "silent_listener_control": _field("failed", "listener appears to speak"),
        "offscreen_visible_policy": _field("wrong", "unexpected offscreen voice"),
        "reason": "speaker attribution fails",
    }

    result = score_speaker_attribution_extraction(parsed)

    assert result["active_speaker_score"] == 0
    assert result["voice_binding_score"] == 0
    assert result["turn_order_score"] == 1
    assert result["silent_listener_score"] == 0
    assert result["offscreen_policy_score"] == 0
    assert result["percentage"] == 10.0


def test_missing_required_field_is_unparsed() -> None:
    result = score_speaker_attribution_extraction(
        {
            "dialogue_trace": [],
            "active_speaker_localization": _field("complete"),
        }
    )

    assert result["status"] == "malformed_or_unparsed"
    assert result["percentage"] is None


def test_prompt_requires_turn_trace_and_sample_specific_offscreen_policy() -> None:
    prompt = build_speaker_attribution_extraction_prompt(
        {
            "prompt_family": "offscreen_vs_visible_speaker",
            "prompt": "The visible speaker answers an offscreen caller.",
            "Q1": "Inspect each heard turn.",
            "Q2": "Check voice binding.",
            "Q3": "Check turn order.",
            "Q4": "Check silent listeners.",
        }
    )

    assert "turn-by-turn dialogue trace" in prompt
    assert "offscreen voice is correct only when this sample explicitly requests it" in prompt
    assert "Do not infer success from the generation prompt" in prompt
