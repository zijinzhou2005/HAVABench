from eval_lib.experts.a2_timbre_semantic_clap import candidate_texts


def test_child_voice_is_not_used_as_its_own_negative() -> None:
    texts = candidate_texts(
        {"prompt_family": "human_age_voice_timbre"},
        "child voice",
    )

    assert "a child speaking voice" not in texts
    assert "an elderly male speaking voice" in texts


def test_guitar_parent_class_is_not_used_as_a_negative() -> None:
    texts = candidate_texts(
        {"prompt_family": "instrument_technique_timbre"},
        "electric guitar clean tone changing to warm overdrive",
    )

    assert "a plucked string instrument" not in texts
    assert "a bowed string instrument" in texts


def test_glass_event_synonym_is_not_used_as_a_negative() -> None:
    texts = candidate_texts(
        {"prompt_family": "material_event_timbre"},
        "a human-triggered material event with realistic glass cup tap",
    )

    assert "glass tapping" not in texts
    assert "metal clinking" in texts
