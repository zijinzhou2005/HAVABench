from eval_lib.expert_evidence import build_expert_observation_bundle
from eval_lib.mllm_qwen import build_judge_instruction
from eval_lib.video_io import PreparedMedia


def test_expert_bundle_removes_scores_and_grades() -> None:
    expert_stage = {
        "results": {
            "asr": {
                "status": "ok",
                "input_modality": "audio_only",
                "scope_note": "Checks transcript recovery only.",
                "transcript": "hello world",
                "normalized_100": {"score": 95},
                "asr_bucket": "A",
                "diagnostics": {"flags": ["missing_turn"], "score_hint": 0.2},
            },
            "disabled": {
                "status": "skipped_disabled",
                "scope_note": "Not active.",
            },
        }
    }

    bundle = build_expert_observation_bundle(expert_stage)

    assert bundle is not None
    assert len(bundle["experts"]) == 1
    text = str(bundle)
    assert "hello world" in text
    assert "missing_turn" in text
    assert "normalized_100" not in text
    assert "asr_bucket" not in text
    assert "score_hint" not in text


def test_instruction_marks_specialist_evidence_as_fallible() -> None:
    sample = {
        "id": 1,
        "dimension": "AT",
        "metric": "AT1_Text_Recall",
        "prompt": "Say hello.",
        "questions": [{"id": "Q1", "text": "Was hello spoken?"}],
        "expert_evidence": {
            "policy": "observations only",
            "experts": [
                {
                    "expert": "asr",
                    "status": "ok",
                    "scope_note": "Transcript only.",
                    "observations": {"transcript": "hello"},
                }
            ],
        },
    }

    instruction = build_judge_instruction(
        sample,
        PreparedMedia(modality="audio"),
    )

    assert "fallible" in instruction
    assert "contains no specialist final grade or human label" in instruction
    assert '"transcript": "hello"' in instruction
