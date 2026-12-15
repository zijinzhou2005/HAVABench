from eval_lib.action_sync_judge import semantic_mismatch_evidence


def test_negated_substitution_is_not_a_semantic_mismatch() -> None:
    payload = {
        "requested_prompt_match": {
            "status": "complete",
            "evidence": "all requested events are present with no missing or substituted events",
        },
        "reason": "The requested sequence is complete without substitutions.",
    }

    assert semantic_mismatch_evidence(payload) == ""


def test_failed_requested_prompt_match_is_a_semantic_mismatch() -> None:
    payload = {
        "requested_prompt_match": {
            "status": "failed",
            "evidence": "wrong substituted action: stirring instead of striking the pad",
        }
    }

    assert "wrong substituted action" in semantic_mismatch_evidence(payload)


def test_positive_substitution_statement_is_a_semantic_mismatch() -> None:
    payload = {
        "requested_prompt_match": {
            "status": "complete",
            "evidence": "the requested event was substituted by a different action",
        }
    }

    assert semantic_mismatch_evidence(payload) == "different action"
