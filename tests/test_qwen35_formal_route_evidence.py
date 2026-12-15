import inspect

from agents.code.run_qwen35_formal_route_evidence_20260728 import (
    DEFAULT_METRICS,
    EVIDENCE_TEMPLATES,
    load_refined_sample_ids,
    stable_shard_key,
)
from eval_lib.metric_route_executor import resolve_policy_function


def test_all_formal_visual_metrics_have_policy_compatible_templates() -> None:
    assert set(DEFAULT_METRICS).issubset(EVIDENCE_TEMPLATES)
    for metric in DEFAULT_METRICS:
        evidence = EVIDENCE_TEMPLATES[metric]
        function, _ = resolve_policy_function(metric)
        assert set(evidence) == set(inspect.signature(function).parameters)


def test_stable_sharding_is_deterministic_and_bounded() -> None:
    value = stable_shard_key("V1_Visual_Temporal_Consistency", "V1_001", "ltx23")
    assert value == stable_shard_key(
        "V1_Visual_Temporal_Consistency", "V1_001", "ltx23"
    )
    assert 0 <= value % 8 < 8


def test_refined_bundle_contains_exactly_eighty_samples() -> None:
    sample_ids = load_refined_sample_ids()
    assert len(sample_ids) == 80
    assert "AV1_011" in sample_ids
    assert "AV3_007" in sample_ids
    assert "AT3_001" in sample_ids
