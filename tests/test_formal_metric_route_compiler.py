from eval_tools.compile_formal_metric_routes_20260728 import (
    build_anomalies,
    normalized_status,
    route_av3,
    route_direct_visual,
)


def av3_specialist(
    *,
    activity: float,
    semantic_score: float,
    rank: int,
    offset: float,
    peak_ratio: float,
) -> dict:
    return {
        "expert": {
            "results": {
                "av3_action_sync_proxy": {
                    "raw": {
                        "audio": {"audio_activity_ratio": activity},
                        "peak_match": {
                            "mean_abs_peak_offset_sec": offset,
                            "peak_match_ratio": peak_ratio,
                        },
                    }
                },
                "av3_event_semantic_clap": {
                    "normalized_100": {
                        "av3_event_semantic_clap_100": semantic_score
                    },
                    "diagnostics": {"target_rank": rank},
                },
            }
        }
    }


def test_av3_route_accepts_present_semantic_and_aligned_events() -> None:
    row_key = ("ltx23", "AV3_Action_Sync", "AV3_001")
    visual = {
        row_key: {
            "evidence": {
                "requested_visible_event": "complete",
                "order_reaction_logic": "complete",
            },
            "observations": [],
            "media_gate": None,
        }
    }
    specialists = {
        row_key: av3_specialist(
            activity=0.5,
            semantic_score=70.0,
            rank=1,
            offset=0.08,
            peak_ratio=0.8,
        )
    }
    result = route_av3(row_key, visual, specialists)
    assert result["status"] == "ok"
    assert result["label"] == "A"


def test_av3_missing_visible_event_is_a_hard_failure() -> None:
    row_key = ("ltx23", "AV3_Action_Sync", "AV3_001")
    visual = {
        row_key: {
            "evidence": {
                "requested_visible_event": "failed",
                "order_reaction_logic": "failed",
            },
            "observations": [],
            "media_gate": None,
        }
    }
    specialists = {
        row_key: av3_specialist(
            activity=0.5,
            semantic_score=90.0,
            rank=1,
            offset=0.04,
            peak_ratio=0.9,
        )
    }
    result = route_av3(row_key, visual, specialists)
    assert result["status"] == "ok"
    assert result["label"] == "C"
    assert result["hard_gates"]


def test_status_normalization_does_not_promote_uncertainty() -> None:
    assert normalized_status("exact") == "complete"
    assert normalized_status("uncertain") == "partial"
    assert normalized_status("missing") == "failed"


def test_direct_visual_route_uses_verified_technical_media_gate() -> None:
    row_key = ("ltx23", "V1_Visual_Temporal_Consistency", "V1_001")
    qwen35 = {
        row_key: {
            "evidence": {
                "subject_identity": "complete",
                "clothing_body": "complete",
                "scene_anchors": "complete",
                "prop_objects": "complete",
                "long_range_reappearance": "complete",
                "media_readable": False,
            },
            "observations": [],
            "media_gate": {"verified": True, "status": "verified"},
        }
    }
    result = route_direct_visual(row_key, qwen35)
    assert result["status"] == "ok"
    assert result["label"] == "A"
    policy_inputs = next(
        item
        for item in result["evidence"]
        if item.get("type") == "metric_policy_inputs"
        and item.get("media_gate_authority")
    )
    assert policy_inputs["media_gate_authority"] == "technical_media_gate"


def test_direct_visual_route_still_excludes_unverified_media() -> None:
    row_key = ("ltx23", "V1_Visual_Temporal_Consistency", "V1_001")
    qwen35 = {
        row_key: {
            "evidence": {
                "subject_identity": "complete",
                "clothing_body": "complete",
                "scene_anchors": "complete",
                "prop_objects": "complete",
                "long_range_reappearance": "complete",
                "media_readable": True,
            },
            "observations": [],
            "media_gate": {"verified": False, "status": "failed"},
        }
    }
    result = route_direct_visual(row_key, qwen35)
    assert result["status"] == "withheld"
    assert result["label"] is None
    assert result["reason"].startswith("formal_media_receipt_gate_failed:")


def test_anomaly_queue_flags_only_extreme_baseline_conflicts() -> None:
    rows = [
        {
            "metric": "V1_Visual_Temporal_Consistency",
            "video_model": "ltx23",
            "sample_id": "V1_001",
            "baseline_label": "A",
            "metric_route_result": {
                "status": "ok",
                "label": "C",
                "decision_source": "frozen",
            },
        },
        {
            "metric": "V1_Visual_Temporal_Consistency",
            "video_model": "ltx23",
            "sample_id": "V1_002",
            "baseline_label": "A",
            "metric_route_result": {
                "status": "ok",
                "label": "B",
                "decision_source": "frozen",
            },
        },
    ]
    anomalies = build_anomalies(rows)
    conflicts = [
        row
        for row in anomalies
        if row["anomaly_type"] == "baseline_route_A_C_conflict"
    ]
    assert [row["sample_id"] for row in conflicts] == ["V1_001"]
