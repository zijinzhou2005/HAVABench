import json
import sys

import pytest

from agents.code.repair_qwen35_formal_results_20260728 import main


def row(sample_id: str, status: str, route: bool) -> dict:
    return {
        "video_model": "ovi",
        "metric": "AVT4_Dense_Prompt_Compliance",
        "sample_id": sample_id,
        "status": status,
        "metric_route_result": {"label": "A"} if route else None,
    }


def test_repair_replaces_only_exact_failed_keys(tmp_path, monkeypatch) -> None:
    formal_dir = tmp_path / "formal"
    formal_dir.mkdir()
    (formal_dir / "all_results.json").write_text(
        json.dumps([row("ok", "ok", True), row("failed", "error", False)]),
        encoding="utf-8",
    )
    repair_path = tmp_path / "repairs.json"
    repair_path.write_text(
        json.dumps([row("failed", "ok", False)]),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "repair",
            "--formal-dir",
            str(formal_dir),
            "--repair-results",
            str(repair_path),
            "--expected-records",
            "2",
            "--expected-route-results",
            "1",
        ],
    )

    main()

    summary = json.loads((formal_dir / "summary.json").read_text())
    assert summary == {
        "records": 2,
        "ok": 2,
        "error": 0,
        "route_results": 1,
        "repaired_records": 1,
    }


def test_repair_rejects_nonmatching_keys(tmp_path, monkeypatch) -> None:
    formal_dir = tmp_path / "formal"
    formal_dir.mkdir()
    (formal_dir / "all_results.json").write_text(
        json.dumps([row("failed", "error", False)]),
        encoding="utf-8",
    )
    repair_path = tmp_path / "repairs.json"
    repair_path.write_text(
        json.dumps([row("different", "ok", False)]),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "repair",
            "--formal-dir",
            str(formal_dir),
            "--repair-results",
            str(repair_path),
            "--expected-records",
            "1",
            "--expected-route-results",
            "0",
        ],
    )

    with pytest.raises(ValueError, match="Repair key mismatch"):
        main()
