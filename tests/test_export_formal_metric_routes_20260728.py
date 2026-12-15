from __future__ import annotations

import pytest

import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "paper/aaai2027/scripts/export_formal_metric_routes_20260728.py").exists():
    pytest.skip("paper exporter is not part of this repo", allow_module_level=True)
SCRIPT = (
    ROOT
    / "paper/aaai2027/scripts/export_formal_metric_routes_20260728.py"
)


def test_exporter_requires_complete_formal_bundle(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    compiled = run_root / "compiled"
    compiled.mkdir(parents=True)
    (compiled / "manifest.json").write_text(
        json.dumps(
            {
                "route_version": "v1-frozen-20260728",
                "metrics": 20,
                "prompt_cases": 1328,
                "evaluated_videos": 5312,
                "usable_route_results": 5311,
                "unusable_route_results": 1,
                "aggregation": "A=100, B=50, C=0",
            }
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-root",
            str(run_root),
            "--results-dir",
            str(tmp_path / "results"),
            "--main-table",
            str(tmp_path / "main.tex"),
            "--detailed-table",
            str(tmp_path / "detailed.tex"),
            "--ablation-table",
            str(tmp_path / "ablation.tex"),
            "--provenance-table",
            str(tmp_path / "provenance.tex"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "usable_route_results=5312" in result.stderr


def test_exporter_writes_complete_paper_artifacts(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    compiled = run_root / "compiled"
    compiled.mkdir(parents=True)
    (compiled / "manifest.json").write_text(
        json.dumps(
            {
                "route_version": "v1-frozen-20260728",
                "metrics": 20,
                "prompt_cases": 1328,
                "evaluated_videos": 5312,
                "usable_route_results": 5312,
                "unusable_route_results": 0,
                "aggregation": (
                    "A=100, B=50, C=0; arithmetic mean within metric/model"
                ),
            }
        ),
        encoding="utf-8",
    )
    route_registry = json.loads(
        (ROOT / "data/evaluator_routes_v1.json").read_text(encoding="utf-8")
    )
    rows = []
    for index, metric_id in enumerate(route_registry["routes"]):
        dimension = metric_id.split("_", 1)[0].rstrip("12345")
        rows.append(
            {
                "dimension": dimension,
                "metric_id": metric_id,
                "metric_short": metric_id.split("_", 1)[0],
                "samples_per_model": 1,
                "ltx23_score": index,
                "magi_score": index + 1,
                "nava_score": index + 2,
                "ovi_score": index + 3,
            }
        )
    with (compiled / "formal_results_20x4.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-root",
            str(run_root),
            "--results-dir",
            str(tmp_path / "results"),
            "--main-table",
            str(tmp_path / "main.tex"),
            "--detailed-table",
            str(tmp_path / "detailed.tex"),
            "--ablation-table",
            str(tmp_path / "ablation.tex"),
            "--provenance-table",
            str(tmp_path / "provenance.tex"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    exported = list(
        csv.DictReader(
            (tmp_path / "results/formal_metric_route_results_20x4_20260728.csv")
            .read_text(encoding="utf-8-sig")
            .splitlines()
        )
    )
    assert len(exported) == 20
    assert all(row["route_family"] for row in exported)
    assert "5,312 generated videos" in (tmp_path / "main.tex").read_text()
    assert "Complete frozen-route results" in (
        tmp_path / "detailed.tex"
    ).read_text()
    assert "Qwen3-Omni only" in (tmp_path / "ablation.tex").read_text()
    assert "development reference" in (tmp_path / "provenance.tex").read_text()
