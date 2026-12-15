from __future__ import annotations

import pytest

import csv
import json
import subprocess
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "agents/code/build_mova_full_selection.py").exists():
    pytest.skip("build_mova_full_selection.py is not part of this repo", allow_module_level=True)


def test_build_mova_full_selection(tmp_path: Path) -> None:
    output = tmp_path / "selection_1328.csv"
    subprocess.run(
        [
            str(ROOT / ".venv-qwen35-20260728/bin/python"),
            str(ROOT / "agents/code/build_mova_full_selection.py"),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    with output.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1328
    assert len({row["sample_id"] for row in rows}) == 1328
    assert len(Counter(row["metric_id"] for row in rows)) == 20

    summary = json.loads(output.with_suffix(".summary.json").read_text())
    assert summary["metrics"] == 20
    assert summary["total_rows"] == 1328
