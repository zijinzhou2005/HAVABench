from __future__ import annotations

import pytest

import importlib.util
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "agents/code/audit_goal_completion_20260729.py").exists():
    pytest.skip("audit_goal_completion_20260729.py is not part of this repo", allow_module_level=True)


def load_audit_module():
    path = ROOT / "agents/code/audit_goal_completion_20260729.py"
    spec = importlib.util.spec_from_file_location("goal_completion_audit", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_closed_media_uses_current_model_manifests(tmp_path: Path) -> None:
    audit = load_audit_module()
    audit.ROOT = tmp_path
    for model in ("wan27", "seedance20_standard"):
        media_root = tmp_path / "media" / model
        media_root.mkdir(parents=True)
        media = []
        for index in range(80):
            video = media_root / f"{index:03d}.mp4"
            video.write_bytes(b"x" * 2048)
            media.append(
                {
                    "sample_id": f"sample_{index:03d}",
                    "available": True,
                    "evaluation_video": str(video),
                }
            )
        manifest = {
            "model": model,
            "metrics": 20,
            "samples": 80,
            "available_videos": 80,
            "missing_videos": [],
            "rows_per_metric": {
                f"metric_{index:02d}": 4 for index in range(20)
            },
            "media": media,
        }
        path = (
            tmp_path
            / "outputs/closed_api_evaluation_20260728/"
            f"model_specific80_inputs/{model}/manifest.json"
        )
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(manifest), encoding="utf-8")

    stale = (
        tmp_path
        / "outputs/closed_api_evaluation_20260728/"
        "model_specific80_inputs/media_audit.json"
    )
    stale.write_text(
        json.dumps(
            {
                "wan27": {"valid": 80},
                "seedance20_standard": {"valid": 79},
            }
        ),
        encoding="utf-8",
    )

    result = audit.check_closed_media()
    assert result["passed"]
    assert result["observed_valid"] == {
        "wan27": 80,
        "seedance20_standard": 80,
    }


def test_completion_audit_reports_authoritative_gates(tmp_path: Path) -> None:
    output = tmp_path / "audit.json"
    subprocess.run(
        [
            str(ROOT / ".venv-qwen35-20260728/bin/python"),
            str(ROOT / "agents/code/audit_goal_completion_20260729.py"),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema"] == "havabench_goal_completion_audit_v1"
    assert set(payload["checks"]) == {
        "formal_media_4x1328",
        "formal_frozen_routes_5312",
        "wan_seedance_media_80_each",
        "mova_selected280_media",
        "extension_frozen_routes_3x80",
        "route_registry_frozen",
        "paper_extension_and_pdfs",
    }
    assert payload["checks"]["formal_media_4x1328"]["passed"]
    assert payload["checks"]["formal_frozen_routes_5312"]["passed"]
    assert payload["checks"]["wan_seedance_media_80_each"]["passed"]
    assert payload["checks"]["route_registry_frozen"]["passed"]
